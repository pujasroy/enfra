"""
cluster_linker.py - hub and spokes: link the post to the pages of its own topic cluster.
=========================================================================================

WHERE IT SITS
  The core of a refresh. jev_linker.select_targets runs it right after term links are
  chosen and before the fallback, when the site has a topic map (TOPIC_PIPELINE=1).
  Only the post being refreshed is edited. Links outside the cluster stay with the
  normal routes (term links + fallback).

WHAT "THE CLUSTER" IS
  The post's subtopic(s) in the topic map (topic_maps.py). Pages published after the map
  was built were already placed into it by topic_engine.load (topic_maps.place_pages).
    hub      the subtopic's introduction page (page role "intro")
    spokes   the other pages of the subtopic

WHICH CLUSTER PAGES THE POST SHOULD LINK
  EVERY page of the post's subtopic(s): its introduction page(s) first, then the rest, closest
  first. Then pages of the same BROAD topic (other subtopics) that Jev rates closely related
  (fit >= CLUSTER_BROAD_MIN). One Jev Noul per page: "is `page` closely related to `article`?"
  - that score only orders the subtopic pages; it never drops one.
  Only a huge cluster is capped: at most 1 cluster link per CLUSTER_WORDS_PER_LINK words of the
  post (pages the editor already linked count first). Cluster links don't count toward the
  anti-spam ceiling of the other links. Pages the post already links count as done.

HOW EACH MISSING ONE GETS LINKED
  a  a phrase in the post already names it: Jev scored that phrase -> page during the term
     step (the term trace). A cluster page needs only CLUSTER_TERM_MIN there, lower than an
     ordinary term link, because membership of the cluster is already strong evidence.
     -> an INJECTION on that phrase (no LLM).
  b  no phrase names it: one Jev Choice picks the paragraph where it fits best ("none"
     allowed); MiniMax then links words there, or rewords at most 6 words into an anchor
     (GENERATED_INJECTION, always marked for human review).
  A calm spot is tried first (crowding / 2 links per paragraph); if none fits, the link stacks
  rather than being dropped. Several cluster pages may share a paragraph - MiniMax links them all.

MAIN NAMES
  plan_cluster(...) -> ClusterPlan   targets, new term links, paragraphs for MiniMax, a note

SETTINGS (environment)
  CLUSTER_LINKS         1     0 = off (topic order still runs)
  CLUSTER_BROAD_MIN     0.60  fit a same-broad-topic page (another subtopic) needs
  CLUSTER_BROAD_RATED   200   broad-topic pages rated at most (introduction pages first)
  CLUSTER_WORDS_PER_LINK 50   the cap for huge clusters: 1 cluster link per this many words
  CLUSTER_TERM_MIN      0.40  term-trace fit that's enough for a cluster page's phrase
"""
from __future__ import annotations

import _paths  # noqa: F401  (finds the shared core/ folder)
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin

import term_linker
from topic_engine import norm_url


def _f(name, d):
    return float(os.environ.get(name, d))


ON = os.environ.get("CLUSTER_LINKS", "1") == "1"
BROAD_MIN = _f("CLUSTER_BROAD_MIN", "0.60")
BROAD_RATED = int(_f("CLUSTER_BROAD_RATED", "200"))
WORDS_PER_LINK = _f("CLUSTER_WORDS_PER_LINK", "50")
TERM_MIN = _f("CLUSTER_TERM_MIN", "0.40")
# Jev picks the exact words for a cluster page in its paragraph; when they already work as the
# anchor (this fit or more), they're linked as they are - no MiniMax at all
PHRASE_DIRECT = _f("CLUSTER_PHRASE_DIRECT", "0.60")
PHRASE_OPTIONS = 150             # candidate phrases per paragraph shown to Jev
MAX_PARAGRAPH_OPTIONS = 120      # a Jev Choice takes up to 254 options; long posts are cut here
PARAGRAPH_CHARS = 260
OPTION_CHARS_TOTAL = 18000       # all paragraph options together (~6k tokens), so one question fits a request


@dataclass
class ClusterTarget:
    page: object                 # inventory Page
    kind: str                    # "hub" | "spoke" (same subtopic) | "broad" (same broad topic)
    fit: float                   # Jev: closely related to the post (0-1)
    status: str = "missing"      # "already linked" | "term" | "minimax" | "no place found"
    node_id: str = ""


@dataclass
class ClusterPlan:
    targets: List[ClusterTarget] = field(default_factory=list)
    term_links: List = field(default_factory=list)                         # TermLink objects to add
    minimax: List[Tuple[str, object, float]] = field(default_factory=list)  # (node_id, page, fit); a node may repeat
    phrases: Dict[Tuple[str, int], str] = field(default_factory=dict)       # (node_id, page id) -> words Jev picked
    backups: Dict[int, Tuple[str, str]] = field(default_factory=dict)       # page id -> (2nd paragraph, its words)
    note: str = ""
    # every page of the cluster, chosen or not: {"page", "fit", "kind", "why"} (for the web app)
    rated: List[Dict] = field(default_factory=list)


# ==========================================================================
# 1. which cluster pages should the post link?
# ==========================================================================
def _cluster_pages(st, post_id: int, blocked: Set[int]) -> Tuple[List[int], Set[int], bool]:
    """(page ids in the post's subtopics, hub ids among them, is the post itself a hub?)"""
    subs = st.subs_of.get(post_id, [])
    pages, hubs = [], set()
    for s in subs:
        for pid in st.pages_in.get(s, []):
            if pid == post_id or pid in blocked or pid in pages:
                continue
            pages.append(pid)
            if st.role.get(pid) == "intro":
                hubs.add(pid)
    return pages, hubs, st.role.get(post_id) == "intro"


def _broad_pages(st, post_id: int, blocked: Set[int], exclude: Set[int]) -> List[int]:
    """Pages of the post's broad topic(s) outside its subtopics - introduction pages first."""
    mine = set(st.broads_of.get(post_id, [])) or {st.topics[s]["broad"] for s in st.subs_of.get(post_id, [])}
    if not mine:
        return []
    out = [pid for pid, bs in st.broads_of.items()
           if pid != post_id and pid not in blocked and pid not in exclude and mine & set(bs)]
    out.sort(key=lambda p: st.role.get(p) != "intro")
    return out[:BROAD_RATED]


def cluster_cap(words: int) -> int:
    """Most cluster links a post this long gets - only bites on a huge cluster."""
    return max(3, -(-int(words) // int(max(1, WORDS_PER_LINK))))


def _rate(jev, post_state: Dict, pids: List[int], inv) -> Dict[int, float]:
    """One Jev yes/no per page: is it closely related to the article?"""
    import topic_maps as tm
    spec = {}
    for pid in pids:
        p = inv.get(pid)
        spec[f"p{pid}"] = {"type": "noul",
                           "criteria": {"true": "Same subject - a reader of the article would want this page next",
                                        "false": "A different subject, or only loosely connected"},
                           "instructions": {"page": tm._page_obj(p.title, p.meta or "", getattr(p, "page_type", ""),
                                                                 getattr(p, "outline", "")),
                                            "question": "Is `page` closely related to `article`?"}}
    if not spec:
        return {}
    ans = tm._batched(jev, "cluster", post_state, spec)
    return {pid: ans.get(f"p{pid}", {}).get("noul", 0.0) for pid in pids}


def choose_targets(st, inv, post_id: int, fits: Dict[int, float], hubs: Set[int], is_hub: bool,
                   sub_pages: List[int], broad_pages: List[int], cap: int,
                   done: Set[int] = frozenset()) -> Tuple[List[ClusterTarget], Dict[int, str]]:
    """
    Every subtopic page (introduction pages first, then pages already linked, then closest first),
    then broad-topic pages Jev rates closely related. Beyond `cap`, the rest wait.
    Returns (targets, {page id: why it isn't a target}).
    """
    order = sorted(sub_pages, key=lambda p: (not (p in hubs and not is_hub), p not in done, -fits.get(p, 0.0)))
    tiers = [(pid, "hub" if pid in hubs and not is_hub else "spoke") for pid in order]
    close = [p for p in broad_pages if fits.get(p, 0.0) >= BROAD_MIN]
    close.sort(key=lambda p: (p not in done, -fits.get(p, 0.0)))
    tiers += [(pid, "broad") for pid in close]
    out, why = [], {}
    for pid, kind in tiers:
        if len(out) >= cap:
            why[pid] = f"beyond the {cap} cluster links a post this long gets"
            continue
        out.append(ClusterTarget(inv.get(pid), kind, fits.get(pid, 0.0)))
    for pid in broad_pages:
        if fits.get(pid, 0.0) < BROAD_MIN:
            why[pid] = f"other subtopic, less related (fit {fits.get(pid, 0.0):.2f}, needs {BROAD_MIN:.2f})"
    return out, why


# ==========================================================================
# 2. link each missing one
# ==========================================================================
def _from_trace(t: ClusterTarget, trace: Dict[str, List[Dict]], order: Dict[str, int], ok_node, taken) -> Optional[object]:
    """A phrase Jev already scored for this page (term step), first good mention in reading order."""
    pid = t.page.id
    hits = []
    for nid, spans in trace.items():
        if not ok_node(nid):
            continue
        for sp in spans:
            fit = (sp.get("fit") or {}).get(pid, (sp.get("fit") or {}).get(str(pid), 0.0))
            if fit >= TERM_MIN and term_linker.anchor_ok(sp["term"], fit) and not taken(nid, sp["start"], sp["end"]):
                hits.append((order.get(nid, 0), sp["start"], fit, nid, sp))
    if not hits:
        return None
    top = max(h[2] for h in hits)
    o, start, fit, nid, sp = min(h for h in hits if h[2] >= top - term_linker.FIRST_MENTION_SLACK)
    return term_linker.TermLink(nid, sp["term"], start, t.page, fit, 0.0, {})


def _pick_paragraphs(jev, post_state: Dict, targets: List[ClusterTarget], options) -> Dict[int, List[str]]:
    """Jev Choices, one per page, in one request: the paragraph where a link to it fits best,
    then the runner-up. {page id: [node id, 2nd node id]} for the pages that got one."""
    import topic_maps as tm
    if not options or not targets:
        return {}
    options = options[:MAX_PARAGRAPH_OPTIONS]
    chars = max(80, min(PARAGRAPH_CHARS, OPTION_CHARS_TOTAL // len(options)))   # stay within one request
    crit = {f"n_{n.node_id}": n.text[:chars] for n in options}
    crit["none"] = "No paragraph talks about what the page covers"
    spec = {}
    for t in targets:
        p = t.page
        spec[f"p{p.id}"] = {"type": "choice", "criteria": crit, "instructions": {
            "page": tm._page_obj(p.title, p.meta or "", getattr(p, "page_type", ""), getattr(p, "outline", "")),
            "question": "In which paragraph of `article` would a link to `page` fit most naturally, "
                        "because the paragraph talks about what `page` covers?"}}
    ans = tm._batched(jev, "cluster", post_state, spec)
    out = {}
    for t in targets:
        a = ans.get(f"p{t.page.id}", {})
        ch = a.get("choice")
        if not ch or ch == "none":
            continue
        ranked = [k for k, v in sorted((a.get("probabilities") or {}).items(), key=lambda kv: -kv[1])
                  if k != "none" and k != ch and v >= 0.05]
        out[t.page.id] = [ch[2:]] + [k[2:] for k in ranked[:1]]
    return out


def phrase_options(text: str, blocked=()) -> List[Tuple[int, str]]:
    """(start, phrase) a link could sit on: 1-6 words in one stretch of a sentence, anchor-shaped,
    the first occurrence of those words, never over an existing link."""
    toks = [(m.start(), m.end()) for m in term_linker.WORD_RE.finditer(text)]
    out = []
    for a in range(len(toks)):
        for b in range(a + 1, min(len(toks), a + 6) + 1):
            if b - 1 > a and term_linker._GAP_BREAK.search(text[toks[b - 2][1]:toks[b - 1][0]]):
                break                          # crossed a comma / full stop: longer spans would too
            s, e = toks[a][0], toks[b - 1][1]
            phrase = text[s:e]
            if any(s < y and x < e for x, y in blocked) or text.find(phrase) != s:
                continue
            if term_linker.anchor_ok(phrase, 1.0):
                out.append((s, phrase))
    if len(out) > PHRASE_OPTIONS:                # long paragraph: multi-word phrases first
        out = sorted(out, key=lambda o: (len(o[1].split()) < 2, o[0]))[:PHRASE_OPTIONS]
        out.sort()
    return out


def _pick_phrases(jev, post_state: Dict, items: List[Tuple[object, object, list]]) -> Dict[Tuple[str, int], Tuple[int, str]]:
    """items: (page, node, blocked spans). One Jev Choice each, in one request: which words in the
    paragraph are about what the page covers - where its link should sit (as they are, or reworded).
    {(node id, page id): (start, phrase)}."""
    import topic_maps as tm
    spec, opts = {}, {}
    for k, (page, node, blocked) in enumerate(items):
        o = phrase_options(node.text, blocked)
        if not o:
            continue
        opts[k] = o
        crit = {f"w{i}": ph for i, (_, ph) in enumerate(o)}
        crit["none"] = "None of these words are about what the page covers"
        spec[f"q{k}"] = {"type": "choice", "criteria": crit, "instructions": {
            "paragraph": node.text[:2000],
            "page": tm._page_obj(page.title, page.meta or "", getattr(page, "page_type", ""), getattr(page, "outline", "")),
            "question": "Which words in `paragraph` are about what `page` covers - the words a link to `page` "
                        "should sit on, as they are or slightly reworded?"}}
    if not spec:
        return {}
    ans = tm._batched(jev, "cluster", post_state, spec)
    out = {}
    for k, o in opts.items():
        ch = (ans.get(f"q{k}") or {}).get("choice")
        if ch and ch != "none" and ch[1:].isdigit() and int(ch[1:]) < len(o):
            page, node, _ = items[k]
            out[(node.node_id, page.id)] = o[int(ch[1:])]
    return out


def _rate_phrases(jev, post_state: Dict, items: List[Tuple[object, object, str]]) -> List[float]:
    """items: (page, node, phrase) - would a reader clicking those words want that page? (the same
    question phrase links get)."""
    import topic_maps as tm
    spec = {}
    for k, (page, node, phrase) in enumerate(items):
        cp = tm._page_obj(page.title, page.meta or "", getattr(page, "page_type", ""), getattr(page, "outline", ""))
        spec[f"q{k}"] = {"type": "noul", "criteria": {"true": term_linker.TERM_TRUE, "false": term_linker.TERM_FALSE},
                         "instructions": {"paragraph": node.text[:2000], "candidate_page": cp,
                                          "question": term_linker.Q_TERM_FIT.format(term=phrase)}}
    if not spec:
        return []
    ans = tm._batched(jev, "cluster", post_state, spec)
    return [(ans.get(f"q{k}") or {}).get("noul", 0.0) for k in range(len(items))]


def link_spans_of(node) -> List[Tuple[int, int]]:
    out, text = [], node.text or ""
    for l in getattr(node, "existing_links", []) or []:
        i = text.find(l.anchor_text or "\x00")
        if i >= 0 and l.anchor_text:
            out.append((i, i + len(l.anchor_text)))
    return out


def plan_cluster(jev, st, inv, post_id: int, post_title: str, nodes, linkable, chosen, trace: Dict,
                 order: Dict[str, int], crowd, blocked: Set[int], busy_nodes: Set[str] = frozenset(),
                 opening: Optional[str] = None, swapped: Optional[Dict[int, int]] = None) -> ClusterPlan:
    """
    nodes      every parsed node (existing links are read from them)
    linkable   nodes that may get a link
    chosen     term links already selected this run
    busy_nodes (kept for callers; paragraphs with other links may now also take cluster links)
    swapped    {old page: new page} - editor links Jev repointed this run
    """
    swapped = swapped or {}
    plan = ClusterPlan()
    pages, hubs, is_hub = _cluster_pages(st, post_id, blocked)
    if not st.subs_of.get(post_id):
        plan.note = "the post is in no subtopic of the map - no cluster links"
        return plan
    broad = _broad_pages(st, post_id, blocked, set(pages))
    if not pages and not broad:
        plan.note = "the post's subtopic and broad topic have no other pages yet"
        return plan
    heads = [n.text for n in nodes if n.tag_name in ("h2", "h3")]
    intro = " ".join(n.text for n in linkable[:3])
    post_state = {"article": {"title": post_title, "headings": " | ".join(heads)[:2000], "intro": intro[:1200]}}
    fits = _rate(jev, post_state, pages + broad, inv)

    # already linked: an existing link in the post, or a term link chosen this run
    by_url = {norm_url(p.url): pid for pid, p in inv.pages.items()}
    base = inv.get(post_id).url if inv.get(post_id) else ""
    existing = {by_url.get(norm_url(urljoin(base, l.href))) for n in nodes for l in n.existing_links}
    existing = (existing - set(swapped)) | set(swapped.values())
    linked = existing | {t.page.id for t in chosen}

    words = sum(len(n.text.split()) for n in nodes if n.tag_name not in ("h1", "h2", "h3", "h4", "h5", "h6"))
    cap = cluster_cap(words)
    plan.targets, why = choose_targets(st, inv, post_id, fits, hubs, is_hub, pages, broad, cap, linked)
    chosen_ids = {t.page.id for t in plan.targets}
    for pid in sorted(pages + broad, key=lambda p: (p in broad, -fits.get(p, 0))):
        kind = "broad" if pid in broad else "hub" if pid in hubs else "spoke"
        if pid not in chosen_ids and pid in broad and fits.get(pid, 0) < BROAD_MIN:
            continue                      # the many unrelated broad-topic pages aren't listed
        plan.rated.append({"page": inv.get(pid), "fit": fits.get(pid, 0.0), "kind": kind,
                           "why": "chosen" if pid in chosen_ids else why.get(pid, "not chosen")})

    per_node: Dict[str, int] = {}
    spans: Dict[str, List[Tuple[int, int]]] = {}
    for t in chosen:
        per_node[t.node_id] = per_node.get(t.node_id, 0) + 1
        spans.setdefault(t.node_id, []).append((t.start, t.start + len(t.anchor)))
    for n in nodes:
        per_node[n.node_id] = per_node.get(n.node_id, 0) + len(n.existing_links)
    linkable_ids = {n.node_id for n in linkable}

    def calm(nid):
        return nid in linkable_ids and per_node.get(nid, 0) < term_linker.MAX_LINKS_PER_NODE and crowd.fits(nid)

    def ok_node(nid):          # stacking never costs a link: a busy paragraph is the last resort, not a no
        return nid in linkable_ids

    def taken(nid, a, b):
        return any(a < y and x < b for x, y in spans.get(nid, []))

    def note_link(nid):
        per_node[nid] = per_node.get(nid, 0) + 1
        crowd.add(nid)

    missing = []
    by_phrase = {t.page.id: t.node_id for t in chosen}
    for t in plan.targets:
        if t.page.id in swapped.values():
            t.status = "repointed"            # an editor link Jev moved to this page
            continue
        if t.page.id in existing:
            t.status = "already linked"       # the editor's link, kept as published
            continue
        if t.page.id in by_phrase:
            t.status, t.node_id = "term", by_phrase[t.page.id]   # the phrase step linked it this run
            continue
        tl = _from_trace(t, trace, order, calm, taken) or _from_trace(t, trace, order, ok_node, taken)
        if tl is not None:
            t.status, t.node_id = "term", tl.node_id
            plan.term_links.append(tl)
            spans.setdefault(tl.node_id, []).append((tl.start, tl.start + len(tl.anchor)))
            note_link(tl.node_id)
            continue
        missing.append(t)

    # no phrase names it: Jev picks a paragraph, MiniMax writes (or rewords) the anchor there.
    # Calm paragraphs first, all in one request; pages that fit none of them get a second
    # request over every paragraph (the link stacks rather than goes).
    options = [n for n in linkable if n.node_id != opening
               and n.tag_name not in ("h1", "h2", "h3", "h4", "h5", "h6") and ok_node(n.node_id)
               and len(n.text.split()) >= 8]
    quiet = [n for n in options if calm(n.node_id)]
    picks = _pick_paragraphs(jev, post_state, missing, quiet)
    rest = [t for t in missing if t.page.id not in picks]
    if rest and len(quiet) < len(options):
        picks.update(_pick_paragraphs(jev, post_state, rest, options))
    picks = {pid: ([v] if isinstance(v, str) else list(v)) for pid, v in picks.items()}
    by_node = {n.node_id: n for n in nodes}

    # Jev picks the words in each chosen paragraph (and the runner-up), then rates them as an anchor:
    # good enough -> linked as they are; otherwise MiniMax rewords exactly those words
    items = [(t.page, by_node[nid], spans.get(nid, []) + link_spans_of(by_node[nid]))
             for t in missing for nid in picks.get(t.page.id, [])[:2] if nid in by_node]
    words = _pick_phrases(jev, post_state, items) if items else {}
    firsts = [(t, picks[t.page.id][0]) for t in missing if t.page.id in picks]
    to_rate = [(t.page, by_node[nid], words[(nid, t.page.id)][1]) for t, nid in firsts if (nid, t.page.id) in words]
    rated = dict(zip([(n.node_id, pg.id) for pg, n, _ in to_rate], _rate_phrases(jev, post_state, to_rate)))
    for t in sorted(missing, key=lambda t: -t.fit):
        ranked = picks.get(t.page.id, [])
        nid = ranked[0] if ranked else None
        if nid is None or not ok_node(nid):
            t.status = "no place found"
            continue
        w = words.get((nid, t.page.id))
        fit = rated.get((nid, t.page.id), 0.0)
        if w and fit >= PHRASE_DIRECT and term_linker.anchor_ok(w[1], fit) and not taken(nid, w[0], w[0] + len(w[1])):
            tl = term_linker.TermLink(nid, w[1], w[0], t.page, fit, 0.0, {})
            plan.term_links.append(tl)
            spans.setdefault(nid, []).append((w[0], w[0] + len(w[1])))
            note_link(nid)
            t.status, t.node_id = "term", nid
            continue
        note_link(nid)
        t.status, t.node_id = "minimax", nid
        plan.minimax.append((nid, t.page, t.fit))
        if w and not taken(nid, w[0], w[0] + len(w[1])):
            plan.phrases[(nid, t.page.id)] = w[1]
        if len(ranked) > 1 and ranked[1] in by_node and ok_node(ranked[1]):
            w2 = words.get((ranked[1], t.page.id))
            plan.backups[t.page.id] = (ranked[1], w2[1] if w2 else "")

    role = "hub" if is_hub else "spoke"
    sub_names = ", ".join(st.topics[s]["name"] for s in st.subs_of.get(post_id, []))
    counts = {k: sum(1 for t in plan.targets if t.status == k)
              for k in ("already linked", "term", "minimax", "no place found")}
    n_broad = sum(1 for t in plan.targets if t.kind == "broad")
    plan.note = (f"post is a {role} of: {sub_names}; {len(pages)} subtopic pages + {n_broad} closely related "
                 f"broad-topic pages aimed for (cap {cap}), {len(plan.targets)} targets "
                 f"({counts['already linked']} already linked, {counts['term']} by phrase, "
                 f"{counts['minimax']} to MiniMax, {counts['no place found']} no place found)")
    return plan
