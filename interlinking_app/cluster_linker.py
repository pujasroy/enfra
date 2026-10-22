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
  One Jev Noul per cluster page: "is `page` closely related to `article`?"
    the post is a spoke  -> its hub (fit >= CLUSTER_HUB_MIN) + up to CLUSTER_SIBLINGS spokes
    the post is the hub  -> up to CLUSTER_SPOKES spokes
  Spokes need fit >= CLUSTER_SIBLING_MIN. Pages the post already links (an existing link or
  a term link chosen this run) count as done.

HOW EACH MISSING ONE GETS LINKED
  a  a phrase in the post already names it: Jev scored that phrase -> page during the term
     step (the term trace). A cluster page needs only CLUSTER_TERM_MIN there, lower than an
     ordinary term link, because membership of the cluster is already strong evidence.
     -> an INJECTION on that phrase (no LLM).
  b  no phrase names it: one Jev Choice picks the paragraph where it fits best ("none"
     allowed); MiniMax then links words there, or rewords at most 6 words into an anchor
     (GENERATED_INJECTION, always marked for human review).
  Crowding and the 2-links-per-paragraph limit apply as everywhere else.

MAIN NAMES
  plan_cluster(...) -> ClusterPlan   targets, new term links, paragraphs for MiniMax, a note

SETTINGS (environment)
  CLUSTER_LINKS         1     0 = off (topic order still runs)
  CLUSTER_HUB_MIN       0.40  fit the hub needs
  CLUSTER_SIBLING_MIN   0.60  fit a spoke needs
  CLUSTER_SIBLINGS      4     spokes a spoke post links at most
  CLUSTER_SPOKES        8     spokes the hub post links at most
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
HUB_MIN = _f("CLUSTER_HUB_MIN", "0.40")
SIBLING_MIN = _f("CLUSTER_SIBLING_MIN", "0.60")
MAX_SIBLINGS = int(_f("CLUSTER_SIBLINGS", "4"))
MAX_SPOKES = int(_f("CLUSTER_SPOKES", "8"))
TERM_MIN = _f("CLUSTER_TERM_MIN", "0.40")
MAX_PARAGRAPH_OPTIONS = 120      # a Jev Choice takes up to 254 options; long posts are cut here
PARAGRAPH_CHARS = 260
OPTION_CHARS_TOTAL = 18000       # all paragraph options together (~6k tokens), so one question fits a request


@dataclass
class ClusterTarget:
    page: object                 # inventory Page
    kind: str                    # "hub" | "spoke"
    fit: float                   # Jev: closely related to the post (0-1)
    status: str = "missing"      # "already linked" | "term" | "minimax" | "no place found"
    node_id: str = ""


@dataclass
class ClusterPlan:
    targets: List[ClusterTarget] = field(default_factory=list)
    term_links: List = field(default_factory=list)                         # TermLink objects to add
    minimax: List[Tuple[str, object, float]] = field(default_factory=list)  # (node_id, page, fit)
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


def choose_targets(st, inv, post_id: int, fits: Dict[int, float], hubs: Set[int], is_hub: bool) -> List[ClusterTarget]:
    out: List[ClusterTarget] = []
    if not is_hub:
        best_hub = max((h for h in hubs if fits.get(h, 0) >= HUB_MIN), key=lambda h: fits[h], default=None)
        if best_hub is not None:
            out.append(ClusterTarget(inv.get(best_hub), "hub", fits[best_hub]))
    spokes = sorted((pid for pid in fits if pid not in hubs and fits[pid] >= SIBLING_MIN), key=lambda p: -fits[p])
    for pid in spokes[: MAX_SPOKES if is_hub else MAX_SIBLINGS]:
        out.append(ClusterTarget(inv.get(pid), "spoke", fits[pid]))
    return out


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


def _pick_paragraph(jev, post_state: Dict, t: ClusterTarget, options) -> Optional[str]:
    """One Jev Choice: the paragraph where a link to this page fits best, or None."""
    import topic_maps as tm
    if not options:
        return None
    options = options[:MAX_PARAGRAPH_OPTIONS]
    chars = max(80, min(PARAGRAPH_CHARS, OPTION_CHARS_TOTAL // len(options)))   # stay within one request
    crit = {f"n_{n.node_id}": n.text[:chars] for n in options}
    crit["none"] = "No paragraph talks about what the page covers"
    p = t.page
    q = {"type": "choice", "criteria": crit, "instructions": {
        "page": tm._page_obj(p.title, p.meta or "", getattr(p, "page_type", ""), getattr(p, "outline", "")),
        "question": "In which paragraph of `article` would a link to `page` fit most naturally, "
                    "because the paragraph talks about what `page` covers?"}}
    ch = tm._ask(jev, "cluster", post_state, {"q": q}).get("q", {}).get("choice")
    return ch[2:] if ch and ch != "none" else None


def plan_cluster(jev, st, inv, post_id: int, post_title: str, nodes, linkable, chosen, trace: Dict,
                 order: Dict[str, int], crowd, blocked: Set[int], busy_nodes: Set[str],
                 opening: Optional[str] = None) -> ClusterPlan:
    """
    nodes      every parsed node (existing links are read from them)
    linkable   nodes that may get a link
    chosen     term links already selected this run
    busy_nodes paragraphs that already have a decision (no MiniMax edit there)
    """
    plan = ClusterPlan()
    pages, hubs, is_hub = _cluster_pages(st, post_id, blocked)
    if not st.subs_of.get(post_id):
        plan.note = "the post is in no subtopic of the map - no cluster links"
        return plan
    if not pages:
        plan.note = "the post's subtopic has no other pages yet"
        return plan
    heads = [n.text for n in nodes if n.tag_name in ("h2", "h3")]
    intro = " ".join(n.text for n in linkable[:3])
    post_state = {"article": {"title": post_title, "headings": " | ".join(heads)[:2000], "intro": intro[:1200]}}
    fits = _rate(jev, post_state, pages, inv)
    plan.targets = choose_targets(st, inv, post_id, fits, hubs, is_hub)
    chosen_ids = {t.page.id for t in plan.targets}
    limit = MAX_SPOKES if is_hub else MAX_SIBLINGS
    for pid in sorted(pages, key=lambda p: -fits.get(p, 0)):
        hub = pid in hubs and not is_hub
        bar = HUB_MIN if hub else SIBLING_MIN
        why = ("chosen" if pid in chosen_ids else
               f"less related (fit {fits.get(pid, 0):.2f}, needs {bar:.2f})" if fits.get(pid, 0) < bar else
               "another intro page of the subtopic fits better" if hub else
               f"beyond the {limit} closest spokes")
        plan.rated.append({"page": inv.get(pid), "fit": fits.get(pid, 0.0), "kind": "hub" if pid in hubs else "spoke",
                           "why": why})

    # already linked: an existing link in the post, or a term link chosen this run
    by_url = {norm_url(p.url): pid for pid, p in inv.pages.items()}
    base = inv.get(post_id).url if inv.get(post_id) else ""
    existing = {by_url.get(norm_url(urljoin(base, l.href))) for n in nodes for l in n.existing_links}
    linked = existing | {t.page.id for t in chosen}
    per_node: Dict[str, int] = {}
    spans: Dict[str, List[Tuple[int, int]]] = {}
    for t in chosen:
        per_node[t.node_id] = per_node.get(t.node_id, 0) + 1
        spans.setdefault(t.node_id, []).append((t.start, t.start + len(t.anchor)))
    for n in nodes:
        per_node[n.node_id] = per_node.get(n.node_id, 0) + len(n.existing_links)
    linkable_ids = {n.node_id for n in linkable}

    def ok_node(nid):
        return nid in linkable_ids and per_node.get(nid, 0) < term_linker.MAX_LINKS_PER_NODE and crowd.fits(nid)

    def taken(nid, a, b):
        return any(a < y and x < b for x, y in spans.get(nid, []))

    missing = []
    for t in plan.targets:
        if t.page.id in linked:
            t.status = "already linked"
            continue
        tl = _from_trace(t, trace, order, ok_node, taken)
        if tl is not None:
            t.status, t.node_id = "term", tl.node_id
            plan.term_links.append(tl)
            per_node[tl.node_id] = per_node.get(tl.node_id, 0) + 1
            spans.setdefault(tl.node_id, []).append((tl.start, tl.start + len(tl.anchor)))
            crowd.add(tl.node_id)
            continue
        missing.append(t)

    # no phrase names it: Jev picks a paragraph, MiniMax writes (or rewords) the anchor there
    options = [n for n in linkable if n.node_id not in busy_nodes and n.node_id != opening
               and n.tag_name not in ("h1", "h2", "h3", "h4", "h5", "h6") and ok_node(n.node_id)
               and len(n.text.split()) >= 8]
    used_nodes: Set[str] = set()
    for t in missing:                  # best pages first; each takes a paragraph nobody else has
        nid = _pick_paragraph(jev, post_state, t, [n for n in options if n.node_id not in used_nodes])
        if nid is None or not ok_node(nid):
            t.status = "no place found"
            continue
        used_nodes.add(nid)
        crowd.add(nid)
        t.status, t.node_id = "minimax", nid
        plan.minimax.append((nid, t.page, t.fit))

    role = "hub" if is_hub else "spoke"
    sub_names = ", ".join(st.topics[s]["name"] for s in st.subs_of.get(post_id, []))
    counts = {k: sum(1 for t in plan.targets if t.status == k)
              for k in ("already linked", "term", "minimax", "no place found")}
    plan.note = (f"post is a {role} of: {sub_names}; {len(pages)} cluster pages rated, {len(plan.targets)} chosen "
                 f"({counts['already linked']} already linked, {counts['term']} by phrase, "
                 f"{counts['minimax']} to MiniMax, {counts['no place found']} no place found)")
    return plan

