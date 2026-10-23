"""
jev_linker.py - step 4: decide which page each paragraph links to, using Jev.
=============================================================================

WHERE IT SITS
  pipeline.py calls select_targets() once per post. It returns one NodeDecision per
  node: term links (phrase -> page), or a fallback page for MiniMax, or nothing.
  Pages are only ever title + meta description (inventory.py) - no embeddings.

TWO ROUTES
  A  TERM LINKS (first, for every paragraph) - term_linker.py
       find page terms verbatim in the text -> Jev judges which page each term
       should link -> select_links picks the best set for the whole post
       (one link per page, first mention, anti-spam ceiling, placement nudges).
       With TOPIC_PIPELINE=1, topic_engine.topic_order then moves a subtopic's
       first plain mention to its introduction page.
  C  CLUSTER LINKS (TOPIC_PIPELINE=1) - cluster_linker.py
       every page of the post's subtopic + closely related broad-topic pages: on a phrase Jev already scored,
       or in a paragraph Jev picks, where MiniMax must link (rewording <=6 words).
  B  FALLBACK (paragraphs no term covered, and any paragraph with a dead link)
       Stage 1  per SECTION (each H2 starts one; before the first H2 = the intro):
                section text vs the whole inventory, groups of <=250 pages, one
                Choice per group -> a shortlist. Cached per section; on the next
                refresh, pages added or edited since are re-checked (one Noul each)
                and removed pages dropped, so a new better page is never missed.
                Small sites skip Stage 1: the whole inventory is the shortlist.
       Stage 2  per PARAGRAPH: one Choice over the shortlist -> top ~10.
       Stage 3  per PARAGRAPH: one Noul per finalist (yes/no relevance) + one Choice
                over finalists + "none" -> the pick.
       A fallback link needs relevance >= FALLBACK_MIN and may use at most
       the anti-spam ceiling. MiniMax later writes its anchor.

JEV'S THREE ANSWER TYPES (core/jev_client.py)
  Choice  pick one option, with a probability per option
  Noul    yes/no, as a score 0-1
  Score   a rubric score (used by the topic tools)
  Every answer is cached by exact request (jev_answer_cache.json), so re-running an
  unchanged post costs nothing. Price: ~$0.042 per million input tokens.

MAIN NAMES
  select_targets(parsed, post_id, inv, site_key, ...) -> ({node_id: NodeDecision}, JevStats)
  NodeDecision    target / targets / term_links / source ("term" | "fallback") / requires_review
  JevStats        calls, tokens, cost and timings per stage
  is_linkable(node), build_sections(nodes), section_shortlist(...), assign_targets(...)

Settings (env vars):
  JEV_MODEL                 jev-latest          pin e.g. jev-1.13.0 in prod
  JEV_MOCK                  0                   1 = offline word-overlap stand-in (free)
  JEV_PRICE_PER_M_INPUT     0.042               $ per 1M input tokens (output is free)
  JEV_STAGE1_GROUP_SIZE     250                 pages per Stage 1 Choice (max 254)
  JEV_STAGE1_PER_GROUP      9                   pages kept from each group (at least
                                                JEV_STAGE1_TARGET=20 in total)
  JEV_STAGE1_MIN_PAGES      40                  sites with more pages than this run Stage 1
  JEV_STAGE3_DIRECT         20                  a shortlist this short skips Stage 2 (one request
                                                per paragraph instead of two)
  JEV_STAGE1_GROUPS_PER_CALL 4                  Stage 1 groups per request
  JEV_STAGE2_K              10                  finalists per node
  JEV_MAX_TARGETS           3                   pages per node handed to MiniMax
  JEV_KEEP / JEV_DROP       0.70 / 0.30         Noul thresholds (keep / review / drop)
  JEV_NONE_OVERRIDE         0.60                if Jev's pick is "none" with confidence below
                                                this but a page scored "keep", use it (flagged)
  JEV_LINKS_PER_PAGE        1                   how many paragraphs may link the same page
  JEV_CONCURRENCY           8                   Jev calls in flight at once
  JEV_QUIET                 0                   1 = no progress lines
  JEV_FALLBACK              1                   0 = term links only, no Stage 1-3 / MiniMax fallback
  FALLBACK_MIN              0.85                Stage 3 relevance a fallback page needs
  FALLBACK_SHARE            (unused)            used to cap fallback links; now every paragraph Jev is
                                                very sure about is linked, up to the anti-spam ceiling
  FALLBACK_CUE_DROP         0.15                a pointer-phrase paragraph with no phrase link: this much lower
                                                bar, first in line, and MiniMax must link the reference
  JEV_LINK_HEADINGS         0                   1 = H3-H6 headings may get term links too
  CROWD...                  see term_linker.py  crowded spots are skipped by term AND fallback links

  JEV_DELTA_KEEP            0.50                Noul needed to add a new page to a cached shortlist
  JEV_META_IN_STAGE1/2      0 / 0               send metas in Stages 1-2 too (costs more)
"""
from __future__ import annotations

import _paths  # noqa: F401  (finds the shared core/ folder)
import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

import data_dir
from inventory import Inventory, Page
# the Jev client lives in core/jev_client.py (the map app uses it too); its names are
# re-exported here so `jev_linker.JevClient` etc. keep working
from jev_client import (ANSWER_CACHE_PATH, CTA_RE, HEADING_TAGS, JEV_MODEL, MAX_OPTIONS, NONE_KEY,  # noqa: F401
                        NOULS_PER_CALL, PRICE_PER_M, JevClient, JevStats, _env_f, _env_i, _load_json,
                        _mock_answer, _save_json, _words, build_sections, is_linkable)
import cluster_linker
import term_linker
import topic_engine
import page_types

HERE = os.path.dirname(os.path.abspath(__file__))


GROUP_SIZE = min(_env_i("JEV_STAGE1_GROUP_SIZE", "250"), 254)
PER_GROUP = _env_i("JEV_STAGE1_PER_GROUP", "9")
GROUPS_PER_CALL = _env_i("JEV_STAGE1_GROUPS_PER_CALL", "4")
STAGE2_K = _env_i("JEV_STAGE2_K", "10")
MAX_TARGETS = _env_i("JEV_MAX_TARGETS", "3")
KEEP = _env_f("JEV_KEEP", "0.70")
DROP = _env_f("JEV_DROP", "0.30")
NONE_OVERRIDE = _env_f("JEV_NONE_OVERRIDE", "0.60")
LINKS_PER_PAGE = _env_i("JEV_LINKS_PER_PAGE", "1")
CONCURRENCY = max(1, _env_i("JEV_CONCURRENCY", "8"))
QUIET = os.environ.get("JEV_QUIET", "0") == "1"
FALLBACK = os.environ.get("JEV_FALLBACK", "1") == "1"
FALLBACK_MIN = _env_f("FALLBACK_MIN", "0.85")
FALLBACK_SHARE = _env_f("FALLBACK_SHARE", "0.30")
CUE_FALLBACK_DROP = _env_f("FALLBACK_CUE_DROP", "0.15")   # "check out our guide on..." paragraphs need this much less
LINK_HEADINGS = os.environ.get("JEV_LINK_HEADINGS", "0") == "1"
DELTA_KEEP = _env_f("JEV_DELTA_KEEP", "0.50")
# the editor's links: Jev re-checks each one; it moves to another page only when that page is
# clearly the better destination for the editor's own words (review_editor_links)
EDITOR_REVIEW = os.environ.get("EDITOR_REVIEW", "1") == "1"
EDITOR_SWAP_MIN = _env_f("EDITOR_SWAP_MIN", "0.75")       # fit the better page needs
EDITOR_SWAP_MARGIN = _env_f("EDITOR_SWAP_MARGIN", "0.20") # ...and this much above the editor's page
# Stage 1 runs for any site above this many pages. Below it, every section's
# shortlist is simply the whole inventory. (It used to be skipped up to 254
# pages, so on a 194-page site every paragraph's Stage 2 read all 194 titles:
# frase's GEO post spent $0.09 on Stage 2 alone.)
STAGE1_MIN_PAGES = _env_i("JEV_STAGE1_MIN_PAGES", "40")
# a section shortlist aims for about this many pages in total, split over the groups
STAGE1_TARGET = _env_i("JEV_STAGE1_TARGET", "20")
# shortlists this short skip Stage 2 and go straight to Stage 3
STAGE3_DIRECT = _env_i("JEV_STAGE3_DIRECT", "20")
META_STAGE1 = os.environ.get("JEV_META_IN_STAGE1", "0") == "1"
META_STAGE2 = os.environ.get("JEV_META_IN_STAGE2", "0") == "1"

STAGE1_CACHE_PATH = os.environ.get("JEV_STAGE1_CACHE", data_dir.path("jev_stage1_cache.json"))


Q_STAGE1 = ("Which ONE of these pages would be the most useful internal link from this section "
            "of the article? Choose none if no page is relevant to the section.")
Q_DELTA = ("Is `candidate_page` relevant enough to this section of the article that it could be "
           "a useful internal link from it?")
Q_STAGE2 = ("Which ONE of these pages would be the most useful internal link from this paragraph? "
            "Choose none if no page is relevant to the paragraph.")
Q_REL = ("Would a reader of this paragraph genuinely benefit from an internal link to "
         "`candidate_page`, because the page covers the specific topic the paragraph is discussing?")
REL_TRUE = "The page directly expands on, defines, or is the main resource for something the paragraph discusses"
REL_FALSE = "The page is only loosely related, shares a keyword but a different topic, or would distract the reader"
Q_PICK = ("Which ONE page is the best internal link to add to this paragraph? "
          "Choose none if no page is a genuinely relevant link.")


# ==========================================================================
# Results
# ==========================================================================
@dataclass
class NodeDecision:
    node_id: str
    target: Optional[Page]
    targets: List[Page]            # target first, then up to MAX_TARGETS-1 other "keep" pages
    confidence: float
    requires_review: bool
    reason: str
    relevance: Dict[int, float] = field(default_factory=dict)
    pick: Optional[int] = None          # Jev's Choice pick (None = it chose "none")
    finalists: List[int] = field(default_factory=list)
    section: int = -1                   # index of the H2 section this paragraph is in
    source: str = "fallback"            # "term" (term-first) or "fallback" (Stages 1-3)
    term_links: list = field(default_factory=list)   # term_linker.TermLink, verbatim anchors
    cue: bool = False                   # the paragraph points the reader at a page ("check out our guide on...")
    # cluster pages MiniMax must link in this paragraph (cluster_linker; several may share one,
    # next to the term links above)
    cluster_pages: list = field(default_factory=list)
    cluster_phrases: dict = field(default_factory=dict)   # page id -> the words Jev picked for it here
    cluster_fit: dict = field(default_factory=dict)       # page id -> how related Jev rates it to the post


# ==========================================================================
# Post structure (is_linkable and build_sections are in core/jev_client.py)
# ==========================================================================


def _section_text(section) -> str:
    return " ".join(n.text for n in section["nodes"])[:6000]


def _context(node, section_nodes) -> str:
    ids = [n.node_id for n in section_nodes]
    i = ids.index(node.node_id) if node.node_id in ids else 0
    return " ".join(n.text for n in section_nodes[max(0, i - 2): i + 3])[:1500]


def _kind(page: Page) -> str:
    """'integration page', 'solution page', ... - empty for blog posts (their requests stay as before)."""
    return page_types.label(getattr(page, "page_type", "blog"))


def _label(page: Page, with_meta: bool) -> str:
    kind = _kind(page)
    text = f"{page.title} — {page.meta[:300]}" if with_meta and page.meta else page.title
    return f"[{kind}] {text}" if kind else text


def _ranked(probs: Dict[str, float], k: int) -> List[int]:
    items = sorted(((key, v) for key, v in probs.items() if key != NONE_KEY and v > 0),
                   key=lambda kv: kv[1], reverse=True)[:k]
    return [int(key[1:]) for key, _ in items]


# ==========================================================================
# Stage 1 (with cache + delta)
# ==========================================================================
def _stage1_full(jev: JevClient, state: Dict, page_ids: List[int], inv: Inventory) -> List[int]:
    # Deterministic shuffle so same-topic pages (often adjacent ids) spread
    # across groups instead of crowding one group and splitting its score.
    ordered = sorted(page_ids, key=lambda pid: hashlib.md5(str(pid).encode()).hexdigest())
    groups = [ordered[i:i + GROUP_SIZE] for i in range(0, len(ordered), GROUP_SIZE)]
    shortlist: List[int] = []

    def run(gidx: List[int]) -> Dict:
        spec = {}
        for gi in gidx:
            crit = {f"p{pid}": _label(inv.get(pid), META_STAGE1) for pid in groups[gi]}
            crit[NONE_KEY] = "None of these pages is relevant to this section"
            spec[f"g{gi}"] = {"type": "choice", "instructions": Q_STAGE1, "criteria": crit}
        try:
            return jev.ask("stage1", state, spec)
        except Exception as exc:  # request too long for the model -> split it
            if "max_tokens" in str(exc).lower() and len(gidx) > 1:
                h = len(gidx) // 2
                return {**run(gidx[:h]), **run(gidx[h:])}
            raise

    # keep PER_GROUP per group, but at least STAGE1_TARGET overall: a one-group
    # site keeps its top 20, a three-group site 9 per group (27)
    per_group = max(PER_GROUP, -(-STAGE1_TARGET // max(1, len(groups))))
    idx = list(range(len(groups)))
    for s in range(0, len(idx), GROUPS_PER_CALL):
        for ans in run(idx[s:s + GROUPS_PER_CALL]).values():
            shortlist.extend(_ranked(ans["probabilities"], per_group))
    return shortlist


def _stage1_delta(jev: JevClient, state: Dict, page_ids: List[int], inv: Inventory) -> List[int]:
    """Absolute yes/no for each new/edited page against the section."""
    keep: List[int] = []
    for s in range(0, len(page_ids), NOULS_PER_CALL):
        chunk = page_ids[s:s + NOULS_PER_CALL]
        spec = {}
        for pid in chunk:
            p = inv.get(pid)
            cp = {"title": p.title, **({"summary": p.meta} if p.meta else {}),
                  **({"page_type": _kind(p)} if _kind(p) else {})}
            spec[f"d{pid}"] = {"type": "noul", "instructions": {"candidate_page": cp, "question": Q_DELTA}}
        ans = jev.ask("delta", state, spec)
        keep.extend(pid for pid in chunk if ans[f"d{pid}"]["noul"] >= DELTA_KEEP)
    return keep


def self_ids(inv: Inventory, post_id: int) -> Set[int]:
    """
    The post itself, plus any other inventory entry that IS the post under
    another URL - an old slug that redirects here shows up in sitemaps with
    the same title. Linking any of these would be a self-link.
    """
    me = inv.get(post_id)
    out = {post_id}
    if me is None:
        return out
    key = re.sub(r"\W+", " ", (me.title or "").lower()).strip()
    url = (me.url or "").split("#")[0].rstrip("/")
    for pid, p in inv.pages.items():
        if (key and re.sub(r"\W+", " ", (p.title or "").lower()).strip() == key) or \
                (url and (p.url or "").split("#")[0].rstrip("/") == url):
            out.add(pid)
    return out


def duplicate_ids(inv: Inventory, exclude: Set[int] = frozenset(),
                  site_anchors: Optional[Dict] = None) -> Set[int]:
    """
    Ids of pages that repeat another page's title - all but one per title.
    The one kept is the URL the site itself links to most (site_anchors), else
    the one whose slug matches the title best, else the newest, else the shortest.
    """
    linked: Dict[str, int] = {}
    for targets in (site_anchors or {}).values():
        for url, n in targets.items():
            k = url.split("#")[0].rstrip("/")
            linked[k] = linked.get(k, 0) + n

    def slug_fit(p: Page) -> float:
        title = set(re.findall(r"[a-z0-9]+", (p.title or "").lower()))
        slug = set(re.findall(r"[a-z0-9]+", (p.url or "").rstrip("/").rsplit("/", 1)[-1].lower()))
        return len(title & slug) / max(1, len(slug))
    groups: Dict[str, List[Page]] = {}
    for pid, p in inv.pages.items():
        if pid in exclude:
            continue
        key = re.sub(r"\W+", " ", (p.title or "").lower()).strip()
        if key:
            groups.setdefault(key, []).append(p)
    out: Set[int] = set()
    for pages in groups.values():
        if len(pages) > 1:
            keep = max(pages, key=lambda p: (linked.get((p.url or "").rstrip("/"), 0), round(slug_fit(p), 2),
                                             p.modified or "", -len(p.url or ""), -p.id))
            out |= {p.id for p in pages if p.id != keep.id}
    return out


def section_shortlist(jev: JevClient, inv: Inventory, site_key: str, post_id: int,
                      post_title: str, section: Dict, cache: Dict,
                      blocked: Optional[Set[int]] = None) -> Tuple[List[int], str]:
    me = self_ids(inv, post_id) | set(blocked or ())
    candidates = [pid for pid in inv.ids() if pid not in me]
    if len(candidates) <= STAGE1_MIN_PAGES:  # tiny site: the whole inventory is the shortlist
        return candidates, "small site, whole inventory"

    text = _section_text(section)
    state = {"article_title": post_title, "section_heading": section["heading"], "section_text": text}
    # model + mock flag in the key so a mock run never feeds a real one
    skey = hashlib.sha1(f"{JEV_MODEL}|{jev.mock}|{site_key}|{post_id}|{section['heading']}|{text}"
                        .encode()).hexdigest()
    hit = cache.get(skey)

    if hit is None:
        jev.count("sections_full")
        how = "scored fresh"
        shortlist = _stage1_full(jev, state, candidates, inv)
    else:
        jev.count("sections_reused")
        how = "reused"
        since = hit["version"]
        gone = set(inv.removed_since(since))
        delta = [pid for pid in inv.changed_since(since) if pid not in me]
        shortlist = [pid for pid in hit["shortlist"]
                     if pid not in gone and pid not in me and inv.get(pid) is not None and pid not in delta]
        if delta:
            jev.count("delta_pages_checked", len(delta))
            added = _stage1_delta(jev, state, delta, inv)
            jev.count("delta_pages_added", len(added))
            shortlist.extend(added)
            how = f"reused, {len(delta)} new/edited pages re-checked, {len(added)} added"

    shortlist = list(dict.fromkeys(shortlist))
    cache[skey] = {"version": inv.version, "shortlist": shortlist, "post_id": post_id,
                   "heading": section["heading"], "updated": time.time()}
    return shortlist, how


# ==========================================================================
# Stages 2-3
# ==========================================================================
def _stage2(jev: JevClient, state: Dict, shortlist: List[int], inv: Inventory) -> List[int]:
    if not shortlist:
        return []
    chunks = [shortlist[i:i + MAX_OPTIONS] for i in range(0, len(shortlist), MAX_OPTIONS)]
    spec = {}
    for ci, chunk in enumerate(chunks):
        crit = {f"p{pid}": _label(inv.get(pid), META_STAGE2) for pid in chunk}
        crit[NONE_KEY] = "None of these pages is relevant to this paragraph"
        spec[f"pick{ci}"] = {"type": "choice", "instructions": Q_STAGE2, "criteria": crit}
    ans = jev.ask("stage2", state, spec)
    merged: Dict[str, float] = {}
    for a in ans.values():
        merged.update(a["probabilities"])
    return _ranked(merged, STAGE2_K)


def _stage3(jev: JevClient, state: Dict, finalists: List[int], inv: Inventory, node_id: str) -> NodeDecision:
    if not finalists:
        return NodeDecision(node_id, None, [], 1.0, False, "no plausible pages for this paragraph")
    spec = {}
    for pid in finalists:
        p = inv.get(pid)
        cp = {"title": p.title, "url_path": re.sub(r"^https?://[^/]+", "", p.url)}
        if p.meta:
            cp["summary"] = p.meta
        if getattr(p, "outline", ""):
            cp["outline"] = p.outline          # its headings + opening: what the page really covers
        if _kind(p):
            cp["page_type"] = _kind(p)
        spec[f"rel_{pid}"] = {"type": "noul", "instructions": {"candidate_page": cp, "question": Q_REL},
                              "criteria": {"true": REL_TRUE, "false": REL_FALSE}}
    crit = {f"p{pid}": _label(inv.get(pid), True) for pid in finalists}
    crit[NONE_KEY] = "None of these pages is a genuinely relevant link for this paragraph"
    spec["pick"] = {"type": "choice", "instructions": Q_PICK, "criteria": crit}
    ans = jev.ask("stage3", state, spec)

    rel = {pid: ans[f"rel_{pid}"]["noul"] for pid in finalists}
    pick_key, conf = ans["pick"]["choice"], ans["pick"]["confidence"]
    pick = None if pick_key == NONE_KEY else int(pick_key[1:])
    # Preliminary target; assign_targets() makes the final call across the post.
    return NodeDecision(node_id, None, [], conf, False, "", rel, pick, list(finalists))


# ==========================================================================
# Cross-node assignment + review rule
# ==========================================================================
def _candidates_for(d: NodeDecision) -> List[Tuple[float, int]]:
    """
    Pages this node may link, scored. The yes/no relevance (Noul) is the
    score; Jev's Choice pick gets a small tie-break bonus. Pages at or below
    DROP are never candidates. If Jev's Choice said "none" with high
    confidence, the node gets nothing.
    """
    if d.pick is None and d.confidence >= NONE_OVERRIDE:
        return []
    out = []
    for pid, r in d.relevance.items():
        if r <= DROP:
            continue
        if d.pick is None and r < KEEP:
            continue  # Choice leaned none: only clear "keep" pages may override it
        out.append((r + (0.05 if pid == d.pick else 0.0), pid))
    return sorted(out, reverse=True)


def assign_targets(decisions: Dict[str, NodeDecision], inv: Inventory,
                   already_used: Optional[Dict[int, int]] = None) -> None:
    """
    Gives each page to the paragraph(s) Jev rated most relevant to it, at most
    LINKS_PER_PAGE paragraphs per page, best match first across the WHOLE
    post. A paragraph whose favourite page went elsewhere falls back to its
    next acceptable page. This replaces "every paragraph picks page X, the
    validator then rejects all but one".

    Review rule: an edit needs a human only when the chosen page's yes/no
    relevance is below KEEP (borderline), or when Jev's Choice said "none"
    and we're overriding it. The spread of the Choice probabilities is NOT
    used - picking 1 of ~10 similar pages naturally gives low confidence.
    """
    pairs = []
    for nid, d in decisions.items():
        for score, pid in _candidates_for(d):
            pairs.append((score, nid, pid))
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))

    used: Dict[int, int] = dict(already_used or {})
    chosen: Dict[str, int] = {}
    for score, nid, pid in pairs:
        if nid in chosen or used.get(pid, 0) >= LINKS_PER_PAGE:
            continue
        chosen[nid] = pid
        used[pid] = used.get(pid, 0) + 1

    for nid, d in decisions.items():
        pid = chosen.get(nid)
        if pid is None:
            had = bool(_candidates_for(d))
            d.target, d.targets, d.requires_review = None, [], False
            d.reason = ("its best pages are linked from more relevant paragraphs" if had
                        else "Jev: no page is a good link here")
            continue
        r = d.relevance[pid]
        d.target = inv.get(pid)
        if d.pick is None:
            d.requires_review, d.reason = True, f"Jev leaned none; relevance {r:.2f} says keep"
        elif r < KEEP:
            d.requires_review, d.reason = True, f"borderline relevance ({r:.2f})"
        else:
            d.requires_review = False
            d.reason = ("Jev pick" if pid == d.pick else "next-best page (pick used elsewhere)") \
                + f", relevance {r:.2f}"

    # Extra options for MiniMax: other clear "keep" pages nobody was assigned,
    # each handed to one paragraph only, so they can't collide either.
    for nid, d in decisions.items():
        if d.target is None:
            continue
        extras = []
        for score, pid in _candidates_for(d):
            if len(extras) >= MAX_TARGETS - 1:
                break
            if pid != d.target.id and d.relevance[pid] >= KEEP and used.get(pid, 0) < LINKS_PER_PAGE:
                extras.append(pid)
                used[pid] = used.get(pid, 0) + 1
        d.targets = [d.target] + [inv.get(pid) for pid in extras]


# ==========================================================================
# Entry point
# ==========================================================================
def review_editor_links(jev, parsed, inv: Inventory, index, st, post_id: int, post_title: str,
                        blocked: Set[int], in_post: Dict[int, int], by_url: Dict[str, int], base: str,
                        sections, sec_of, stats, say=print) -> List[Dict]:
    """
    Every link the editor placed to a page of the site: is there now a clearly better page for
    those exact words? Candidates: pages whose title / terms match the anchor (term index) and the
    pages of the post's own subtopic (published since, maybe). Jev answers the same questions as
    for any phrase link (term_linker.judge_paragraph: a Choice + one yes/no fit per page).
    The link moves only when the best other page fits >= EDITOR_SWAP_MIN, beats the editor's page
    by EDITOR_SWAP_MARGIN, and Jev's Choice picked it too. Otherwise it stays as published.
    Returns [{"node_id", "anchor", "href", "old", "new", "old_fit", "new_fit"}].
    """
    from urllib.parse import urljoin as _urljoin
    from topic_engine import norm_url as _norm
    cluster: List[int] = []
    if st is not None:
        for sub_i in st.subs_of.get(post_id, []):
            cluster += [p for p in st.pages_in.get(sub_i, []) if p not in cluster]
    jobs = []
    for n in parsed.nodes:
        if not is_linkable(n, LINK_HEADINGS):
            continue
        for l in getattr(n, "existing_links", []) or []:
            old = by_url.get(_norm(_urljoin(base, (l.href or "").strip())))
            text = n.text or ""
            start = text.find(l.anchor_text or "\x00")
            if old is None or old in blocked or start < 0 or not (l.anchor_text or "").strip():
                continue
            key = term_linker.norm_tokens(term_linker.WORD_RE.findall(l.anchor_text))
            alts: List[int] = []
            for k in [key, term_linker.bag_key(key)] + [tuple(g) for g in term_linker._ngrams(list(key))]:
                for pid in index.terms.get(k, []) + index.bags.get(k, []):
                    if pid not in alts:
                        alts.append(pid)
            alts += [p for p in cluster if p not in alts]
            alts = [p for p in alts if p != old and p not in blocked and not in_post.get(p)]
            alts = alts[:term_linker.MAX_CANDIDATES - 1]
            if alts:
                jobs.append((n, l, start, old, alts, key))
    if not jobs:
        return []

    def judge(job):
        n, l, start, old, alts, key = job
        sp = term_linker.Span(n.node_id, start, start + len(l.anchor_text), l.anchor_text, key, [old] + alts)
        state = {"article_title": post_title, "paragraph": n.text,
                 "surrounding_text": _context(n, sections[sec_of[n.node_id]]["nodes"])}
        trace: List[Dict] = []
        term_linker.judge_paragraph(jev, state, [sp], inv, trace)
        return job, (trace[0] if trace else {})

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        judged = list(pool.map(judge, jobs))
    swaps, taken = [], set()
    for (n, l, start, old, alts, key), tr in judged:
        fit = tr.get("fit") or {}
        old_fit = fit.get(old, 0.0)
        best = max((p for p in alts if p not in taken), key=lambda p: fit.get(p, 0.0), default=None)
        if best is None:
            continue
        new_fit = fit.get(best, 0.0)
        if new_fit >= EDITOR_SWAP_MIN and new_fit - old_fit >= EDITOR_SWAP_MARGIN and tr.get("choice") == f"p{best}":
            taken.add(best)
            swaps.append({"node_id": n.node_id, "anchor": l.anchor_text, "href": l.href, "old": old, "new": best,
                          "old_fit": round(old_fit, 3), "new_fit": round(new_fit, 3)})
    stats.editor_links = (len(jobs), len(swaps))
    say(f"editor links: Jev reviewed {len(jobs)}, repointed {len(swaps)} to a clearly better page")
    return swaps


def link_spans(node) -> List[Tuple[int, int]]:
    """Where the paragraph's existing links sit."""
    out, text = [], node.text or ""
    for l in getattr(node, "existing_links", []) or []:
        i = text.find(l.anchor_text or "\x00")
        if i >= 0 and l.anchor_text:
            out.append((i, i + len(l.anchor_text)))
    return out


def refine_spans(jev, decisions: Dict[str, "NodeDecision"], nodes, stats, say=print) -> None:
    """Jev picks how many words each phrase link covers (term_linker.refine_anchors). An exact page
    title is the anchor as written; everything else may grow or shrink by a few words."""
    by_id = {n.node_id: n for n in nodes}
    links = [t for d in decisions.values() for t in d.term_links if t.kind != "title"]
    if not links or not term_linker.ANCHOR_CHECK:
        return
    items = []
    for t in links:
        n = by_id[t.node_id]
        others = [(o.start, o.start + len(o.anchor)) for o in decisions[t.node_id].term_links if o is not t]
        items.append({"text": n.text, "start": t.start, "anchor": t.anchor, "page": t.page,
                      "blocked": link_spans(n) + others})
    try:
        picks = term_linker.refine_anchors(jev, items)
    except Exception as exc:                 # no answer: the anchors stay as matched
        say(f"anchor spans: Jev check failed ({type(exc).__name__}) - anchors kept as matched")
        return
    changed = 0
    for t, (start, anchor) in zip(links, picks):
        if anchor == t.anchor:
            continue
        end = start + len(anchor)
        clash = any(o is not t and start < o.start + len(o.anchor) and o.start < end
                    for o in decisions[t.node_id].term_links)
        if not clash:                        # two links in one paragraph never grow into each other
            t.start, t.anchor = start, anchor
            changed += 1
    stats.anchor_spans = (len(links), changed)
    say(f"anchor spans: Jev checked {len(links)} anchors, widened / narrowed {changed}")


def select_targets(parsed, post_id: int, inv: Inventory, site_key: str,
                   force_node_ids: Iterable[str] = (), jev: Optional[JevClient] = None,
                   site_anchors: Optional[Dict] = None, settings=None,
                   ) -> Tuple[Dict[str, NodeDecision], JevStats]:
    """
    Returns {node_id: NodeDecision} and the run's Jev usage.

      1. Term-first (term_linker): verbatim terms in each paragraph, Jev
         judges term -> page, best links across the post within a budget.
         These become deterministic INJECTION edits.
      2. Fallback (Stages 1-3): paragraphs no term link covered, only kept
         when Jev is very sure (FALLBACK_MIN), up to the anti-spam ceiling
         - these go to MiniMax for an anchor. Paragraphs with a
         dead link (force_node_ids) always go through it, for a repair page.

    Raises if Jev itself fails - pipeline.py then changes nothing.
    """
    t0 = time.perf_counter()
    jev = jev or JevClient()
    stats = jev.stats
    force = set(force_node_ids)
    self_page = inv.get(post_id)
    post_title = self_page.title if self_page else ""

    # pages that may never be targets: the post itself (any URL of it), and
    # page types / URLs the client switched off (site_settings.py)
    import site_settings as _ss
    settings = settings or _ss.SiteSettings()
    blocked = self_ids(inv, post_id) | {pid for pid, p in inv.pages.items() if not settings.allowed(p)}
    # pages sharing a title are one page under several URLs (an old slug that
    # redirects): keep one - the most recently modified, else the shortest URL
    blocked |= duplicate_ids(inv, exclude=blocked, site_anchors=site_anchors)
    # a post only links into its own language version of the site ("/de/", "/pt-br/" ...)
    if self_page is not None:
        lang = page_types.locale(self_page.url)
        blocked |= {pid for pid, p in inv.pages.items() if page_types.locale(p.url) != lang}
    com_max = settings.commercial_max
    # pages the post already links (the editor's links stay): never linked a second time
    from urllib.parse import urljoin as _urljoin
    from topic_engine import norm_url as _norm
    _by_url = {_norm(p.url): pid for pid, p in inv.pages.items()}
    _base = self_page.url if self_page is not None else ""
    in_post: Dict[int, int] = {}
    for n in parsed.nodes:
        for l in getattr(n, "existing_links", []) or []:
            pid = _by_url.get(_norm(_urljoin(_base, (l.href or "").strip())))
            if pid is not None:
                in_post[pid] = in_post.get(pid, 0) + 1

    sections = build_sections(parsed.nodes)
    sec_of = {n.node_id: si for si, sec in enumerate(sections) for n in sec["nodes"]}
    order = {n.node_id: i for i, n in enumerate(parsed.nodes)}
    linkable = [n for n in parsed.nodes if is_linkable(n, LINK_HEADINGS)]
    budget = term_linker.link_budget([n for n in parsed.nodes if n.tag_name not in HEADING_TAGS])
    stats.link_budget = budget
    plock = threading.Lock()
    done = {"n": 0}

    def say(msg: str) -> None:
        if not QUIET:
            with plock:
                print(f"  [jev] {msg}", flush=True)

    cache = _load_json(STAGE1_CACHE_PATH, {})
    decisions: Dict[str, NodeDecision] = {}
    try:
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            # ---------------- 1. term-first
            index = term_linker.TermIndex(inv, exclude_ids=sorted(blocked), site_anchors=site_anchors)
            say(f"term index: {len(index.terms):,} terms from {len(inv.pages):,} pages; "
                f"{len(linkable)} paragraphs, ceiling {budget} links, {CONCURRENCY} calls at a time")

            def do_terms(n):
                spans = index.find_spans(n)
                state = {"article_title": post_title, "paragraph": n.text,
                         "surrounding_text": _context(n, sections[sec_of[n.node_id]]["nodes"])}
                trace: List[Dict] = []
                found = term_linker.judge_paragraph(jev, state, spans, inv, trace) if spans else []
                with plock:
                    if trace:
                        stats.term_trace[n.node_id] = trace
                    done["n"] += 1
                    k = done["n"]
                    stats.terms_judged += len(spans)
                if not QUIET and (k % 20 == 0 or k == len(linkable)):
                    say(f"terms  {k}/{len(linkable)} paragraphs")
                return found

            found = [t for ts in pool.map(do_terms, linkable) for t in ts]
            # a page's title quoted word for word: the strongest phrase match there is (no model needed)
            titled = term_linker.title_matches(linkable, inv, exclude_ids=blocked)
            found += titled
            stats.title_links_found = len(titled)
            # an anchor with punctuation inside (, ; : ? brackets): Jev decides if the whole phrase is one name there
            commas = [t for t in found if t.kind != "title" and term_linker.needs_punct_check(t.anchor)
                      and not term_linker.unbalanced(t.anchor)]
            if commas:
                text_of_node = {n.node_id: n.text for n in parsed.nodes}
                scores = term_linker.judge_punctuation(jev, [(text_of_node[t.node_id], t.anchor, t.page)
                                                             for t in commas])
                for t, sc in zip(commas, scores):
                    t.punct_ok = sc >= term_linker.PUNCT_KEEP
                stats.comma_anchors = (len(commas), sum(t.punct_ok for t in commas))
            # TOPIC_PIPELINE: the site's topic map (built once per site)
            st = None
            if topic_engine.ON and self_page is not None:
                try:
                    st = topic_engine.load(inv, self_page.url, jev, say=say)
                except Exception as exc:              # no map: the old pipeline, with a note
                    say(f"topic map unavailable ({type(exc).__name__}: {exc}) - using section shortlists")
                if st is not None:
                    stats.topic_moved = topic_engine.topic_order(found, st, order, inv)
                    n_intro = sum(1 for r in st.role.values() if r == "intro")
                    stats.topic_note = (f"map {st.map['host']} ({len(st.broad)} broad topics, {len(st.topics)} subtopics, "
                                        f"{n_intro} introduction pages)")
            # the editor's links: kept, unless Jev finds a clearly better page for the same words
            swaps = []
            if EDITOR_REVIEW:
                try:
                    swaps = review_editor_links(jev, parsed, inv, index, st, post_id, post_title, blocked, in_post,
                                                _by_url, _base, sections, sec_of, stats, say)
                except Exception as exc:              # no answer: every editor link stays as published
                    say(f"editor links: review skipped ({type(exc).__name__}: {str(exc)[:120]})")
            stats.editor_swaps = swaps
            for sw in swaps:
                in_post[sw["old"]] = in_post.get(sw["old"], 1) - 1
                if in_post[sw["old"]] <= 0:
                    in_post.pop(sw["old"])
                in_post[sw["new"]] = in_post.get(sw["new"], 0) + 1
            crowd = term_linker.Crowding(parsed.nodes)
            opening, intro = term_linker.post_layout([n for n in parsed.nodes if is_linkable(n, LINK_HEADINGS)
                                                      or n.tag_name in HEADING_TAGS])
            chosen = term_linker.select_links(found, order, budget, used_pages=in_post, links_per_page=LINKS_PER_PAGE,
                                              crowd=crowd, commercial_max=com_max, opening=opening, intro=intro,
                                              layout=term_linker.block_layout(parsed.nodes))
            placed = {t.page.id for t in chosen}
            bumped = {pid for _, pid in crowd.skipped}
            stats.crowd_moved = len(bumped & placed)
            stats.crowd_dropped = len(bumped - placed)
            # editor-style anchors: "RPA" -> "RPA tools" when the next word is the head noun
            text_of = {n.node_id: n.text for n in parsed.nodes}
            for t in chosen:
                if t.kind == "title":
                    continue                      # the title as written is the anchor
                longer = term_linker.extend_to_head_noun(text_of[t.node_id], t.start, t.anchor)
                end = t.start + len(longer)
                clash = any(o is not t and o.node_id == t.node_id and o.start < end and o.start >= t.start
                            for o in chosen)
                if longer != t.anchor and not clash:
                    t.anchor = longer
            used: Dict[int, int] = dict(in_post)
            for t in chosen:
                used[t.page.id] = used.get(t.page.id, 0) + 1
                d = decisions.get(t.node_id)
                if d is None:
                    d = decisions[t.node_id] = NodeDecision(
                        t.node_id, t.page, [t.page], t.choice_prob, False,
                        f'term "{t.anchor}" -> {t.page.title} (fit {t.score:.2f})',
                        {t.page.id: t.score}, t.page.id, [t.page.id], sec_of[t.node_id], "term")
                d.term_links.append(t)
            stats.term_links = len(chosen)
            say(f"terms  -> {len(chosen)} links chosen from {len(found)} good term matches")

            # ---------------- 1b. the post's topic cluster (hub and spokes), cluster_linker.py
            plan = None
            if st is not None and cluster_linker.ON:
                try:
                    plan = cluster_linker.plan_cluster(
                        jev, st, inv, post_id, post_title, parsed.nodes, linkable, chosen, stats.term_trace,
                        order, crowd, blocked, busy_nodes=set(decisions), opening=opening,
                        swapped={sw["old"]: sw["new"] for sw in swaps})
                except Exception as exc:          # the rest of the refresh still runs
                    stats.cluster_note = f"cluster step failed ({type(exc).__name__}: {str(exc)[:120]})"
                    say(stats.cluster_note)
            if plan is not None:
                for t in plan.term_links:
                    used[t.page.id] = used.get(t.page.id, 0) + 1
                    d = decisions.get(t.node_id)
                    if d is None:
                        d = decisions[t.node_id] = NodeDecision(
                            t.node_id, t.page, [t.page], 1.0, False,
                            f'cluster: "{t.anchor}" -> {t.page.title} (fit {t.score:.2f})',
                            {t.page.id: t.score}, t.page.id, [t.page.id], sec_of[t.node_id], "term")
                    d.term_links.append(t)
                for nid, page, fit in plan.minimax:
                    used[page.id] = used.get(page.id, 0) + 1
                    d = decisions.get(nid)
                    if d is None:
                        d = decisions[nid] = NodeDecision(
                            nid, page, [page], fit, False, f"cluster: {page.title} (fit {fit:.2f}) - MiniMax writes the anchor",
                            {page.id: fit}, page.id, [page.id], sec_of[nid], "cluster")
                    d.cluster_pages.append(page)
                    d.cluster_fit[page.id] = fit
                    if (nid, page.id) in plan.phrases:
                        d.cluster_phrases[page.id] = plan.phrases[(nid, page.id)]
                stats.cluster_backups = dict(plan.backups)
                stats.cluster_links = len(plan.term_links) + len(plan.minimax)
                stats.cluster_note = plan.note
                stats.cluster_targets = [{"url": t.page.url, "title": t.page.title, "kind": t.kind,
                                          "fit": round(t.fit, 3), "status": t.status, "node": t.node_id}
                                         for t in plan.targets]
                stats.cluster_rated = [{"url": r["page"].url, "title": r["page"].title, "kind": r["kind"],
                                        "fit": round(r["fit"], 3), "why": r["why"]} for r in plan.rated]
                stats.cluster_subtopics = list(st.subs_of.get(post_id, []))
                stats.cluster_role = "hub" if st.role.get(post_id) == "intro" else "spoke"
                say(f"cluster: {plan.note}")

            # ---------------- 1c. how many words each phrase link covers: Jev picks the span
            refine_spans(jev, decisions, parsed.nodes, stats, say)

            # ---------------- 2. fallback (Stages 1-3)
            room = budget - len(chosen)          # cluster links don't count toward the ceiling
            meaning = st is not None and topic_engine.MEANING
            fb_share, fb_min = (topic_engine.MEANING_SHARE, topic_engine.MEANING_MIN) if meaning \
                else (FALLBACK_SHARE, FALLBACK_MIN)
            fb_nodes = [n for n in parsed.nodes if n.node_id in force]
            if FALLBACK and room > 0:
                fb_nodes += [n for n in linkable if n.node_id not in decisions and n.node_id not in force]
            fb: Dict[str, NodeDecision] = {}
            if fb_nodes and meaning:
                # by meaning: candidates from the topics each paragraph discusses, inside the
                # post's broad cluster - instead of section shortlists over the whole site
                say(f"meaning: rating {len(st.topics) + len(st.broad)} topics against the post, "
                    f"{len(sections)} sections and {len(fb_nodes)} paragraphs")
                prof = topic_engine.profile(jev, st, post_title, parsed.nodes, sections, [n.node_id for n in fb_nodes])
                cluster = topic_engine.post_cluster(st, prof)
                cands = {n.node_id: topic_engine.meaning_candidates(st, prof, n.node_id, sec_of[n.node_id], cluster,
                                                                    blocked) for n in fb_nodes}
                stats.shortlists = {nid: c for nid, c in cands.items()}
                stats.topic_note = (f"map {st.map['host']} ({len(st.broad)} broad topics, {len(st.topics)} subtopics, "
                                    f"{st.coverage:.0%} of pages placed); post cluster: "
                                    + (", ".join(st.broad[b] for b in sorted(cluster)) or "none")
                                    + f"; {sum(1 for c in cands.values() if c)} of {len(cands)} paragraphs have meaning candidates")
                say(stats.topic_note)

                def do_node(n):
                    sec = sections[sec_of[n.node_id]]
                    state = {"article_title": post_title, "paragraph": n.text,
                             "surrounding_text": _context(n, sec["nodes"])}
                    d = _stage3(jev, state, cands[n.node_id], inv, n.node_id)
                    d.section = sec_of[n.node_id]
                    return n.node_id, d
            elif fb_nodes:
                need = sorted({sec_of[n.node_id] for n in fb_nodes})
                say(f"fallback: {len(fb_nodes)} paragraphs, {len(need)} sections")

                def do_section(si):
                    sl, how = section_shortlist(jev, inv, site_key, post_id, post_title, sections[si], cache,
                                                blocked=blocked)
                    say(f"stage 1  {sections[si]['heading'][:45]!r} -> {len(sl)} pages ({how})")
                    return si, sl

                shortlists = dict(pool.map(do_section, need))
                stats.shortlists = shortlists

                def do_node(n):
                    sec = sections[sec_of[n.node_id]]
                    state = {"article_title": post_title, "paragraph": n.text,
                             "surrounding_text": _context(n, sec["nodes"])}
                    sl = shortlists[sec_of[n.node_id]]
                    # a short shortlist goes straight to Stage 3 - one Jev request per
                    # paragraph instead of two (every request carries a fixed overhead)
                    finalists = sl if len(sl) <= STAGE3_DIRECT else _stage2(jev, state, sl, inv)
                    d = _stage3(jev, state, finalists, inv, n.node_id)
                    d.section = sec_of[n.node_id]
                    return n.node_id, d
            if fb_nodes:

                fb = dict(pool.map(do_node, fb_nodes))
                assign_targets(fb, inv, already_used=used)

                # keep: every dead-link paragraph's answer; other paragraphs only
                # when Jev is very sure, best first, within the fallback cap
                keep_ids = [nid for nid in fb if nid in force]
                # a paragraph that points the reader somewhere ("check out our guide on X") but got
                # no phrase link there: a lower bar, first in line, and MiniMax must link it
                text_of_fb = {n.node_id: n.text for n in fb_nodes}
                cue_ids = {nid for nid in fb if term_linker.cue_regions(text_of_fb.get(nid, ""))}
                strong = sorted((d for nid, d in fb.items() if nid not in force and d.target is not None
                                 and (not d.requires_review or nid in cue_ids)
                                 and d.relevance.get(d.target.id, 0) >= fb_min - (CUE_FALLBACK_DROP if nid in cue_ids else 0)),
                                key=lambda d: (d.node_id not in cue_ids, -d.relevance[d.target.id]))
                # every paragraph Jev is very sure about is linked (up to the anti-spam ceiling);
                # a crowded paragraph still gets its link - there is no other place for it
                take = max(0, room)
                n_com = sum(1 for t in chosen if t.page.page_type in page_types.COMMERCIAL)
                for d in strong:
                    if take <= 0:
                        break
                    if not crowd.fits(d.node_id):
                        stats.crowd_stacked = getattr(stats, "crowd_stacked", 0) + 1
                    if com_max is not None:            # only when a client set a cap (none by default)
                        if d.target.page_type in page_types.COMMERCIAL:
                            if n_com >= com_max:
                                continue
                            n_com += 1
                        d.targets = [d.target] + [p for p in d.targets[1:]
                                                  if p.page_type not in page_types.COMMERCIAL or n_com < com_max]
                    crowd.add(d.node_id)
                    if d.node_id in cue_ids:
                        d.cue = True
                        stats.cue_fallback += 1
                    keep_ids.append(d.node_id)
                    take -= 1
                for nid in keep_ids:
                    d = fb[nid]
                    if nid in decisions:          # dead-link paragraph that also got term links
                        d.term_links = decisions[nid].term_links
                    decisions[nid] = d
                stats.fallback_links = sum(1 for nid in keep_ids if nid not in force and fb[nid].target)
                say(f"fallback -> {stats.fallback_links} extra picks for MiniMax")

        for d in decisions.values():
            stats.nodes_considered += 1
            if d.target is None and not d.term_links:
                stats.nodes_none += 1
            else:
                stats.nodes_linked += 1
                stats.nodes_review += int(d.requires_review)
        stats.nodes_none += sum(1 for n in linkable if n.node_id not in decisions)
        stats.nodes_considered = len(linkable) + len([n for n in force if n not in {x.node_id for x in linkable}])
    finally:
        _save_json(STAGE1_CACHE_PATH, cache, merge=True)   # keep what another run saved meanwhile
        jev.flush()
        stats.seconds = time.perf_counter() - t0
    return decisions, stats
