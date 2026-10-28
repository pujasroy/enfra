"""
pipeline.py - the whole engine for ONE post: refresh_internal_links(post_id, wp).
==================================================================================

WHERE IT SITS
  This is the entry point. Everything else is a step it calls. run_case.py (tests)
  and server.py (the web app) both end up here.

THE STEPS, IN ORDER
  1  parser.parse_post            HTML -> a tree + a list of "nodes" (paragraphs, list items, ...)
  2  inventory.sync_from_wp       the site's pages as title + meta description (delta-synced)
  3  link_health.find_broken_links  existing internal links that now point at a dead page
  4  jev_linker.select_targets    Jev decides, per node, which page (if any) to link:
                                    a) term links: a phrase in the text -> the page that explains it
                                    b) fallback: no phrase matched, but Jev is very sure of a page
                                  c) cluster links (TOPIC_PIPELINE=1): every page of the post's
                                     subtopic + closely related pages of its broad topic (cluster_linker.py)
  5  link proposals                term links become INJECTION edits directly (anchor = the phrase);
                                  dead links become URL_REPLACE / REMOVE_LINK (no LLM);
                                  fallback nodes go to MiniMax, which writes the anchor
                                  (llm_proposer_minimax), then short-anchor rules filter them;
                                  cluster pages no phrase names go to MiniMax as MUST LINK
                                  (it may reword up to 6 words - always reviewed)
  6  validator.validate_all       deterministic accept / reject; real URLs come from WordPress
  7  patcher.apply_all            edits only the tags that changed; the rest stays byte-identical
  8  _run_safety_checks           same images, no lost links, external links untouched
  9  wp.push_post_html            only if not a dry run, nothing needs review and checks passed

EXTERNAL LINKS ARE NEVER MODIFIED
  Links to other sites, "#section" anchors, mailto: and tel: are left exactly as they are.
  Enforced three times: link_health only repairs internal links; _touches_protected_link
  rejects any proposal that would edit one; the safety check aborts if one changed.

MAIN NAMES
  refresh_internal_links(post_id, wp, dry_run=False, inventory=None) -> RefreshResult
  RefreshResult      original + new HTML, accepted and rejected edits, Jev stats, notes

READS / WRITES
  Reads the post through wp (real WordPress, or an in-memory fake in tests). Writes back
  only through wp.push_post_html, which keeps a WordPress revision for rollback.
"""

from __future__ import annotations
import _paths  # noqa: F401  (finds the shared core/ folder)
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set
from urllib.parse import urlparse

from parser import parse_post
import llm_proposer_minimax as mm_proposer
from llm_proposer_minimax import propose_edits_for_nodes_batch
from link_health import find_broken_links, build_fix_for_broken_link
from inventory import Inventory, Page
from jev_linker import select_targets, JevStats, NodeDecision
import term_linker
import site_settings
import site_anchors

# MiniMax anchors longer than this are rejected before validation - real
# editors link short terms (Zapier's average is ~3 words).
MAX_ANCHOR_WORDS = int(os.environ.get("MAX_ANCHOR_WORDS", "5"))
# A reworded link (GENERATED_INJECTION) may replace at most this many words of
# the editor's text ("pages losing traction" -> "decaying content pages").
MAX_REWORD_WORDS = int(os.environ.get("MAX_REWORD_WORDS", "6"))
from validator import validate_all
from patcher import apply_all, apply_edit, insert_related_line
from models import ValidatedEdit, LinkProposal, Operation, Candidate
from wp_client import WordPressClient


@dataclass
class RefreshResult:
    post_id: int
    original_html: str
    new_html: str
    applied_edits: List[ValidatedEdit] = field(default_factory=list)
    rejected: List[Tuple[LinkProposal, str]] = field(default_factory=list)
    written_to_wp: bool = False
    safety_check_passed: bool = True
    safety_check_notes: List[str] = field(default_factory=list)
    # True if this result stopped short of writing ONLY because it contains
    # at least one GENERATED_REPLACE/GENERATED_INJECTION edit (validator.py
    # sets ValidatedEdit.requires_review for those) - distinct from dry_run,
    # which the caller asked for on purpose. Lets a review UI tell "you
    # asked to preview this" apart from "this needed a human regardless of
    # what you asked for".
    requires_review: bool = False
    # Jev usage for this refresh (tokens + $ per stage) and its per-node
    # decisions, for the review UI / reports / cost tracking.
    jev_stats: Optional[JevStats] = None
    jev_decisions: Dict[str, NodeDecision] = field(default_factory=dict)
    inventory_delta: str = ""
    notes: List[str] = field(default_factory=list)
    inventory: Optional[Inventory] = None

    def to_json(self) -> Dict:
        """Everything needed to score / debug a run later (score_against_gold.py)."""
        inv = self.inventory

        def url(pid):
            p = inv.get(pid) if inv else None
            return p.url if p else None

        return {
            "post_id": self.post_id,
            "original_html": self.original_html,
            "new_html": self.new_html,
            "requires_review": self.requires_review,
            "inventory_delta": self.inventory_delta,
            "notes": self.notes,
            "edits": [{"node_id": e.node_id, "operation": e.operation.value,
                       "anchor": e.new_anchor_text, "href": e.new_href,
                       "was_anchor": e.match_anchor_text, "was_href": e.match_href,
                       "requires_review": e.requires_review, "reason": e.reason}
                      for e in self.applied_edits],
            "rejected": [{"node_id": p.node_id, "operation": p.operation.value,
                          "anchor": p.new_anchor_text, "target_url": url(p.target_post_id),
                          "reason": r} for p, r in self.rejected],
            "jev": {nid: {"target_url": d.target.url if d.target else None,
                          "offered_urls": [p.url for p in d.targets],
                          "finalist_urls": [url(x) for x in d.finalists],
                          "relevance_by_url": {url(k): v for k, v in d.relevance.items()},
                          "pick_url": url(d.pick) if d.pick is not None else None,
                          "confidence": d.confidence, "requires_review": d.requires_review,
                          "reason": d.reason, "section": d.section, "source": d.source,
                          "term_links": [{"anchor": t.anchor, "url": t.page.url, "score": t.score}
                                         for t in d.term_links]}
                    for nid, d in self.jev_decisions.items()},
            "shortlists": ({str(k): [url(x) for x in v] for k, v in self.jev_stats.shortlists.items()}
                           if self.jev_stats else {}),
            "term_trace": ({nid: [{**t, "candidates": [url(x) for x in t["candidates"]],
                                   "fit": {url(k): v for k, v in t["fit"].items()},
                                   "best": url(t["best"]) if t["best"] is not None else None}
                                  for t in ts]
                            for nid, ts in self.jev_stats.term_trace.items()} if self.jev_stats else {}),
            "linked_term_urls": sorted({t.page.url for d in self.jev_decisions.values() for t in d.term_links}),
            "jev_stats": self.jev_stats.lines() if self.jev_stats else [],
            "cluster": ({"note": self.jev_stats.cluster_note, "targets": self.jev_stats.cluster_targets}
                        if self.jev_stats else {}),
        }


def _to_candidate(page: Page) -> Candidate:
    return Candidate(target_post_id=page.id, title=page.title, url=page.url, excerpt=page.meta)


def _is_protected_href(href: str, site_domain: str) -> bool:
    """True for links this tool must never touch: other websites, #anchors, mailto:, tel:..."""
    from urllib.parse import urljoin
    href = (href or "").strip()
    if not href or href.startswith("#") or href.lower().startswith(("mailto:", "tel:", "javascript:", "sms:")):
        return True
    url = urljoin(site_domain, href)
    host = urlparse(url).netloc.lower()
    return not host or host != urlparse(site_domain).netloc.lower()


def _protected_links(html: str, site_domain: str):
    """Multiset of (href, visible text) for every protected link in the html."""
    from bs4 import BeautifulSoup
    out = Counter()
    for a in BeautifulSoup(html, "html.parser").find_all("a"):
        href = a.get("href", "")
        if _is_protected_href(href, site_domain):
            out[(href.strip(), " ".join(a.get_text(" ", strip=True).split()))] += 1
    return out


# operations that add a brand-new <a> (as opposed to editing an existing one)
_ADDS_A_LINK = {Operation.INJECTION, Operation.GENERATED_INJECTION}
# cluster pages a MiniMax round didn't link get up to two quick retry rounds (feedback, then the
# runner-up paragraph); CLUSTER_RETRY=0 turns them off
CLUSTER_RETRY = __import__("os").environ.get("CLUSTER_RETRY", "1") == "1"
# the safety net: a cluster page Jev rates at least this related to the post, that still has no
# link after every round, gets a "Related: <link>" line after its paragraph (always reviewed).
# One page per "Related:" line (the best Jev fit for that paragraph), at most RELATED_MAX lines per post;
# CLUSTER_RELATED_LINE=0 turns it off.
RELATED_LINE = __import__("os").environ.get("CLUSTER_RELATED_LINE", "1") == "1"
RELATED_MIN = float(__import__("os").environ.get("CLUSTER_RELATED_MIN", "0.80"))
RELATED_MAX = int(__import__("os").environ.get("CLUSTER_RELATED_MAX", "3"))
# operations that change a link already in the post (never allowed when the editor's links are kept)
_EDITS_EXISTING = {Operation.URL_REPLACE, Operation.STRING_REPLACE, Operation.URL_STRING_REPLACE,
                   Operation.GENERATED_REPLACE, Operation.REMOVE_LINK}


def _touches_protected_link(p: LinkProposal, site_domain: str) -> bool:
    return bool(p.existing_href) and _is_protected_href(p.existing_href, site_domain)


def _run_safety_checks(
    original_html: str,
    new_html: str,
    expected_removals: int = 0,
    site_domain: Optional[str] = None,
    added_links=None,
    keep_all_links: bool = False,
    repointed=None,
) -> Tuple[bool, List[str]]:
    """
    Point 6: pre-write safety net. Cheap structural assertions that catch
    anything the validator missed, before it ever reaches WordPress.

    expected_removals: how many REMOVE_LINK edits were deliberately
    applied (the edge-case fix for dead links). The link count is allowed
    to drop by exactly that many, and no more - so an UNEXPECTED drop
    (something else going wrong) still gets caught, while the intentional
    dead-link removals don't trip a false alarm.
    """
    from bs4 import BeautifulSoup

    notes = []
    ok = True

    orig_soup = BeautifulSoup(original_html, "html.parser")
    new_soup = BeautifulSoup(new_html, "html.parser")

    orig_imgs = len(orig_soup.find_all("img"))
    new_imgs = len(new_soup.find_all("img"))
    if orig_imgs != new_imgs:
        ok = False
        notes.append(f"IMAGE COUNT MISMATCH: had {orig_imgs}, now {new_imgs}. Aborting write.")

    # Anchor count should only ever grow, stay the same, or shrink by
    # exactly the number of deliberate REMOVE_LINK edits we applied - any
    # OTHER drop signals something went wrong.
    orig_links = len(orig_soup.find_all("a"))
    new_links = len(new_soup.find_all("a"))
    min_allowed = orig_links - expected_removals
    if new_links < min_allowed:
        ok = False
        notes.append(
            f"LINK COUNT DROPPED MORE THAN EXPECTED: had {orig_links}, now {new_links}, "
            f"only {expected_removals} REMOVE_LINK edits were applied. Aborting write."
        )

    # External links / #anchors / mailto: must come through byte-for-byte:
    # same href, same visible text, same count.
    if site_domain:
        before = _protected_links(original_html, site_domain)
        after = _protected_links(new_html, site_domain)
        # Links WE added to the client's own pages on another host (blog.x.com
        # -> www.x.com/products/) look "external" by host; they are expected.
        # Every link that was already there must still come through untouched.
        if added_links:
            after = after - added_links
        if before != after:
            ok = False
            lost = list((before - after).elements())[:3]
            added = list((after - before).elements())[:3]
            notes.append(
                f"EXTERNAL/NON-INTERNAL LINKS CHANGED: missing {lost or 'none'}, unexpected {added or 'none'}. "
                "This tool never edits external links. Aborting write."
            )

    # keep_all_links (the web app): every link already in the post - the editor's - must come
    # through with the same href and the same text, as many times as before
    if keep_all_links:
        def every(soup):
            return Counter((a.get("href", "").strip(), " ".join(a.get_text(" ", strip=True).split()))
                           for a in soup.find_all("a"))
        lost = every(orig_soup) - every(new_soup) - Counter(repointed or {})   # Jev's deliberate repoints
        if lost:
            ok = False
            notes.append(f"EDITOR LINKS CHANGED: {list(lost.elements())[:3]} missing or altered - the editor's "
                         "links are kept exactly as published. Aborting.")

    if not notes:
        notes.append(
            "Safety checks passed: image count unchanged, link count did not drop "
            "beyond the deliberate REMOVE_LINK edits, every external link unchanged."
        )

    return ok, notes


def _trim_rewrite(p, text: str):
    """MiniMax sometimes sends the WHOLE rewritten sentence (or paragraph) as rewritten_text instead of
    just the replacement for existing_plain_text. Cut it down to the part that actually changed:
    compare it with the paragraph, drop the words both share at the start and the end, and keep the
    anchor inside. Returns the fixed proposal, or the same one when there's nothing to fix."""
    rw = (getattr(p, "rewritten_text", None) or "").strip()
    old = p.existing_plain_text or ""
    if not rw or not old or not p.generated_text or p.generated_text not in rw:
        return p
    if len(rw.split()) <= len(old.split()) + 5:
        return p
    toks = lambda s: re.findall(r"\S+", s)
    P, R = toks(text), toks(rw)
    # where R starts in the paragraph: the longest run of R's first words found in P
    start = None
    for k in range(min(6, len(R)), 1, -1):
        head = R[:k]
        for i in range(len(P) - k + 1):
            if P[i:i + k] == head:
                start = i
                break
        if start is not None:
            break
    if start is None:
        return p
    a = 0
    while start + a < len(P) and a < len(R) and P[start + a] == R[a]:
        a += 1
    # the end: match R's tail backwards against P after the shared start
    best = None
    for end in range(len(P), start + a - 1, -1):          # P[start:end] is the original stretch
        b = 0
        while b < len(R) - a and end - 1 - b >= start + a and P[end - 1 - b] == R[len(R) - 1 - b]:
            b += 1
        if best is None or b > best[1]:
            best = (end, b)
    end, b = best
    anchor = toks(p.generated_text)
    bare = lambda ws: [w.strip(".,;:!?\"'()[]") for w in ws]
    ai = next((i for i in range(len(R) - len(anchor) + 1) if bare(R[i:i + len(anchor)]) == bare(anchor)), None)
    if ai is None:
        return p
    a = min(a, ai)                                        # the anchor always stays in the new words
    b = min(b, len(R) - (ai + len(anchor)))
    if start + a >= end - b and a > 0:                   # pure insertion: carry the word before it along
        a -= 1
    new_words, old_words = R[a:len(R) - b], P[start + a:end - b]
    if not old_words or not new_words:
        return p
    old_s, new_s = " ".join(old_words), " ".join(new_words)
    if old_s not in text:
        return p
    return p.model_copy(update={"existing_plain_text": old_s, "rewritten_text": new_s})


def _shown_rewording(p) -> str:
    """The rewording as Jev is shown it: the rewritten phrase with the link part in [brackets]."""
    rw = (getattr(p, "rewritten_text", None) or "").strip()
    if rw and p.generated_text and p.generated_text in rw and rw != p.generated_text:
        return rw.replace(p.generated_text, f"[{p.generated_text}]", 1)
    return p.generated_text or ""


def _proposal_for(e, proposals):
    """The proposal a validated edit came from (for the "why not linked" list)."""
    src = next((p for p in proposals if p.node_id == e.node_id and e.new_anchor_text in
                (p.generated_text, p.new_anchor_text)), None)
    return src or LinkProposal.model_construct(node_id=e.node_id, operation=e.operation,
                                               new_anchor_text=e.new_anchor_text, target_post_id=None,
                                               reason=e.reason)


def _resolve_overlaps(accepted, parsed, proposals):
    """New links (INJECTION / GENERATED_INJECTION) in one paragraph whose words overlap: the first
    one keeps them (word links before MiniMax rewordings, then in order); another one moves to a
    later occurrence of its words if there is one, else it's dropped with the reason.
    Returns (kept edits, [(proposal, why)])."""
    text_of = {n.node_id: n.text for n in parsed.nodes}
    adds = (Operation.INJECTION, Operation.GENERATED_INJECTION)

    def words_of(e):
        return e.match_anchor_text if e.operation == Operation.GENERATED_INJECTION else e.new_anchor_text

    order = sorted(range(len(accepted)), key=lambda i: (accepted[i].operation != Operation.INJECTION, i))
    taken: Dict[str, List[Tuple[int, int, str]]] = {}
    drop: Dict[int, str] = {}
    for i in order:
        e = accepted[i]
        w = words_of(e) or ""
        if e.operation not in adds or not w:
            continue
        text = text_of.get(e.node_id, "")
        spots = taken.setdefault(e.node_id, [])
        start, hit = text.find(w), None
        while start != -1:
            end = start + len(w)
            clash = next((t for t in spots if t[0] < end and start < t[1]), None)
            if clash is None:
                spots.append((start, end, w))
                break
            hit = clash
            start = text.find(w, start + 1)
        if start == -1 and hit is not None:
            drop[i] = (f'Its words "{w}" overlap the link on "{hit[2]}" already placed in this paragraph - '
                       "two links can't share words.")
    kept = [e for i, e in enumerate(accepted) if i not in drop]
    return kept, [(_proposal_for(accepted[i], proposals), why) for i, why in sorted(drop.items())]


def _patch_failure(parsed, e, exc) -> str:
    """Why an edit couldn't be placed in the HTML, in plain words."""
    w = (e.match_anchor_text if e.operation == Operation.GENERATED_INJECTION else e.new_anchor_text) or ""
    try:
        tag = parsed.tag_for(e.node_id)
        flat = tag.get_text()
        spans, pos = [], 0
        for a in tag.find_all("a"):
            at = a.get_text()
            k = flat.find(at, pos)
            if k != -1:
                spans.append((k, k + len(at), at))
                pos = k
        k = flat.find(w)
        if w and k != -1:
            hit = next((s for s in spans if s[0] < k + len(w) and k < s[1]), None)
            if hit:
                return f'its words "{w}" overlap the link on "{hit[2]}" in this paragraph'
            return f"its words \"{w}\" are split by formatting the patcher can't cut"
        return f"its words \"{w}\" weren't found in the paragraph as it now stands"
    except Exception:
        return str(exc)


def refresh_internal_links(
    post_id: int,
    wp: WordPressClient,
    page_titles: Optional[Dict[int, str]] = None,   # no longer needed: titles come from the inventory
    dry_run: bool = False,
    inventory: Optional[Inventory] = None,
    select=None,                                   # another target picker (inbound.one_target_selector)
) -> RefreshResult:
    # STEP 1: parse
    original_html = wp.fetch_post_html(post_id)
    parsed = parse_post(original_html)

    # Site domain, used by link_health to tell internal vs external links
    # apart. Derived from this post's own permalink rather than hardcoded.
    site_domain = wp.resolve_permalink(post_id)

    # STEP 2: inventory (titles + metas), delta-synced against WordPress.
    site_key = urlparse(wp.base_url).netloc or wp.base_url
    settings = site_settings.load(site_key)
    if settings.extra_sitemaps and hasattr(wp, "extra_sitemaps") and not wp.extra_sitemaps:
        wp.extra_sitemaps = list(settings.extra_sitemaps)    # pages outside WordPress (another CMS)
        wp._inventory_cache = None
    inv = inventory or Inventory.for_site(wp.base_url)
    delta = inv.sync_from_wp(wp)

    # STEP 1.5 (detect): dead existing links per node. Found first so those
    # nodes are always sent through Jev, even headings, for a repair target.
    broken_by_node = {}
    # repair_links=False (the web app): the editor's links are kept exactly as published
    for node in (parsed.nodes if getattr(wp, "repair_links", True) else []):
        broken = find_broken_links(node, wp, site_domain)
        if broken:
            broken_by_node[node.node_id] = broken

    # STEP 2.5: Jev picks per node. If Jev is unreachable we change NOTHING
    # (not even dead-link removals) rather than guess.
    try:
        decisions, jev_stats = (select or select_targets)(
            parsed, post_id, inv, site_key, force_node_ids=broken_by_node.keys(),
            site_anchors=site_anchors.load(site_key, exclude_source=post_id), settings=settings,
        )
    except Exception as exc:
        return RefreshResult(
            post_id=post_id, original_html=original_html, new_html=original_html,
            safety_check_notes=["No edits: Jev candidate selection failed."],
            inventory_delta=delta.summary(),
            notes=[f"Jev unavailable ({type(exc).__name__}: {exc}). Nothing was changed."],
        )

    proposals: List[LinkProposal] = []
    pre_rejected: List[Tuple[LinkProposal, str]] = []
    nodes_needing_llm: List[Tuple] = []
    must_link = set()
    reserved: Dict[str, List[str]] = {}
    reword_first = set()          # cluster paragraphs: no phrase names the page, so MiniMax rewords first
    pointer_nodes = set()         # the writer points the reader to a page here: no "is it about it?" check
    keep_links = not getattr(wp, "repair_links", True)   # the web app: editor links are never touched
    for node in parsed.nodes:
        d = decisions.get(node.node_id)

        # STEP 3a: term links - the anchor is a verbatim term Jev matched to
        # the page that explains it. Deterministic INJECTION, no LLM.
        for t in (d.term_links if d else []):
            proposals.append(LinkProposal(
                node_id=node.node_id, operation=Operation.INJECTION,
                new_anchor_text=t.anchor, target_post_id=t.page.id,
                reason=f'Term link: "{t.anchor}" -> {t.page.title} (Jev fit {t.score:.2f})',
            ))

        # STEP 1.5 (repair): deterministic, no LLM. Jev's pick -> URL_REPLACE,
        # no pick -> REMOVE_LINK.
        if node.node_id in broken_by_node:
            repair = [_to_candidate(d.target)] if d and d.target else []
            for broken_link in broken_by_node[node.node_id]:
                fix = build_fix_for_broken_link(node, broken_link, repair)
                if fix is not None:
                    proposals.append(fix)
            continue

        # STEP 3a': cluster pages placed in this paragraph (cluster_linker.py) - MiniMax must link
        # every one of them, next to any term links here (their words are reserved)
        if d is not None and getattr(d, "cluster_pages", None):
            must_link.add(node.node_id)
            reword_first.add(node.node_id)
            if d.term_links:
                reserved[node.node_id] = [t.anchor for t in d.term_links]
            nodes_needing_llm.append((node, [_to_candidate(p) for p in d.cluster_pages]))
            continue

        # STEP 3b: fallback - a paragraph no term covered, where Jev is very
        # sure about a page. MiniMax picks the anchor.
        # STEP 3c: a cluster page no phrase names (cluster_linker.py) - MiniMax must link it
        # in the paragraph Jev picked, rewording at most 6 words if needed (always reviewed)
        if d is None or d.source not in ("fallback", "cluster") or d.target is None:
            continue
        if d.source == "cluster" or getattr(d, "cue", False):
            must_link.add(node.node_id)
        if getattr(d, "cue", False):
            pointer_nodes.add(node.node_id)
        # the page is Jev's pick; MiniMax only writes the words (MINIMAX_PROMPT=full: Jev's top pages)
        pages = d.targets if mm_proposer.FULL_PROMPT else [d.target]
        nodes_needing_llm.append((node, [_to_candidate(p) for p in pages]))

    run_notes: List[str] = []
    llm_proposals: List[LinkProposal] = []      # every MiniMax proposal that passed, over all rounds
    from jev_linker import JevClient as _JevClient
    text_of = {n.node_id: n.text for n in parsed.nodes}
    node_of = {n.node_id: n for n in parsed.nodes}

    about: Dict[Tuple[str, int], float] = {}     # Jev: does this paragraph really discuss this page?

    def about_gate(items):
        """Before MiniMax is asked: drop every (paragraph, page) Jev says the paragraph doesn't really
        discuss - forcing those made MiniMax change what sentences say (and Jev then refused them)."""
        if not term_linker.ABOUT_CHECK:
            return items
        ask = [(n, c) for n, cands in items if n.node_id not in pointer_nodes for c in cands
               if (n.node_id, c.target_post_id) not in about and inv.get(c.target_post_id) is not None]
        if ask:
            try:
                scores = term_linker.judge_about(_JevClient(stats=jev_stats),
                                                 [(n.text, inv.get(c.target_post_id)) for n, c in ask])
            except Exception:              # no answer: let MiniMax decide, as before
                scores = [1.0] * len(ask)
            for (n, c), sc in zip(ask, scores):
                about[(n.node_id, c.target_post_id)] = sc
        out = []
        for n, cands in items:
            keep = []
            for c in cands:
                sc = about.get((n.node_id, c.target_post_id), 1.0)
                if n.node_id in pointer_nodes or sc >= term_linker.ABOUT_KEEP:
                    keep.append(c)
                elif (n.node_id, c.target_post_id) not in gated_out:
                    gated_out.add((n.node_id, c.target_post_id))
                    pre_rejected.append((LinkProposal.model_construct(
                        node_id=n.node_id, operation=Operation.GENERATED_INJECTION, new_anchor_text="",
                        target_post_id=c.target_post_id, reason=""),
                        f"Jev: this paragraph doesn't really discuss the page's subject (score {sc:.2f}, needs "
                        f"{term_linker.ABOUT_KEEP:.2f}) - MiniMax wasn't asked to force it in."))
            if keep:
                out.append((n, keep))
        return out

    gated_out: Set[Tuple[str, int]] = set()

    def run_minimax(items, must, reword, words, feedback, quick, extra_reserved):
        """One MiniMax round: the call, then every check (MiniMax only adds links, punctuation, the
        anchor rules, Jev's rewording check). Returns (proposals that passed, paragraphs with no answer)."""
        kw = {"must_link": must} if must else {}
        res_words = {nid: list(reserved.get(nid, [])) + list(extra_reserved.get(nid, []))
                     for nid in set(reserved) | set(extra_reserved)}
        if res_words:
            kw["reserved"] = res_words
        if reword:
            kw["reword_first"] = reword
        if keep_links:
            kw["keep_links"] = True
        if words:
            kw["words"] = words
        if feedback:
            kw["feedback"] = feedback
        if quick:
            kw["quick"] = True
        failed: List[str] = []
        items = about_gate(items)
        if not items:
            return [], []
        try:
            got = propose_edits_for_nodes_batch(items, all_nodes_in_order=parsed.nodes, **kw)
            failed = list(getattr(got, "failed", None) or [])
        except Exception as exc:       # MiniMax down / odd answer: keep everything that doesn't need it
            run_notes.append(f"MiniMax failed ({type(exc).__name__}: {str(exc)[:200]}) - the {len(items)} "
                             "paragraph(s) it was asked about got no MiniMax links; phrase links are unaffected.")
            return [], [n.node_id for n, _ in items]
        got = [_trim_rewrite(p, text_of.get(p.node_id, "")) if p.operation == Operation.GENERATED_INJECTION else p
               for p in got]
        # MiniMax only adds links (the slim prompt): anything else it sends back is refused here
        if not mm_proposer.FULL_PROMPT:
            pre_rejected.extend((p, f"MiniMax may only add a link ({p.operation.value} refused).")
                                for p in got if p.operation not in _ADDS_A_LINK)
            got = [p for p in got if p.operation in _ADDS_A_LINK]
        # anchors with a comma: Jev decides whether the phrase is one name in that paragraph
        punct_ok = set()
        commas = [p for p in got if term_linker.needs_punct_check(p.generated_text or p.new_anchor_text or "")
                  and term_linker.anchor_ok(p.generated_text or p.new_anchor_text or "", 1.0, punct_ok=True)
                  and inv.get(p.target_post_id) is not None]
        if commas:
            try:
                scores = term_linker.judge_punctuation(_JevClient(stats=jev_stats), [
                    (text_of.get(p.node_id, ""), p.generated_text or p.new_anchor_text, inv.get(p.target_post_id))
                    for p in commas])
                punct_ok = {id(p) for p, sc in zip(commas, scores) if sc >= term_linker.PUNCT_KEEP}
            except Exception:             # no answer: the plain rule applies (no comma anchors)
                punct_ok = set()
        passed = []
        for p in got:
            words_n = len((p.generated_text or p.new_anchor_text or "").split())
            replaced = len((p.existing_plain_text or "").split()) if p.generated_text else 0
            if words_n > MAX_ANCHOR_WORDS:
                pre_rejected.append((p, f"Anchor has {words_n} words (max {MAX_ANCHOR_WORDS}) - "
                                        "editors link short terms, not clauses."))
            elif not term_linker.anchor_ok(p.generated_text or p.new_anchor_text or "", 1.0, id(p) in punct_ok):
                pre_rejected.append((p, f"Anchor {(p.generated_text or p.new_anchor_text)!r} breaks the anchor rules "
                                        "(punctuation Jev didn't confirm as one name, an unbalanced bracket, a small word at either end, or filler only)."))
            elif replaced > MAX_REWORD_WORDS:
                pre_rejected.append((p, f"Rewording would replace {replaced} words (max {MAX_REWORD_WORDS}) - "
                                        "only a short phrase may be reworded, never a sentence."))
            else:
                passed.append(p)
        # every rewording that passed the rules: Jev checks the new words name the page and the
        # sentence still reads right
        rew = [p for p in passed if p.operation == Operation.GENERATED_INJECTION
               and inv.get(p.target_post_id) is not None and p.existing_plain_text and p.generated_text]
        if rew and term_linker.REWORD_CHECK:
            try:
                scores = term_linker.judge_rewordings(_JevClient(stats=jev_stats), [
                    (text_of.get(p.node_id, ""), p.existing_plain_text, _shown_rewording(p), inv.get(p.target_post_id))
                    for p in rew])
                bad = {id(p): sc for p, sc in zip(rew, scores) if sc < term_linker.REWORD_KEEP}
                pre_rejected.extend((p, f'Jev: rewording "{p.existing_plain_text}" -> "{_shown_rewording(p)}" doesn\'t '
                                        f"clearly name the page or reads wrong (score {bad[id(p)]:.2f}, needs "
                                        f"{term_linker.REWORD_KEEP:.2f}).") for p in rew if id(p) in bad)
                passed = [p for p in passed if id(p) not in bad]
                checked, kept = getattr(jev_stats, "rewordings", (0, 0))
                jev_stats.rewordings = (checked + len(rew), kept + len(rew) - len(bad))
            except Exception as exc:      # no answer: rewordings stay (each is marked for review anyway)
                run_notes.append(f"Rewording check skipped ({type(exc).__name__}) - rewordings kept for review.")
        return passed, failed

    # cluster pages and where they were placed: they get retry rounds until linked
    cluster_want: Dict[int, Tuple[str, object, float]] = {}
    words: Dict[str, Dict[int, str]] = {}
    for nid, d in decisions.items():
        for p in getattr(d, "cluster_pages", None) or []:
            cluster_want[p.id] = (nid, p, getattr(d, "cluster_fit", {}).get(p.id, 0.0))
        if getattr(d, "cluster_phrases", None):
            words[nid] = dict(d.cluster_phrases)

    failed_all: List[str] = []
    if nodes_needing_llm:
        passed, failed = run_minimax(nodes_needing_llm, must_link, reword_first, words, {}, False, {})
        llm_proposals += passed
        failed_all += failed

        def linked_pages():
            return {p.target_post_id for p in llm_proposals}

        def anchors_in(nid):
            return [p.existing_plain_text or p.new_anchor_text for p in llm_proposals if p.node_id == nid]

        def why_failed(nid, pid):
            for p, why in reversed(pre_rejected):
                if p.target_post_id == pid:
                    words_ = p.generated_text or p.new_anchor_text
                    return f'your anchor "{words_}" was refused - {why}'
            if nid in failed:
                return "no answer came back in time."
            return "you left this page out, but a link to it was asked for here."

        # round 2: the same paragraph and words, told why the first try didn't work (quick)
        miss = [pid for pid in cluster_want if pid not in linked_pages()
                and (cluster_want[pid][0], pid) not in gated_out]      # not about it: no retry there
        if miss and CLUSTER_RETRY:
            by_node: Dict[str, list] = {}
            fb: Dict[str, Dict[int, str]] = {}
            for pid in miss:
                nid, page, _ = cluster_want[pid]
                by_node.setdefault(nid, []).append(page)
                fb.setdefault(nid, {})[pid] = why_failed(nid, pid)
            items = [(node_of[nid], [_to_candidate(p) for p in pages]) for nid, pages in by_node.items()]
            passed, failed = run_minimax(items, set(by_node), set(by_node), words, fb, True,
                                         {nid: anchors_in(nid) for nid in by_node})
            llm_proposals += passed
            failed_all += failed
        # round 3: the runner-up paragraph Jev picked, with its own words (quick)
        backups = getattr(jev_stats, "cluster_backups", None) or {}
        miss = [pid for pid in cluster_want if pid not in linked_pages() and pid in backups]
        if miss and CLUSTER_RETRY:
            by_node, w3 = {}, {}
            for pid in miss:
                nid2, phrase2 = backups[pid]
                if nid2 not in node_of:
                    continue
                by_node.setdefault(nid2, []).append(cluster_want[pid][1])
                if phrase2:
                    w3.setdefault(nid2, {})[pid] = phrase2
            items = [(node_of[nid], [_to_candidate(p) for p in pages]) for nid, pages in by_node.items()]
            if items:
                res_extra = {nid: anchors_in(nid) + [t.anchor for t in getattr(decisions.get(nid), "term_links", [])]
                             for nid in by_node}
                passed, failed = run_minimax(items, set(by_node), set(by_node), w3, {}, True, res_extra)
                llm_proposals += passed
                failed_all += failed
        jev_stats.minimax_failed = sorted(set(failed_all) - {p.node_id for p in llm_proposals})
        if jev_stats.minimax_failed:
            run_notes.append(f"MiniMax didn't answer for {len(jev_stats.minimax_failed)} paragraph(s) "
                             f"({', '.join(jev_stats.minimax_failed[:6])}) - their links were skipped.")
        proposals.extend(llm_proposals)

    # STEP 3.8: editor links Jev found a clearly better page for (jev_linker.review_editor_links):
    # same words, new destination. The ONLY change ever made to an editor's link.
    swap_ids, swapped_links = set(), Counter()
    for sw in getattr(jev_stats, "editor_swaps", None) or []:
        p = LinkProposal(node_id=sw["node_id"], operation=Operation.URL_REPLACE,
                         existing_anchor_text=sw["anchor"], existing_href=sw["href"],
                         new_anchor_text=sw["anchor"], target_post_id=sw["new"],
                         reason=(f'Editor link repointed: "{sw["anchor"]}" fits '
                                 f'{getattr(inv.get(sw["new"]), "title", sw["new"])} better (Jev fit {sw["new_fit"]:.2f}) '
                                 f'than {getattr(inv.get(sw["old"]), "title", sw["old"])} ({sw["old_fit"]:.2f})'))
        proposals.append(p)
        swap_ids.add(id(p))
        swapped_links[(sw["href"].strip(), " ".join(sw["anchor"].split()))] += 1

    # STEP 3.9: MiniMax's verbatim anchors - Jev picks how many words they cover, the same check
    # the phrase links got (term_linker.refine_anchors). A reworded anchor is MiniMax's own wording.
    from_minimax = {id(p) for p in llm_proposals}
    mm = [p for p in proposals if p.operation == Operation.INJECTION and id(p) in from_minimax
          and inv.get(p.target_post_id) is not None]
    if mm and term_linker.ANCHOR_CHECK:
        try:
            from jev_linker import JevClient, link_spans
            node_of = {n.node_id: n for n in parsed.nodes}

            def where(n, phrase):
                i = n.text.find(phrase or "\x00")
                return (i, i + len(phrase)) if i >= 0 else None

            items, keep = [], []
            for p in mm:
                n = node_of.get(p.node_id)
                at = where(n, p.new_anchor_text) if n is not None else None
                if at is None:
                    continue
                others = [w for o in proposals if o is not p and o.node_id == p.node_id
                          for w in [where(n, o.new_anchor_text)] if w]
                items.append({"text": n.text, "start": at[0], "anchor": p.new_anchor_text,
                              "page": inv.get(p.target_post_id), "blocked": link_spans(n) + others})
                keep.append(p)
            picks = term_linker.refine_anchors(JevClient(stats=jev_stats), items)
            placed: Dict[str, List[Tuple[int, int]]] = {}
            for p, (start, anchor) in zip(keep, picks):
                span = (start, start + len(anchor))
                if any(span[0] < b and a < span[1] for a, b in placed.get(p.node_id, [])):
                    span = where(node_of[p.node_id], p.new_anchor_text)    # would overlap: keep MiniMax's words
                else:
                    p.new_anchor_text = anchor
                placed.setdefault(p.node_id, []).append(span)
        except Exception as exc:          # no answer: MiniMax's anchors stay as written
            run_notes.append(f"Anchor span check skipped ({type(exc).__name__}).")

    # STEP 4: validate every proposal deterministically. validate_all now
    # takes the whole ParsedPost (not just a node_id -> LinkableNode dict) -
    # it needs the live DOM tag per node too, for the patchability checks
    # that catch a phrase spanning an inline tag boundary (<strong>/<em>)
    # before that ever reaches the patcher - see validator.py's
    # _check_anchor_is_patchable.
    # Never edit an existing link that isn't one of this site's own pages - and, in the web app,
    # never any existing link at all: those are the editor's and stay exactly as published.
    kept = []
    for p in proposals:
        if keep_links and p.operation in _EDITS_EXISTING and id(p) not in swap_ids:
            pre_rejected.append((p, f"Would change an existing link ({p.operation.value}) - the editor's "
                                    "links are kept exactly as published."))
        elif _touches_protected_link(p, site_domain):
            pre_rejected.append((p, f"Would edit an external / non-internal link ({p.existing_href}) - "
                                    "external links are never modified."))
        else:
            kept.append(p)
    proposals = kept

    accepted, rejected = validate_all(proposals, parsed, wp, current_post_id=post_id)
    rejected = pre_rejected + rejected
    # each link was checked alone against the paragraph; two new links on overlapping words in one
    # paragraph can't both be placed: keep the first (word links before rewordings), drop the other
    accepted, clashes = _resolve_overlaps(accepted, parsed, proposals)
    rejected += clashes
    # every link that didn't make it, and why - in the run log
    for p, why in rejected:
        page = inv.get(p.target_post_id) if p.target_post_id is not None else None
        print(f"  [checks] {p.node_id} {p.operation.value} {(p.generated_text or p.new_anchor_text or '')!r} -> "
              f"{getattr(page, 'title', p.target_post_id)!r}: {why[:220]}")

    # A Jev pick flagged for review (low confidence / borderline relevance /
    # pick and relevance disagree) makes every edit on that node need a
    # human look - same gate as the GENERATED_* ops below.
    for e in accepted:
        d = decisions.get(e.node_id)
        if d is not None and d.requires_review:
            e.requires_review = True
            e.reason = (e.reason + " " if e.reason else "") + f"[Jev review: {d.reason}]"

    # a repointed editor link always gets a human look - it changes what the editor chose
    for e in accepted:
        if e.operation == Operation.URL_REPLACE and e.reason.startswith("Editor link repointed"):
            e.requires_review = True

    # STEP 4.5: the safety net - very close cluster pages no round could link get a "Related:" line
    related_edits: List[ValidatedEdit] = []
    if RELATED_LINE and cluster_want and getattr(wp, "allow_related_line", True):   # inbound: never
        hrefs = {(e.new_href or "").rstrip("/") for e in accepted}
        left = sorted(((pid, nid, page, fit) for pid, (nid, page, fit) in cluster_want.items()
                       if fit >= RELATED_MIN and (wp.resolve_permalink(pid) or "").rstrip("/") not in hrefs),
                      key=lambda x: -x[3])[:RELATED_MAX]
        by_node: Dict[str, list] = {}
        for pid, nid, page, fit in left:              # best Jev fit first
            if nid in by_node:
                continue                              # one page per "Related:" line - only the best fit
            by_node[nid] = [(wp.resolve_permalink(pid), page.title, fit)]
        for nid, links in by_node.items():
            try:
                insert_related_line(parsed, nid, [(h, t) for h, t, _ in links])
            except KeyError:
                continue
            for href, title, fit in links:
                related_edits.append(ValidatedEdit(
                    node_id=nid, operation=Operation.RELATED_LINE, new_anchor_text=title, new_href=href,
                    requires_review=True,
                    reason=(f"Related line: Jev rates this cluster page {fit:.0%} related, but no words in the post "
                            "could carry the link - added after the paragraph it fits best")))

    # STEP 5: patch only what was accepted
    # One edit at a time: an edit that can't be placed in the real HTML (its words run across
    # formatting the patcher can't split, or an earlier edit in the same paragraph already took
    # part of them) is skipped and reported, instead of stopping the whole refresh.
    if accepted or related_edits:
        placed = []
        for e in accepted:
            try:
                apply_edit(parsed, e)
                placed.append(e)
            except RuntimeError as exc:
                why = _patch_failure(parsed, e, exc)
                rejected.append((_proposal_for(e, proposals), f"Couldn't be placed in the HTML: {why} - skipped."))
                print(f"  [patch] skipped one edit in {e.node_id}: {why}")
        accepted = placed
        new_html = parsed.render()
    else:
        new_html = original_html
    accepted = accepted + related_edits

    # STEP 6: safety checks before any write. REMOVE_LINK edits are the
    # only ones allowed to shrink the link count, so we count them and
    # tell the safety check to permit exactly that much of a drop.
    expected_removals = sum(1 for e in accepted if e.operation == Operation.REMOVE_LINK)
    added_links = Counter((e.new_href.strip(), " ".join((e.new_anchor_text or "").split()))
                           for e in accepted if e.new_href and (e.operation in _ADDS_A_LINK
                                                                or e.operation == Operation.RELATED_LINE)
                           and _is_protected_href(e.new_href, site_domain))
    safety_ok, safety_notes = _run_safety_checks(original_html, new_html, expected_removals, site_domain,
                                                 added_links=added_links, keep_all_links=keep_links,
                                                 repointed=swapped_links)

    # Generated-content edits (GENERATED_REPLACE / GENERATED_INJECTION) are
    # never allowed to auto-publish, no matter what the caller passed for
    # dry_run - see models.py's ValidatedEdit.requires_review docstring for
    # why. This is enforced HERE, at the one place every edit funnels
    # through before a write, the same reasoning as the dedup cap living in
    # validate_all() rather than in each caller.
    requires_review = any(e.requires_review for e in accepted)

    result = RefreshResult(
        post_id=post_id,
        original_html=original_html,
        new_html=new_html,
        applied_edits=accepted,
        rejected=rejected,
        safety_check_passed=safety_ok,
        safety_check_notes=safety_notes,
        requires_review=requires_review,
        jev_stats=jev_stats,
        jev_decisions=decisions,
        inventory_delta=delta.summary(),
        inventory=inv,
        notes=run_notes,
    )

    if dry_run or requires_review:
        return result  # a review UI shows this; nothing is written

    if safety_ok and accepted:
        wp.push_post_html(post_id, new_html)   # snapshots a revision internally
        result.written_to_wp = True

    return result