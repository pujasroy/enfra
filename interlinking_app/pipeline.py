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
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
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
from patcher import apply_all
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


def refresh_internal_links(
    post_id: int,
    wp: WordPressClient,
    page_titles: Optional[Dict[int, str]] = None,   # no longer needed: titles come from the inventory
    dry_run: bool = False,
    inventory: Optional[Inventory] = None,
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
        decisions, jev_stats = select_targets(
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
        # the page is Jev's pick; MiniMax only writes the words (MINIMAX_PROMPT=full: Jev's top pages)
        pages = d.targets if mm_proposer.FULL_PROMPT else [d.target]
        nodes_needing_llm.append((node, [_to_candidate(p) for p in pages]))

    run_notes: List[str] = []
    llm_proposals: List[LinkProposal] = []
    if nodes_needing_llm:
        extra = {"must_link": must_link} if must_link else {}
        if reserved:
            extra["reserved"] = reserved
        if reword_first:
            extra["reword_first"] = reword_first
        if keep_links:
            extra["keep_links"] = True
        try:
            llm_proposals = propose_edits_for_nodes_batch(nodes_needing_llm, all_nodes_in_order=parsed.nodes, **extra)
            missed = getattr(llm_proposals, "failed", None) or []
            if missed:
                run_notes.append(f"MiniMax didn't answer for {len(missed)} paragraph(s) ({', '.join(missed[:6])}) - "
                                 "their links were skipped; every other paragraph is unaffected.")
        except Exception as exc:       # MiniMax down / odd answer: keep everything that doesn't need it
            run_notes.append(f"MiniMax failed ({type(exc).__name__}: {str(exc)[:200]}) - the {len(nodes_needing_llm)} "
                             "link(s) it would have written were skipped; phrase links are unaffected.")
        llm_proposals = list(llm_proposals)
        # MiniMax only adds links (the slim prompt): anything else it sends back is refused here
        if not mm_proposer.FULL_PROMPT:
            adds = [p for p in llm_proposals if p.operation in _ADDS_A_LINK]
            pre_rejected += [(p, f"MiniMax may only add a link ({p.operation.value} refused).")
                             for p in llm_proposals if p.operation not in _ADDS_A_LINK]
            llm_proposals = adds
        # MiniMax anchors with a comma: Jev decides whether the phrase is one name in that paragraph
        punct_ok = set()
        commas = [p for p in llm_proposals if term_linker.needs_punct_check(p.generated_text or p.new_anchor_text or "")
                  and term_linker.anchor_ok(p.generated_text or p.new_anchor_text or "", 1.0, punct_ok=True)
                  and inv.get(p.target_post_id) is not None]
        if commas:
            try:
                from jev_linker import JevClient
                text_of = {n.node_id: n.text for n in parsed.nodes}
                scores = term_linker.judge_punctuation(JevClient(stats=jev_stats), [
                    (text_of.get(p.node_id, ""), p.generated_text or p.new_anchor_text, inv.get(p.target_post_id))
                    for p in commas])
                punct_ok = {id(p) for p, sc in zip(commas, scores) if sc >= term_linker.PUNCT_KEEP}
            except Exception:             # no answer: the plain rule applies (no comma anchors)
                punct_ok = set()
        for p in llm_proposals:
            words = len((p.generated_text or p.new_anchor_text or "").split())
            replaced = len((p.existing_plain_text or "").split()) if p.generated_text else 0
            if words > MAX_ANCHOR_WORDS:
                pre_rejected.append((p, f"Anchor has {words} words (max {MAX_ANCHOR_WORDS}) - "
                                        "editors link short terms, not clauses."))
            elif not term_linker.anchor_ok(p.generated_text or p.new_anchor_text or "", 1.0, id(p) in punct_ok):
                pre_rejected.append((p, f"Anchor {(p.generated_text or p.new_anchor_text)!r} breaks the anchor rules "
                                        "(punctuation Jev didn't confirm as one name, an unbalanced bracket, a small word at either end, or filler only)."))
            elif replaced > MAX_REWORD_WORDS:
                pre_rejected.append((p, f"Rewording would replace {replaced} words (max {MAX_REWORD_WORDS}) - "
                                        "only a short phrase may be reworded, never a sentence."))
            else:
                proposals.append(p)

    # every MiniMax rewording that passed the rules above: Jev checks the new words name the page
    # and the sentence still reads right
    from_mm = {id(p) for p in llm_proposals}
    rew = [p for p in proposals if id(p) in from_mm and p.operation == Operation.GENERATED_INJECTION
           and inv.get(p.target_post_id) is not None and p.existing_plain_text and p.generated_text]
    if rew and term_linker.REWORD_CHECK:
        try:
            from jev_linker import JevClient
            text_of = {n.node_id: n.text for n in parsed.nodes}
            scores = term_linker.judge_rewordings(JevClient(stats=jev_stats), [
                (text_of.get(p.node_id, ""), p.existing_plain_text, p.generated_text, inv.get(p.target_post_id))
                for p in rew])
            bad = {id(p): sc for p, sc in zip(rew, scores) if sc < term_linker.REWORD_KEEP}
            pre_rejected += [(p, f'Jev: rewording "{p.existing_plain_text}" -> "{p.generated_text}" doesn\'t clearly '
                                 f"name the page or reads wrong (score {bad[id(p)]:.2f}, needs "
                                 f"{term_linker.REWORD_KEEP:.2f}).") for p in rew if id(p) in bad]
            proposals = [p for p in proposals if id(p) not in bad]
            jev_stats.rewordings = (len(rew), len(rew) - len(bad))
        except Exception as exc:      # no answer: rewordings stay (each is marked for review anyway)
            run_notes.append(f"Rewording check skipped ({type(exc).__name__}) - rewordings kept for review.")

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

    # STEP 5: patch only what was accepted
    new_html = apply_all(parsed, accepted) if accepted else original_html

    # STEP 6: safety checks before any write. REMOVE_LINK edits are the
    # only ones allowed to shrink the link count, so we count them and
    # tell the safety check to permit exactly that much of a drop.
    expected_removals = sum(1 for e in accepted if e.operation == Operation.REMOVE_LINK)
    added_links = Counter((e.new_href.strip(), " ".join((e.new_anchor_text or "").split()))
                           for e in accepted if e.new_href and e.operation in _ADDS_A_LINK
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