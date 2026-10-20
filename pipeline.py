"""
pipeline.py
===========
Wires all the steps together into the thing you'd actually call from
Enfra's content-refresh flow: refresh_internal_links(post_id).

Order of operations (matches the numbered list from the conversation):
  1. parser.parse_post           - HTML -> tree + LinkableNodes
  1.5. link_health.find_broken_links - EDGE CASE: for each node, check if any
                                    EXISTING link is now dead (deleted page /
                                    404). If so, skip the LLM for that node
                                    entirely and deterministically decide
                                    URL_REPLACE (good candidate found) or
                                    REMOVE_LINK (no good candidate) - see
                                    link_health.py for why this doesn't need
                                    an LLM call at all.
  2. inventory.Inventory.sync_from_wp - the site's pages as TITLE + META
                                    DESCRIPTION only (never content, never
                                    an LLM summary), stored once per site
                                    and delta-synced each run: new / edited
                                    / removed pages are detected so cached
                                    Jev shortlists stay correct.
  2.5 jev_linker.select_targets   - TypeSafe Jev narrows the whole inventory
                                    to a pick per node, in three stages
                                    (section shortlist -> top 10 -> yes/no +
                                    final pick). Replaces the MiniLM
                                    embedding retrieval in candidates.py,
                                    which is no longer used here. Headings
                                    and CTAs are never linked; nodes with a
                                    dead link are always considered so step
                                    1.5 can repair them from Jev's pick.
  3. llm_proposer_minimax.propose_edits_for_nodes_batch - real MiniMax call
                                    (all eligible nodes in ONE request per
                                    post), proposes structured edits only.
                                    It now sees just Jev's pick (plus up to
                                    2 other pages Jev rated "keep") for
                                    each node, and nodes where Jev said
                                    "none" are never sent at all.
  4. validator.validate_all      - deterministic accept/reject, resolves real hrefs
  5. patcher.apply_all           - surgical DOM patch, nothing else touched
  6. safety checks + wp.push_post_html - abort on mismatch, else write with
                                    a revision snapshot taken automatically
                                    inside WordPressClient.push_post_html

EXTERNAL LINKS ARE NEVER MODIFIED. Links to other websites, same-page
"#section" anchors, mailto: and tel: links are left exactly as they are -
never replaced, re-pointed, re-worded or removed - enforced three times:
  - link_health.py only ever repairs dead INTERNAL links;
  - any proposal that would edit an existing non-internal link is rejected
    before validation (_touches_protected_link);
  - _run_safety_checks() compares every such link before and after, and
    aborts the write if a single one changed or disappeared.
New links are only ever added around plain text, never inside an existing link.

Also point 7 (review surface) is represented here as `dry_run=True`, which
runs everything up to the patch and returns a diff WITHOUT writing to
WordPress - that's the hook your UI would call for "show me the changes,
let the writer approve."
"""

from __future__ import annotations
import os
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from urllib.parse import urlparse

from parser import parse_post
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
    from collections import Counter
    out = Counter()
    for a in BeautifulSoup(html, "html.parser").find_all("a"):
        href = a.get("href", "")
        if _is_protected_href(href, site_domain):
            out[(href.strip(), " ".join(a.get_text(" ", strip=True).split()))] += 1
    return out


# operations that add a brand-new <a> (as opposed to editing an existing one)
_ADDS_A_LINK = {Operation.INJECTION, Operation.GENERATED_INJECTION}


def _touches_protected_link(p: LinkProposal, site_domain: str) -> bool:
    return bool(p.existing_href) and _is_protected_href(p.existing_href, site_domain)


def _run_safety_checks(
    original_html: str,
    new_html: str,
    expected_removals: int = 0,
    site_domain: Optional[str] = None,
    added_links=None,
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
    for node in parsed.nodes:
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

        # STEP 3b: fallback - a paragraph no term covered, where Jev is very
        # sure about a page. MiniMax picks the anchor.
        if d is None or d.source != "fallback" or d.target is None:
            continue
        nodes_needing_llm.append((node, [_to_candidate(p) for p in d.targets]))

    if nodes_needing_llm:
        for p in propose_edits_for_nodes_batch(nodes_needing_llm, all_nodes_in_order=parsed.nodes):
            words = len((p.generated_text or p.new_anchor_text or "").split())
            replaced = len((p.existing_plain_text or "").split()) if p.generated_text else 0
            if words > MAX_ANCHOR_WORDS:
                pre_rejected.append((p, f"Anchor has {words} words (max {MAX_ANCHOR_WORDS}) - "
                                        "editors link short terms, not clauses."))
            elif not term_linker.anchor_ok(p.generated_text or p.new_anchor_text or "", 1.0):
                pre_rejected.append((p, f"Anchor {(p.generated_text or p.new_anchor_text)!r} breaks the anchor rules "
                                        "(comma inside, or starts / ends on a small word, or filler only)."))
            elif replaced > MAX_REWORD_WORDS:
                pre_rejected.append((p, f"Rewording would replace {replaced} words (max {MAX_REWORD_WORDS}) - "
                                        "only a short phrase may be reworded, never a sentence."))
            else:
                proposals.append(p)

    # STEP 4: validate every proposal deterministically. validate_all now
    # takes the whole ParsedPost (not just a node_id -> LinkableNode dict) -
    # it needs the live DOM tag per node too, for the patchability checks
    # that catch a phrase spanning an inline tag boundary (<strong>/<em>)
    # before that ever reaches the patcher - see validator.py's
    # _check_anchor_is_patchable.
    # Never edit an existing link that isn't one of this site's own pages.
    kept = []
    for p in proposals:
        if _touches_protected_link(p, site_domain):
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

    # STEP 5: patch only what was accepted
    new_html = apply_all(parsed, accepted) if accepted else original_html

    # STEP 6: safety checks before any write. REMOVE_LINK edits are the
    # only ones allowed to shrink the link count, so we count them and
    # tell the safety check to permit exactly that much of a drop.
    expected_removals = sum(1 for e in accepted if e.operation == Operation.REMOVE_LINK)
    from collections import Counter as _Counter
    added_links = _Counter((e.new_href.strip(), " ".join((e.new_anchor_text or "").split()))
                           for e in accepted if e.new_href and e.operation in _ADDS_A_LINK
                           and _is_protected_href(e.new_href, site_domain))
    safety_ok, safety_notes = _run_safety_checks(original_html, new_html, expected_removals, site_domain,
                                                 added_links=added_links)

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
    )

    if dry_run or requires_review:
        return result  # point 7: hand this to a review UI, write nothing

    if safety_ok and accepted:
        wp.push_post_html(post_id, new_html)   # snapshots a revision internally
        result.written_to_wp = True

    return result