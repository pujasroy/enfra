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
  2. candidates.get_candidates   - per-node shortlist of REAL target pages
                                    (used both by step 1.5 and step 3)
  3. llm_proposer_gemini.propose_edits_for_nodes_batch - real Gemini call
                                    (called with one node per batch here,
                                    so the pipeline never needs the separate
                                    single-node call path), proposes
                                    structured edits only, for nodes NOT
                                    already handled by step 1.5
  4. validator.validate_all      - deterministic accept/reject, resolves real hrefs
  5. patcher.apply_all           - surgical DOM patch, nothing else touched
  6. safety checks + wp.push_post_html - abort on mismatch, else write with
                                    a revision snapshot taken automatically
                                    inside WordPressClient.push_post_html

Also point 7 (review surface) is represented here as `dry_run=True`, which
runs everything up to the patch and returns a diff WITHOUT writing to
WordPress - that's the hook your UI would call for "show me the changes,
let the writer approve."
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
from urllib.parse import urlparse

from parser import parse_post
from candidates import get_candidates
from llm_proposer_gemini import propose_edits_for_nodes_batch
from link_health import find_broken_links, build_fix_for_broken_link
from validator import validate_all
from patcher import apply_all
from models import ValidatedEdit, LinkProposal, Operation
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


def _run_safety_checks(
    original_html: str,
    new_html: str,
    expected_removals: int = 0,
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

    if not notes:
        notes.append(
            "Safety checks passed: image count unchanged, link count did not drop "
            "beyond the deliberate REMOVE_LINK edits."
        )

    return ok, notes


def refresh_internal_links(
    post_id: int,
    wp: WordPressClient,
    page_titles: Dict[int, str],
    dry_run: bool = False,
) -> RefreshResult:
    # STEP 1: parse
    original_html = wp.fetch_post_html(post_id)
    parsed = parse_post(original_html)

    # Site domain, used by link_health to tell internal vs external links
    # apart. Derived from this post's own permalink rather than hardcoded.
    site_domain = wp.resolve_permalink(post_id)

    # STEP 1.5 + 2 + 3: for each node, first check for dead EXISTING
    # links (the edge case) - if found, skip the LLM for this node and
    # decide the fix deterministically. Otherwise, fall through to the
    # normal candidate + LLM flow.
    proposals: List[LinkProposal] = []
    for node in parsed.nodes:
        cands = get_candidates(node, wp, page_titles)

        broken = find_broken_links(node, wp, site_domain)
        if broken:
            # Deterministic path - no LLM call for this node at all.
            for broken_link in broken:
                fix = build_fix_for_broken_link(node, broken_link, cands)
                if fix is not None:
                    proposals.append(fix)
            continue

        if not cands:
            continue
        # Batch call with exactly ONE (node, candidates) pair - same call
        # granularity as before (one Gemini call per node), just routed
        # through the batch path instead of a separate single-node
        # function. The batch schema's "no proposal" case (an empty list
        # back) is simpler than the single-node path's has_proposal
        # wrapper trick, so there's no real downside to always going
        # through this one call shape, even for a batch of one.
        node_proposals = propose_edits_for_nodes_batch([(node, cands)])
        proposals.extend(node_proposals)

    # STEP 4: validate every proposal deterministically
    nodes_by_id = {n.node_id: n for n in parsed.nodes}
    accepted, rejected = validate_all(proposals, nodes_by_id, wp, current_post_id=post_id)

    # STEP 5: patch only what was accepted
    new_html = apply_all(parsed, accepted) if accepted else original_html

    # STEP 6: safety checks before any write. REMOVE_LINK edits are the
    # only ones allowed to shrink the link count, so we count them and
    # tell the safety check to permit exactly that much of a drop.
    expected_removals = sum(1 for e in accepted if e.operation == Operation.REMOVE_LINK)
    safety_ok, safety_notes = _run_safety_checks(original_html, new_html, expected_removals)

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
    )

    if dry_run or requires_review:
        return result  # point 7: hand this to a review UI, write nothing

    if safety_ok and accepted:
        wp.push_post_html(post_id, new_html)   # snapshots a revision internally
        result.written_to_wp = True

    return result