"""
pipeline.py
===========
Wires all the steps together into the thing you'd actually call from
Enfra's content-refresh flow: refresh_internal_links(post_id).

Order of operations (matches the numbered list from the conversation):
  1. parser.parse_post           - HTML -> tree + LinkableNodes
  2. candidates.get_candidates   - per-node shortlist of REAL target pages
  3. llm_proposer.propose_edits_for_node - LLM proposes structured edits only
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

from parser import parse_post
from candidates import get_candidates
from llm_proposer import propose_edits_for_node
from validator import validate_all
from patcher import apply_all
from models import ValidatedEdit, LinkProposal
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


def _run_safety_checks(original_html: str, new_html: str) -> Tuple[bool, List[str]]:
    """
    Point 6: pre-write safety net. Cheap structural assertions that catch
    anything the validator missed, before it ever reaches WordPress.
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

    # Anchor count should only ever grow or stay the same in this pipeline
    # (we never delete links) - a drop signals something went wrong.
    orig_links = len(orig_soup.find_all("a"))
    new_links = len(new_soup.find_all("a"))
    if new_links < orig_links:
        ok = False
        notes.append(f"LINK COUNT DROPPED: had {orig_links}, now {new_links}. Aborting write.")

    if not notes:
        notes.append("Safety checks passed: image count unchanged, link count did not drop.")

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

    # STEP 2 + 3: for each node, get candidates then ask the LLM to propose
    proposals: List[LinkProposal] = []
    for node in parsed.nodes:
        cands = get_candidates(node, wp, page_titles)
        if not cands:
            continue
        proposal = propose_edits_for_node(node, cands)
        if proposal is not None:
            proposals.append(proposal)

    # STEP 4: validate every proposal deterministically
    nodes_by_id = {n.node_id: n for n in parsed.nodes}
    accepted, rejected = validate_all(proposals, nodes_by_id, wp, current_post_id=post_id)

    # STEP 5: patch only what was accepted
    new_html = apply_all(parsed, accepted) if accepted else original_html

    # STEP 6: safety checks before any write
    safety_ok, safety_notes = _run_safety_checks(original_html, new_html)

    result = RefreshResult(
        post_id=post_id,
        original_html=original_html,
        new_html=new_html,
        applied_edits=accepted,
        rejected=rejected,
        safety_check_passed=safety_ok,
        safety_check_notes=safety_notes,
    )

    if dry_run:
        return result  # point 7: hand this to a review UI, write nothing

    if safety_ok and accepted:
        wp.push_post_html(post_id, new_html)   # snapshots a revision internally
        result.written_to_wp = True

    return result
