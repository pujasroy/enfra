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
  2. candidates.get_all_candidates OR candidates.get_candidates - which
                                    one depends on how big the site's
                                    candidate pool is (see
                                    CANDIDATE_POOL_FILTER_THRESHOLD below).
                                    Below the threshold: get_all_candidates,
                                    the FULL real candidate list (every
                                    page, no scoring/filtering), computed
                                    once and handed to every node - the LLM
                                    does 100% of the relevance judgment, not
                                    a cosine-similarity pre-filter. At or
                                    above it: get_candidates (similarity +
                                    lexical blended, per node - see
                                    candidates.py's module docstring for why
                                    it's now solid enough to gate the real
                                    decision, not just dead-link repair),
                                    so a site with hundreds/thousands of
                                    posts doesn't put its entire inventory
                                    into every node's prompt. Either way,
                                    get_candidates() is ALSO still used by
                                    step 1.5's dead-link repair below, which
                                    is a deterministic decision, not an LLM
                                    one - see link_health.py.
  3. llm_proposer_minimax.propose_edits_for_nodes_batch - real MiniMax call
                                    (all eligible nodes in ONE request per
                                    post, not one call per node - see the
                                    comment above nodes_needing_llm below),
                                    proposes structured edits only, for
                                    nodes NOT already handled by step 1.5.
                                    Same call shape as the also-still-
                                    present llm_proposer_gemini.py and
                                    llm_proposer_groq.py - swap the import
                                    below to go back to either for the
                                    interlinking decision itself. Switched
                                    from Groq to MiniMax because Groq's
                                    free-tier daily quota (shared across
                                    EVERY call against one model, including
                                    page_summarizer.py's) was observed
                                    stalling a real run for ~1700 seconds
                                    mid-refresh; MiniMax is paid (small
                                    per-call cost, see llm_proposer_minimax.py's
                                    module docstring) with no such daily cap.
                                    (page_summarizer.py's candidate-excerpt
                                    generation is a SEPARATE choice of
                                    provider - see its own module docstring
                                    - independent of this one, and is left
                                    on Groq since those calls are cheap,
                                    already cached, and unaffected by this
                                    switch.)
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
import os
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
from urllib.parse import urlparse

from parser import parse_post
from candidates import get_candidates, get_all_candidates
from llm_proposer_minimax import propose_edits_for_nodes_batch
from link_health import find_broken_links, build_fix_for_broken_link

# Once a site's real candidate pool (every page wp.list_candidate_pages()
# returns) is at or above this many pages, refresh_internal_links() stops
# handing the LLM get_all_candidates()'s full, unscored inventory and
# switches to candidates.get_candidates()'s similarity+lexical shortlist
# per node instead - see this module's docstring point 2. Below the
# threshold, get_all_candidates() stays the default specifically because
# it's the MORE accurate choice when it's affordable: 100% of relevance
# judgment stays with the LLM rather than a pre-filter's. 60 is a
# deliberately conservative line (comfortably past Enfra's own ~20-30
# posts, so nothing about today's real usage changes) rather than a
# number tuned against a cost curve - see
# test_candidate_filter_tuning.py's benchmark section for the actual
# token-cost numbers behind why this needs to exist at all once a pool
# gets into the hundreds.
CANDIDATE_POOL_FILTER_THRESHOLD = int(
    os.environ.get("CANDIDATE_POOL_FILTER_THRESHOLD", "60")
)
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
    #
    # TWO different candidate sources, deliberately kept separate:
    #   - all_candidates (get_all_candidates): the FULL real candidate
    #     list, no embedding/scoring/cutoff, SAME list reused for every
    #     node - only built/used at all when the pool is small enough
    #     (below CANDIDATE_POOL_FILTER_THRESHOLD) that 100% of relevance
    #     judgment can safely stay with the LLM, not a pre-filter's.
    #   - get_candidates() (similarity + lexical blended, per node): used
    #     for step 1.5's dead-link auto-repair below REGARDLESS of pool
    #     size (that's a deterministic, non-LLM decision - see
    #     link_health.py's docstring - it always needs the single
    #     best-ranked match, never the full list). ALSO becomes the main
    #     candidate source for the LLM path itself once the pool is at or
    #     above the threshold - see module docstring and
    #     CANDIDATE_POOL_FILTER_THRESHOLD above.
    proposals: List[LinkProposal] = []
    pool_size = len(wp.list_candidate_pages())
    use_filtered_candidates = pool_size >= CANDIDATE_POOL_FILTER_THRESHOLD
    # Only pay for get_all_candidates() - which summarizes/embeds-worth
    # nothing itself, but DOES call get_or_generate_summary() for every
    # single page - when the pool is small enough that we're actually
    # going to use its output. Past the threshold, per-node
    # get_candidates() calls below generate summaries for only the pages
    # that end up relevant to each node, not the whole inventory up front.
    all_candidates = (
        None if use_filtered_candidates
        else get_all_candidates(wp, page_titles, exclude_post_id=post_id)
    )
    # Nodes that need an LLM opinion are collected here instead of being
    # sent one at a time. propose_edits_for_nodes_batch() already accepts
    # any number of (node, candidates) pairs in a single request (see its
    # docstring) - calling it once per node was just an earlier, simpler
    # way to wire it up, and it has a real cost: any provider's free tier
    # (Groq's or Gemini's) caps requests per minute/day, and a real post
    # commonly has more linkable nodes than that per-minute cap allows, so
    # a per-node loop can blow the quota before it gets through the first
    # paragraph or two. Batching every eligible node into ONE call per
    # post keeps this comfortably under the limit regardless of how many
    # nodes a post has.
    nodes_needing_llm: List[Tuple] = []
    for node in parsed.nodes:
        # all_nodes_in_order=parsed.nodes is passed to EVERY get_candidates()
        # call below (not just the LLM path) so its context-window
        # retrieval (see candidates.py docstring point 4) benefits the
        # deterministic dead-link repair path too - a dead link's own node
        # text deserves the same widened query as any other node's.
        broken = find_broken_links(node, wp, site_domain)
        if broken:
            # Deterministic path - no LLM call for this node at all.
            similarity_ranked = get_candidates(
                node, wp, page_titles, all_nodes_in_order=parsed.nodes, exclude_post_id=post_id
            )
            for broken_link in broken:
                fix = build_fix_for_broken_link(node, broken_link, similarity_ranked)
                if fix is not None:
                    proposals.append(fix)
            continue

        # Below the threshold, every node shares the one precomputed
        # all_candidates list (the original behavior). At/above it, each
        # node gets its OWN similarity+lexical shortlist - necessarily
        # different per node, since get_candidates() scores against that
        # node's specific (context-widened) text.
        node_candidates = (
            get_candidates(
                node, wp, page_titles, all_nodes_in_order=parsed.nodes, exclude_post_id=post_id
            )
            if use_filtered_candidates else all_candidates
        )
        if not node_candidates:
            continue
        nodes_needing_llm.append((node, node_candidates))

    if nodes_needing_llm:
        # all_nodes_in_order=parsed.nodes lets the prompt give each node a
        # bit of surrounding-paragraph CONTEXT (see build_batch_user_prompt,
        # defined in llm_proposer_gemini.py and shared/imported by
        # llm_proposer_groq.py - see that file's docstring) - the model can
        # then judge whether a
        # candidate, or an EXISTING link already in the node, still fits
        # the actual surrounding discussion, instead of judging one
        # isolated sentence in a vacuum.
        proposals.extend(propose_edits_for_nodes_batch(nodes_needing_llm, all_nodes_in_order=parsed.nodes))

    # STEP 4: validate every proposal deterministically. validate_all now
    # takes the whole ParsedPost (not just a node_id -> LinkableNode dict) -
    # it needs the live DOM tag per node too, for the patchability checks
    # that catch a phrase spanning an inline tag boundary (<strong>/<em>)
    # before that ever reaches the patcher - see validator.py's
    # _check_anchor_is_patchable.
    accepted, rejected = validate_all(proposals, parsed, wp, current_post_id=post_id)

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