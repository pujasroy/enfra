"""
validator.py
============
STEP 4 from the theory - THE LAYER THAT ACTUALLY FIXES YOUR BUG.

Takes one LinkProposal (whatever the LLM said) and either:
  - rejects it, with a logged reason (nothing reaches WordPress), or
  - turns it into a ValidatedEdit, with new_href resolved from WordPress
    itself (never from the model's output).

Every check here is deterministic code - no LLM involved - which is exactly
why it can't hallucinate. Run this on EVERY proposal before it's allowed
anywhere near the patcher.
"""

from __future__ import annotations
from typing import Optional, Tuple, List

from models import LinkProposal, ValidatedEdit, Operation, LinkableNode
from wp_client import WordPressClient

MIN_ANCHOR_WORDS = 1
MAX_ANCHOR_WORDS = 8
MAX_LINKS_PER_NODE = 1   # keep it simple: at most one new/changed link per node


class RejectionError(Exception):
    """Raised (and caught by the pipeline) with a human-readable reason,
    so rejections show up in logs instead of silently vanishing."""


def _check_anchor_is_real_substring(anchor: str, node_text: str):
    if anchor not in node_text:
        raise RejectionError(
            f'new_anchor_text "{anchor}" is not a verbatim substring of the node text '
            f'- likely hallucinated/paraphrased. Rejecting.'
        )


def _check_anchor_length(anchor: str):
    word_count = len(anchor.split())
    if not (MIN_ANCHOR_WORDS <= word_count <= MAX_ANCHOR_WORDS):
        raise RejectionError(
            f'new_anchor_text "{anchor}" has {word_count} words, outside allowed '
            f'range [{MIN_ANCHOR_WORDS}, {MAX_ANCHOR_WORDS}]. Rejecting.'
        )


def _check_existing_link_matches(proposal: LinkProposal, node: LinkableNode):
    """
    For *_REPLACE ops, the (existing_anchor_text, existing_href) the model
    claimed to be editing MUST correspond to a link that is really there.
    This is what catches "the model said it was editing a link that doesn't
    exist" - a direct hallucination.
    """
    claimed = (proposal.existing_anchor_text, proposal.existing_href)
    real_pairs = [(l.anchor_text, l.href) for l in node.existing_links]
    if claimed not in real_pairs:
        raise RejectionError(
            f"Proposal claims to edit an existing link {claimed} that was not "
            f"found in node {node.node_id}'s real links {real_pairs}. Rejecting."
        )


def _check_target_is_valid(target_post_id: Optional[int], wp: WordPressClient):
    if target_post_id is None:
        raise RejectionError("No target_post_id given for an operation that requires one.")
    if not wp.post_is_valid_target(target_post_id):
        raise RejectionError(
            f"target_post_id={target_post_id} does not exist / is not published. Rejecting."
        )


def _check_not_self_referential(target_post_id: int, current_post_id: int):
    if target_post_id == current_post_id:
        raise RejectionError("Proposal links a post to itself. Rejecting.")


def validate_proposal(
    proposal: LinkProposal,
    node: LinkableNode,
    wp: WordPressClient,
    current_post_id: int,
) -> ValidatedEdit:
    """
    Raises RejectionError if the proposal fails any check.
    Returns a ValidatedEdit (with a REAL href resolved from WordPress) if it
    passes everything.
    """
    op = proposal.operation

    # --- Rule: anchor text must always be genuine, verbatim text -----------
    _check_anchor_is_real_substring(proposal.new_anchor_text, node.text)
    _check_anchor_length(proposal.new_anchor_text)

    # --- Rule: *_REPLACE and REMOVE_LINK ops must point at a link that
    #     really exists - REMOVE_LINK is included here because it too
    #     claims to be acting on a specific existing <a>, and that claim
    #     needs the same hallucination check as any REPLACE op. -----------
    if op in (Operation.URL_REPLACE, Operation.STRING_REPLACE,
              Operation.URL_STRING_REPLACE, Operation.REMOVE_LINK):
        _check_existing_link_matches(proposal, node)

    # --- REMOVE_LINK has no target at all - it's just deleting a dead
    #     link, so none of the target/href resolution below applies.
    #     Every other operation DOES need a real, resolvable target. -------
    if op == Operation.REMOVE_LINK:
        return ValidatedEdit(
            node_id=proposal.node_id,
            operation=op,
            match_anchor_text=proposal.existing_anchor_text,
            match_href=proposal.existing_href,
            new_anchor_text=proposal.new_anchor_text,
            new_href=None,
            reason=proposal.reason,
        )

    # --- Rule: target page must be real, and not the post itself -----------
    _check_target_is_valid(proposal.target_post_id, wp)
    _check_not_self_referential(proposal.target_post_id, current_post_id)

    # --- Resolve the REAL url ourselves - never trust a model-typed url ----
    new_href = wp.resolve_permalink(proposal.target_post_id)

    return ValidatedEdit(
        node_id=proposal.node_id,
        operation=op,
        match_anchor_text=proposal.existing_anchor_text,
        match_href=proposal.existing_href,
        new_anchor_text=proposal.new_anchor_text,
        new_href=new_href,
        reason=proposal.reason,
    )


def validate_all(
    proposals: List[LinkProposal],
    nodes_by_id: dict,
    wp: WordPressClient,
    current_post_id: int,
) -> Tuple[List[ValidatedEdit], List[Tuple[LinkProposal, str]]]:
    """
    Batch entrypoint used by the pipeline. Returns (accepted, rejected)
    so the caller can log/show rejections instead of just dropping them
    silently - that log is your early-warning system for prompt drift.
    """
    accepted: List[ValidatedEdit] = []
    rejected: List[Tuple[LinkProposal, str]] = []

    links_used_per_node = {}

    for p in proposals:
        node = nodes_by_id.get(p.node_id)
        if node is None:
            rejected.append((p, f"Unknown node_id {p.node_id}"))
            continue

        if links_used_per_node.get(p.node_id, 0) >= MAX_LINKS_PER_NODE:
            rejected.append((p, "Per-node link cap exceeded"))
            continue

        try:
            edit = validate_proposal(p, node, wp, current_post_id)
            accepted.append(edit)
            links_used_per_node[p.node_id] = links_used_per_node.get(p.node_id, 0) + 1
        except RejectionError as e:
            rejected.append((p, str(e)))

    return accepted, rejected