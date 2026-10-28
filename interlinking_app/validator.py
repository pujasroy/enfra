"""
validator.py - step 6: accept or reject every proposed edit, with plain code.
=============================================================================

WHERE IT SITS
  pipeline.py runs validate_all() on every proposal (term links, dead-link fixes,
  MiniMax edits) before anything reaches patcher.py. No LLM here, so nothing here
  can hallucinate.

WHAT IT CHECKS
  - the anchor is real text in the node (or, for a rewording, the replaced words are)
  - the patcher can apply it (it doesn't start inside a <strong>, doesn't overlap a link)
  - anchor and generated text are a sensible length
  - the existing link it edits really exists in that node
  - the target page exists, is published, and isn't the post itself
  - each page is linked at most once per run (first proposal wins)

MAIN NAMES
  validate_all(proposals, parsed, wp, current_post_id) -> (accepted, rejected)
  validate_proposal(...) -> ValidatedEdit        raises RejectionError with the reason
  The new link's URL is always wp.resolve_permalink(target_post_id), never the model's text.
"""

from __future__ import annotations
import _paths  # noqa: F401  (finds the shared core/ folder)
from typing import Optional, Tuple, List

from models import LinkProposal, ValidatedEdit, Operation, LinkableNode
from wp_client import WordPressClient
from patcher import phrase_is_patchable, relocate_is_patchable
from parser import ParsedPost

MIN_ANCHOR_WORDS = 1
MAX_ANCHOR_WORDS = 14     # a page's full title quoted in the text may be long (term_linker.title_matches)
# At most this many new/changed links per paragraph. Was 1; real editors
# sometimes link two terms in one paragraph, so the default is now 2.
# Override with MAX_LINKS_PER_NODE (term_linker.py reads the same setting).
# Now 0 = no cap: a link Jev passed is never dropped for sharing a paragraph (term_linker moves
# it to a calmer mention when there is one; otherwise it stacks). VALIDATOR_LINKS_PER_NODE=n
# brings a hard cap back.
MAX_LINKS_PER_NODE = int(__import__("os").environ.get("VALIDATOR_LINKS_PER_NODE", "0"))

# --- Cross-node dedup cap ---------------------------------------------------
# This is the fix for the "lost context" concern: no matter how the LLM
# calls are split up (one call per node, batched, or a single call for the
# whole post), the model has no reliable memory of what it already linked
# to elsewhere in the post. Rather than trying to fix that with prompting
# or bigger context windows, we enforce the guarantee deterministically,
# here, after every proposal has come back - counting how many times each
# target_post_id gets linked in a SINGLE validate_all() run (i.e. one
# refresh pass over one post) and rejecting anything past the cap.
MAX_LINKS_PER_TARGET_PER_RUN = 1

# Operations that actually point the post at a target page. This has to
# match validate_proposal()'s own logic below exactly: every operation
# EXCEPT REMOVE_LINK goes through _check_target_is_valid() and resolves a
# real href from target_post_id - including STRING_REPLACE, which (despite
# the name suggesting "just swap the anchor text") is still validated
# against a target_post_id in this codebase (see validate_proposal). Only
# REMOVE_LINK has no target at all, since it just deletes a dead link.
# GENERATED_REPLACE / GENERATED_INJECTION also resolve a real target and
# href exactly like their verbatim counterparts - generating the anchor
# text changes nothing about the href guarantee.
_OPS_WITH_TARGET = (
    Operation.URL_REPLACE,
    Operation.STRING_REPLACE,
    Operation.URL_STRING_REPLACE,
    Operation.INJECTION,
    Operation.GENERATED_REPLACE,
    Operation.GENERATED_INJECTION,
)

# --- Generated-content add-on ------------------------------------------------
# The ONLY two operations where the anchor text is LLM-authored rather than a
# verbatim substring of node.text (see models.py's Operation docstring for
# the motivating case). Everything else about these ops - target validity,
# self-reference check, href resolution from WordPress, the dedup cap above -
# is identical to the verbatim ops. The one rule that's relaxed is
# _check_anchor_is_real_substring, and ONLY for these two.
_OPS_WITH_GENERATED_TEXT = (
    Operation.GENERATED_REPLACE,
    Operation.GENERATED_INJECTION,
)

# Reusing the same word-count bounds as verbatim anchors - a generated
# anchor still has to read like an anchor, not a run-on sentence. Kept as a
# separate name (not just calling _check_anchor_length again) so the
# rejection message is accurate about which field failed.
GENERATED_MIN_WORDS = MIN_ANCHOR_WORDS
GENERATED_MAX_WORDS = 8          # a MiniMax rewording stays short (titles may be longer: MAX_ANCHOR_WORDS)


class RejectionError(Exception):
    """Raised (and caught by the pipeline) with a human-readable reason,
    so rejections show up in logs instead of silently vanishing."""


def _check_anchor_is_real_substring(anchor: str, node_text: str):
    if anchor not in node_text:
        raise RejectionError(
            f'new_anchor_text "{anchor}" is not a verbatim substring of the node text '
            f'- likely hallucinated/paraphrased. Rejecting.'
        )


def _check_anchor_is_patchable(anchor: str, tag) -> None:
    """
    A SECOND, DIFFERENT check from _check_anchor_is_real_substring above,
    and both are required - one does not imply the other.
    _check_anchor_is_real_substring tests against node.text, which is
    tag.get_text() (parser.py) - flattened across every inline tag
    (<strong>, <em>, ...) inside the node. patcher.py's actual phrase
    search (_wrap_first_occurrence_in_link / _relocate_anchor) can only
    ever find a phrase that sits, uninterrupted, inside ONE real text
    fragment - it never stitches text across a tag boundary. So a phrase
    like "SEO tools" can be a perfectly valid substring of the flattened
    node text while not existing anywhere the patcher can actually find
    it, whenever an inline tag splits it in two (e.g.
    `<strong>SEO</strong> tools`). Without this check, that proposal
    would sail through validation and then crash patcher.py for real,
    instead of being rejected here, cleanly, like every other bad
    proposal.
    """
    if tag is not None and tag.find_parent("a") is not None:
        raise RejectionError(
            "This text sits inside a link already (e.g. an image card or caption wrapped in one <a>) - "
            "a link can't go inside another link. Rejecting.")
    if not phrase_is_patchable(tag, anchor):
        raise RejectionError(
            f'new_anchor_text "{anchor}" is a substring of the node\'s flattened text, '
            f'but does not exist as one unbroken run of real text (it likely spans '
            f'across an inline tag like <strong>/<em>, or its own link, which the '
            f'patcher cannot search across). Rejecting - this would have crashed the '
            f'patcher rather than applying cleanly.'
        )


def _check_relocation_is_patchable(tag, old_anchor_text: str, old_href: str, new_anchor_text: str) -> None:
    """
    Same idea as _check_anchor_is_patchable, but for STRING_REPLACE /
    URL_STRING_REPLACE, which are routed through _relocate_anchor rather
    than _wrap_first_occurrence_in_link directly. _relocate_anchor
    unwraps the OLD anchor before searching for the new one, which can
    merge text across what used to be the old anchor's boundary - so
    this has to simulate that same unwrap first (relocate_is_patchable
    does this on a disposable scratch copy) rather than just checking
    the tag's current, still-linked state.
    """
    if not relocate_is_patchable(tag, old_anchor_text, old_href, new_anchor_text):
        raise RejectionError(
            f'new_anchor_text "{new_anchor_text}" cannot be relocated onto - after '
            f'unwrapping the existing anchor "{old_anchor_text}", it does not exist as '
            f'one unbroken run of real text (likely spans an inline tag boundary). '
            f'Rejecting - this would have crashed the patcher rather than applying cleanly.'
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


def _check_generated_text_present(generated_text: Optional[str]):
    """
    GENERATED_REPLACE / GENERATED_INJECTION skip the verbatim-substring
    check on purpose, but they still can't be empty - this is the minimum
    bar before we even look at length or resolve a target.
    """
    if not generated_text or not generated_text.strip():
        raise RejectionError(
            "generated_text is required for a GENERATED_* operation but was "
            "empty or missing. Rejecting."
        )


def _check_generated_text_length(generated_text: str):
    word_count = len(generated_text.split())
    if not (GENERATED_MIN_WORDS <= word_count <= GENERATED_MAX_WORDS):
        raise RejectionError(
            f'generated_text "{generated_text}" has {word_count} words, outside '
            f'allowed range [{GENERATED_MIN_WORDS}, {GENERATED_MAX_WORDS}]. Rejecting.'
        )


REWRITE_EXTRA_WORDS = 5     # a rewritten phrase may be at most this many words longer than the words it replaces


def _check_rewritten_text(proposal):
    """GENERATED_INJECTION with rewritten_text: the link words must sit inside it, and it may add only
    a few words to the sentence."""
    rw = (getattr(proposal, "rewritten_text", None) or "").strip()
    if not rw:
        return
    if proposal.generated_text not in rw:
        raise RejectionError(f'generated_text "{proposal.generated_text}" is not part of rewritten_text "{rw}".')
    extra = len(rw.split()) - len((proposal.existing_plain_text or "").split())
    if extra > REWRITE_EXTRA_WORDS:
        raise RejectionError(f'rewritten_text "{rw}" adds {extra} words (max {REWRITE_EXTRA_WORDS}).')


def _check_plain_text_is_real_substring(existing_plain_text: Optional[str], node_text: str):
    """
    GENERATED_INJECTION's one grounding requirement. The generated anchor
    doesn't float free - it replaces a real, existing, NOT-yet-linked
    phrase that's already sitting in the node's text. Same logic as
    _check_anchor_is_real_substring, just checking a different field
    (existing_plain_text, not new_anchor_text), because for this op the
    real-text guarantee and the displayed-text guarantee are two separate
    fields, not one.
    """
    if not existing_plain_text:
        raise RejectionError(
            "existing_plain_text is required for GENERATED_INJECTION but was "
            "empty or missing - there must be a real phrase to replace."
        )
    if existing_plain_text not in node_text:
        raise RejectionError(
            f'existing_plain_text "{existing_plain_text}" is not a verbatim substring '
            f'of the node text - GENERATED_INJECTION must replace real, existing text, '
            f'not insert something with nothing behind it. Rejecting.'
        )


def validate_proposal(
    proposal: LinkProposal,
    node: LinkableNode,
    wp: WordPressClient,
    current_post_id: int,
    tag,
) -> ValidatedEdit:
    """
    Raises RejectionError if the proposal fails any check.
    Returns a ValidatedEdit (with a REAL href resolved from WordPress) if it
    passes everything.

    `tag` is the live DOM element for this node (from ParsedPost.tag_for) -
    a new dependency this function didn't used to have. It exists ONLY so
    the patchability checks below (_check_anchor_is_patchable /
    _check_relocation_is_patchable) can confirm a phrase is actually
    locatable by patcher.py's real search logic, not just a substring of
    the flattened node.text - see those functions' docstrings for the
    inline-tag-boundary case this catches. Nothing else in this function
    reads or mutates `tag`.
    """
    op = proposal.operation

    # --- Rule: anchor text must always be genuine, verbatim text - UNLESS
    #     this is one of the two generated-content ops, where the anchor is
    #     deliberately LLM-authored instead. That's the one place this rule
    #     branches; everything else in this function treats both cases the
    #     same way from here on. -------------------------------------------
    if op in _OPS_WITH_GENERATED_TEXT:
        _check_generated_text_present(proposal.generated_text)
        _check_generated_text_length(proposal.generated_text)
        anchor_text = proposal.generated_text
    else:
        _check_anchor_is_real_substring(proposal.new_anchor_text, node.text)
        _check_anchor_length(proposal.new_anchor_text)
        anchor_text = proposal.new_anchor_text

    # --- Rule: what has to be proven real, before this can patch anything.
    #     Three different shapes, all ending in the same two values
    #     (match_text, match_href) that the patcher will use to locate what
    #     to change - the patcher never needs to know verbatim vs generated,
    #     it only ever sees "find this, do that". -------------------------
    if op == Operation.GENERATED_INJECTION:
        # Grounded in a real PLAIN-TEXT phrase, not a link - see
        # _check_plain_text_is_real_substring's docstring for why this is
        # the one place GENERATED_INJECTION still has to prove something
        # real exists in the node.
        _check_plain_text_is_real_substring(proposal.existing_plain_text, node.text)
        # patcher.py's GENERATED_INJECTION branch searches for THIS phrase
        # (not the generated display text) via _wrap_first_occurrence_in_link -
        # so this is the one that needs the patchability check, not anchor_text.
        _check_anchor_is_patchable(proposal.existing_plain_text, tag)
        match_text, match_href = proposal.existing_plain_text, None
        _check_rewritten_text(proposal)
    elif op in (Operation.URL_REPLACE, Operation.STRING_REPLACE,
                Operation.URL_STRING_REPLACE, Operation.REMOVE_LINK,
                Operation.GENERATED_REPLACE):
        # Grounded in a real existing LINK - REMOVE_LINK is included
        # because it too claims to be acting on a specific existing <a>,
        # and GENERATED_REPLACE needs the same proof as URL_STRING_REPLACE
        # does, since generating a new anchor doesn't relax the
        # requirement that the link being replaced is real.
        _check_existing_link_matches(proposal, node)
        match_text, match_href = proposal.existing_anchor_text, proposal.existing_href
        if op in (Operation.STRING_REPLACE, Operation.URL_STRING_REPLACE):
            # These two are the ones routed through _relocate_anchor
            # (unwrap old anchor, then search for the new one) - URL_REPLACE
            # never touches the anchor text, REMOVE_LINK just unwraps with
            # no search, and GENERATED_REPLACE retexts the same <a> in
            # place with no search either (see patcher.py's comment on
            # why GENERATED_REPLACE is deliberately NOT routed this way).
            _check_relocation_is_patchable(tag, proposal.existing_anchor_text, proposal.existing_href, anchor_text)
    else:
        # Plain INJECTION - nothing existing to point at yet. patcher.py
        # searches for anchor_text itself here.
        _check_anchor_is_patchable(anchor_text, tag)
        match_text, match_href = None, None

    # --- REMOVE_LINK has no target at all - it's just deleting a dead
    #     link, so none of the target/href resolution below applies.
    #     Every other operation DOES need a real, resolvable target. -------
    if op == Operation.REMOVE_LINK:
        return ValidatedEdit(
            node_id=proposal.node_id,
            operation=op,
            match_anchor_text=match_text,
            match_href=match_href,
            new_anchor_text=anchor_text,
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
        match_anchor_text=match_text,
        match_href=match_href,
        new_anchor_text=anchor_text,
        new_href=new_href,
        # Only the two generated-content ops require a human look before
        # this can ever be written to WordPress - see pipeline.py.
        requires_review=(op in _OPS_WITH_GENERATED_TEXT),
        reason=proposal.reason,
        replacement_text=((getattr(proposal, "rewritten_text", None) or "").strip() or None)
        if op == Operation.GENERATED_INJECTION else None,
    )


def validate_all(
    proposals: List[LinkProposal],
    parsed: ParsedPost,
    wp: WordPressClient,
    current_post_id: int,
) -> Tuple[List[ValidatedEdit], List[Tuple[LinkProposal, str]]]:
    """
    Batch entrypoint used by the pipeline. Returns (accepted, rejected)
    so the caller can log/show rejections instead of just dropping them
    silently - that log is your early-warning system for prompt drift.

    Takes the whole ParsedPost now (used to be just a node_id -> LinkableNode
    dict) - validate_proposal() needs the live DOM tag per node too, for the
    patchability checks (see _check_anchor_is_patchable's docstring), and
    ParsedPost is what can hand out both the LinkableNode (.node()) and the
    tag (.tag_for()) for a given node_id.

    This is also where the cross-node dedup cap lives (see
    MAX_LINKS_PER_TARGET_PER_RUN above): it's enforced HERE, not inside
    validate_proposal(), because a single proposal has no way to know what
    earlier proposals in the same run already did - only the loop that
    walks the whole batch can see that. That's deliberate: it means the
    cap holds regardless of whether `proposals` came from 217 separate
    per-node calls, a handful of batched calls, or one call for the entire
    post - the LLM's call granularity never affects the guarantee, because
    the guarantee doesn't live in the LLM.
    """
    accepted: List[ValidatedEdit] = []
    rejected: List[Tuple[LinkProposal, str]] = []

    links_used_per_node = {}
    links_used_per_target = {}

    for p in proposals:
        try:
            node = parsed.node(p.node_id)
            tag = parsed.tag_for(p.node_id)
        except KeyError:
            rejected.append((p, f"Unknown node_id {p.node_id}"))
            continue

        if MAX_LINKS_PER_NODE > 0 and links_used_per_node.get(p.node_id, 0) >= MAX_LINKS_PER_NODE:
            rejected.append((p, "Per-node link cap exceeded"))
            continue

        # --- Cross-node cap: reject BEFORE validate_proposal() resolves the
        #     real href, so a proposal that would just be duplicate linking
        #     to an already-saturated target never even reaches the
        #     WordPress lookups. Checked against the model's raw claim
        #     (proposal.operation / target_post_id), not a resolved edit. --
        if p.operation in _OPS_WITH_TARGET and p.target_post_id is not None:
            used = links_used_per_target.get(p.target_post_id, 0)
            if used >= MAX_LINKS_PER_TARGET_PER_RUN:
                rejected.append((
                    p,
                    f"target_post_id={p.target_post_id} already linked "
                    f"{used} time(s) elsewhere in this run "
                    f"(cap={MAX_LINKS_PER_TARGET_PER_RUN}). Rejecting to avoid "
                    f"over-linking the same page across the post."
                ))
                continue

        try:
            edit = validate_proposal(p, node, wp, current_post_id, tag)
            accepted.append(edit)
            links_used_per_node[p.node_id] = links_used_per_node.get(p.node_id, 0) + 1
            if p.operation in _OPS_WITH_TARGET and p.target_post_id is not None:
                links_used_per_target[p.target_post_id] = (
                    links_used_per_target.get(p.target_post_id, 0) + 1
                )
        except RejectionError as e:
            rejected.append((p, str(e)))

    return accepted, rejected