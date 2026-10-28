"""
models.py - the shared data shapes (Pydantic), so a missing field fails loudly.
================================================================================

WHERE IT SITS
  Imported by almost every file. Data passes between steps as these classes,
  never as loose dicts.

THE SHAPES, IN PIPELINE ORDER
  LinkableNode / ExistingLink   parser.py output: one editable piece of text and its links
  Candidate                     a page a node may link to (id, title, url, excerpt)
  LinkProposal                  what a proposer (term linker, link_health or MiniMax) wants
                                to do. It names a target_post_id, never a URL - the URL is
                                looked up later, so a model can't invent one.
  ValidatedEdit                 validator.py output, the only thing patcher.py applies
  Operation                     the edit types:
                                  INJECTION            new link on existing words
                                  URL_REPLACE          same words, new target
                                  STRING_REPLACE       same target, new words
                                  URL_STRING_REPLACE   both change
                                  REMOVE_LINK          dead link, no replacement: keep the text
                                  GENERATED_INJECTION / GENERATED_REPLACE
                                                       MiniMax reworded a short phrase;
                                                       always needs human review
"""

from __future__ import annotations
from enum import Enum
from typing import Optional, List
from pydantic import BaseModel, Field


class Operation(str, Enum):
    """
    The five actions you described, collapsed to four real operations, plus
    a fifth added later to cover an edge case: what happens when an EXISTING
    link's target has gone dead (page deleted/404) and there's no good page
    left to replace it with? None of the four original ops fit - they all
    assume you're pointing at a real target. REMOVE_LINK covers that gap:
    unwrap the <a>, keep the text, drop the dead link.
    ("URL replace" and "string same and URL replace" are the same thing:
    the anchor text staying identical IS a URL_REPLACE.)

    GENERATED_REPLACE and GENERATED_INJECTION are a deliberate, separate
    add-on: the ONLY two operations where the FINAL anchor text is
    LLM-authored instead of a verbatim substring of the node's real text
    (see LinkProposal.generated_text below). This covers the "the paragraph
    used to be about content optimization, now a more relevant
    content-refresh page exists, but the paragraph never literally says
    'content refresh'" case - relinking here requires a small amount of new
    wording, not just picking different existing words. Both ops still stay
    grounded in something real, though: GENERATED_REPLACE requires a real
    existing LINK to replace (existing_anchor_text/existing_href, same as
    URL_STRING_REPLACE), and GENERATED_INJECTION requires a real existing
    PLAIN-TEXT phrase to replace (existing_plain_text) - neither op ever
    inserts a generated anchor with nothing behind it in the node's actual
    text; only the small swap-in text itself is generated. Kept as their
    own named operations (not a flag on the existing ones) so every check,
    log line, and review queue can tell "verbatim, auto-safe" edits apart
    from "generated, needs a human look" edits just by operation identity -
    see validator.py's _OPS_WITH_GENERATED_TEXT and
    ValidatedEdit.requires_review.
    """
    URL_REPLACE = "URL_REPLACE"                # anchor text same, href changes
    STRING_REPLACE = "STRING_REPLACE"           # href same, anchor text changes
    URL_STRING_REPLACE = "URL_STRING_REPLACE"   # both change
    INJECTION = "INJECTION"                     # brand new link, nothing existed before
    REMOVE_LINK = "REMOVE_LINK"                 # existing link is dead, no good replacement -
                                                  # strip the <a>, keep the plain text
    GENERATED_REPLACE = "GENERATED_REPLACE"     # like URL_STRING_REPLACE, but the new anchor
                                                  # is LLM-generated, not verbatim node text
    GENERATED_INJECTION = "GENERATED_INJECTION" # like INJECTION, but the new anchor/clause
                                                  # is LLM-generated, not verbatim node text
    # a short "Related: <link>" line added after a paragraph - only for a cluster page Jev rates
    # very close to the post that no words in the post could carry (pipeline.py, always reviewed)
    RELATED_LINE = "RELATED_LINE"


class ExistingLink(BaseModel):
    """One <a> tag that already exists in the post, as found by the parser."""
    node_id: str
    anchor_text: str
    href: str


class LinkableNode(BaseModel):
    """
    One text-bearing block (paragraph / list item / heading) that the LLM is
    allowed to see and edit text inside of. Nodes for images, embeds,
    shortcodes, etc. are NEVER turned into one of these, which is what makes
    it structurally impossible for the LLM to touch or drop them.
    """
    node_id: str
    text: str                       # plain text extracted from the node
    existing_links: List[ExistingLink] = Field(default_factory=list)
    # The DOM tag this node came from ("p", "li", "h2", "span" for loose text) - set by
    # parser.py. Used to find headings (sections), bullets (placement nudges) and the intro.
    tag_name: Optional[str] = None


class Candidate(BaseModel):
    """
    One real, existing internal page the LLM is allowed to link to.
    Produced entirely by our own code (jev_linker.py) - the LLM never
    sees this data until we hand it a shortlist, and it can never invent
    an entry that isn't in this list.
    """
    target_post_id: int
    title: str
    url: str                        # kept here for our own bookkeeping/logging,
                                     # but the LLM's OUTPUT never contains a url -
                                     # see LinkProposal below.
    excerpt: str = ""                # short plain-text summary of the CURRENT
                                     # content of this page (WordPress's own
                                     # excerpt, stripped of HTML) - added so the
                                     # LLM can judge topical fit against what a
                                     # candidate page actually says right now,
                                     # not just guess from its title. Title
                                     # alone can't tell "10 SEO Tips" apart from
                                     # a page that's since been rewritten into a
                                     # pricing page but kept the same title -
                                     # see the "stale existing link" edge case
                                     # discussed for link_health.py. Optional
                                     # (defaults to "") so a source that can't
                                     # supply one (a bare title/url list) still
                                     # produces a valid Candidate.


class LinkProposal(BaseModel):
    """
    THE STRUCTURED SCHEMA every proposer fills in (term linker, link_health, MiniMax).

    This is the single most important object in the whole system. Notice what
    is deliberately absent: no "html" field, no "href" field, no free-text
    URL the model can type out itself. It can only:
      - name a node_id we gave it
      - name an operation
      - write new_anchor_text (checked against real text in validation)
      - point at a target_post_id that came from OUR candidate list

    Everything else (the actual href) is resolved by our own code later,
    from WordPress itself - never from the model's memory.

    generated_text is the ONE deliberate exception to "always verbatim",
    scoped to exactly two operations (GENERATED_REPLACE / GENERATED_INJECTION
    - see Operation's docstring). It's a separate field from new_anchor_text
    on purpose: new_anchor_text stays exclusively verbatim-checked for every
    other operation, so which validation rule applies is never ambiguous -
    it's decided by which field is populated, not by extra logic bolted onto
    one shared field.
    """
    node_id: str
    operation: Operation
    existing_anchor_text: Optional[str] = None   # required for *_REPLACE, REMOVE_LINK, and
                                                  # GENERATED_REPLACE ops
    existing_href: Optional[str] = None          # required for *_REPLACE, REMOVE_LINK, and
                                                  # GENERATED_REPLACE ops
    existing_plain_text: Optional[str] = None    # ONLY for GENERATED_INJECTION - a real, existing
                                                  # phrase in the node's text that is NOT already
                                                  # part of a link. Checked as a verbatim substring
                                                  # of node.text, same as any other real-text claim -
                                                  # GENERATED_INJECTION is a swap of real text for a
                                                  # short generated anchor, never a free-floating
                                                  # insertion with nothing behind it.
    new_anchor_text: str
    generated_text: Optional[str] = None         # ONLY for GENERATED_REPLACE / GENERATED_INJECTION -
                                                  # LLM-authored anchor text, NOT checked as a
                                                  # verbatim substring of the node's text
    target_post_id: Optional[int] = None         # required for anything that sets a new href;
                                                  # left as None for REMOVE_LINK (no target)
    reason: str = ""                             # optional, useful for the review UI/logs
    rewritten_text: Optional[str] = None         # GENERATED_INJECTION only, optional: what replaces
                                                  # existing_plain_text in the sentence - it may add a
                                                  # few words ("alcohol withdrawal" -> "withdrawal during
                                                  # alcohol detox at home"); generated_text is the part
                                                  # of it that becomes the link. None = the link IS the
                                                  # replacement (the original shape).


class ValidatedEdit(BaseModel):
    """
    Output of the validator. Only objects of this type are allowed
    to reach the patcher. new_href has been resolved by OUR code from
    WordPress's own permalink for target_post_id - it was never typed by the
    LLM. new_href is Optional because REMOVE_LINK has no target at all - it
    just strips the <a> tag, so there's no href to resolve.

    requires_review is True only for edits from GENERATED_REPLACE /
    GENERATED_INJECTION - the two ops with LLM-authored, non-verbatim anchor
    text. pipeline.py refuses to auto-write a run containing ANY edit with
    requires_review=True, regardless of the caller's dry_run argument - see
    refresh_internal_links(). Every verbatim op (the original five) keeps
    requires_review=False and can auto-publish exactly as before.
    """
    node_id: str
    operation: Operation
    match_anchor_text: Optional[str] = None   # text to find in the node (for REPLACE/REMOVE ops)
    match_href: Optional[str] = None          # href to find in the node (for REPLACE/REMOVE ops)
    new_anchor_text: str
    new_href: Optional[str] = None            # None only for REMOVE_LINK
    requires_review: bool = False             # True for GENERATED_REPLACE / GENERATED_INJECTION
    reason: str = ""
    replacement_text: Optional[str] = None    # GENERATED_INJECTION with a rewritten phrase: replaces
                                              # match_anchor_text; new_anchor_text inside it is the link