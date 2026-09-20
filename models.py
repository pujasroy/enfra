"""
models.py
=========
Shared data shapes for the interlinking engine.

This is the "contract" layer. Every other file imports these classes instead
of passing raw dicts around, so that a typo or a missing field fails loudly
(Pydantic validation error) instead of silently producing broken HTML later.

Maps to the theory:
- LinkableNode / ExistingLink  -> output of the PARSER step (point 1)
- Candidate                    -> output of the CANDIDATE GENERATOR step (point 2)
- LinkProposal                 -> the JSON schema the LLM must fill in (point 3)
                                   Notice there is NO "href" or "url" field the
                                   model can write freely into - it can only
                                   point at a target_post_id we already gave it.
- ValidatedEdit                -> what comes out of the VALIDATOR (point 4),
                                   the only thing the PATCHER is allowed to apply.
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
    """
    URL_REPLACE = "URL_REPLACE"                # anchor text same, href changes
    STRING_REPLACE = "STRING_REPLACE"           # href same, anchor text changes
    URL_STRING_REPLACE = "URL_STRING_REPLACE"   # both change
    INJECTION = "INJECTION"                     # brand new link, nothing existed before
    REMOVE_LINK = "REMOVE_LINK"                 # existing link is dead, no good replacement -
                                                  # strip the <a>, keep the plain text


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


class Candidate(BaseModel):
    """
    One real, existing internal page the LLM is allowed to link to.
    Produced entirely by our own retrieval code (point 2) - the LLM never
    sees this data until we hand it a shortlist, and it can never invent
    an entry that isn't in this list.
    """
    target_post_id: int
    title: str
    url: str                        # kept here for our own bookkeeping/logging,
                                     # but the LLM's OUTPUT never contains a url -
                                     # see LinkProposal below.


class LinkProposal(BaseModel):
    """
    THE STRUCTURED OUTPUT SCHEMA the LLM must return (point 3).

    This is the single most important object in the whole system. Notice what
    is deliberately absent: no "html" field, no "href" field, no free-text
    URL the model can type out itself. It can only:
      - name a node_id we gave it
      - name an operation
      - write new_anchor_text (checked against real text in validation)
      - point at a target_post_id that came from OUR candidate list

    Everything else (the actual href) is resolved by our own code later,
    from WordPress itself - never from the model's memory.
    """
    node_id: str
    operation: Operation
    existing_anchor_text: Optional[str] = None   # required for *_REPLACE and REMOVE_LINK ops
    existing_href: Optional[str] = None          # required for *_REPLACE and REMOVE_LINK ops
    new_anchor_text: str
    target_post_id: Optional[int] = None         # required for anything that sets a new href;
                                                  # left as None for REMOVE_LINK (no target)
    reason: str = ""                             # optional, useful for the review UI/logs


class ValidatedEdit(BaseModel):
    """
    Output of the validator (point 4). Only objects of this type are allowed
    to reach the patcher. new_href has been resolved by OUR code from
    WordPress's own permalink for target_post_id - it was never typed by the
    LLM. new_href is Optional because REMOVE_LINK has no target at all - it
    just strips the <a> tag, so there's no href to resolve.
    """
    node_id: str
    operation: Operation
    match_anchor_text: Optional[str] = None   # text to find in the node (for REPLACE/REMOVE ops)
    match_href: Optional[str] = None          # href to find in the node (for REPLACE/REMOVE ops)
    new_anchor_text: str
    new_href: Optional[str] = None            # None only for REMOVE_LINK
    reason: str = ""