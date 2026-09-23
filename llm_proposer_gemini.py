"""
llm_proposer_gemini.py
=======================
STEP 3 from the theory (models.py's docstring): the ONE proposer this
pipeline uses, wired to a real Gemini API call. There used to be a
llm_proposer.py alongside this with a hand-written mock - that's gone now;
this file owns SYSTEM_PROMPT / build_user_prompt / BATCH_SYSTEM_PROMPT /
build_batch_user_prompt directly instead of importing them, so this is the
single source of truth for both the prompts and the call that uses them.

WHY THIS STILL CAN'T HALLUCINATE A URL, even though it's now a real model
call: the schema handed to Gemini is still LinkProposal.model_json_schema()
(models.py, unmodified). Gemini's structured-output mode ("response_schema")
FORCES the response to validate against that schema before it's ever
returned to us - the same structured-output guarantee any provider's
tool-calling/JSON-schema mode gives you, just enforced here by Gemini's API.
There is still no "href" or "url" field in the schema for the model to
write a free-typed link into. It can only pick a target_post_id from the
candidate list we hand it in the prompt.

ONE Gemini-specific wrinkle: structured-output APIs generally want every
field in the schema to always be present (nullable, not "sometimes
missing"), which doesn't cleanly support "return nothing" for a bare
LinkProposal. So the schema we actually give Gemini is a small wrapper,
GeminiProposalResponse, with an explicit has_proposal boolean - Gemini
sets that itself, on top of everything else - and we unwrap it back into
Optional[LinkProposal] before returning, so every other file in the
pipeline keeps working with the same models.py types as before.

Requires: pip install google-genai
Requires: the GEMINI_API_KEY environment variable (get one at
https://aistudio.google.com/apikey) - NOT hardcoded here.
"""

from __future__ import annotations
import os
import time
import json
from typing import List, Optional, Tuple

from google import genai
from google.genai import types, errors
from pydantic import BaseModel

from models import LinkableNode, Candidate, LinkProposal, Operation

GEMINI_MODEL = "gemini-3.6-flash"

# ---------------------------------------------------------------------------
# Prompts. The critical design choice: the prompt gives the model
#   - the node's plain text (nothing else from the post - no surrounding HTML)
#   - a numbered shortlist of real Candidate pages (from candidates.py)
#   - the existing links already in that node (so it can propose URL_REPLACE /
#     STRING_REPLACE / URL_STRING_REPLACE against something real)
# and the response is forced into the LinkProposal schema (models.py) via
# Gemini's structured-output mode (response_schema=...) below - not a plain
# text completion regexed out afterwards.
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an internal-linking assistant for a WordPress blog.
You will be given:
  1. The plain text of ONE paragraph/list-item/heading from a post.
  2. A list of existing links already inside that text (if any).
  3. A shortlist of real, existing internal pages you are allowed to link to.

Your job: propose AT MOST ONE link edit for this text, chosen from these
operations: URL_REPLACE, STRING_REPLACE, URL_STRING_REPLACE, INJECTION.

Hard rules:
  - You may ONLY pick target_post_id values that appear in the candidate
    list given to you. Never invent an id or url.
  - new_anchor_text MUST be an exact, verbatim substring of the given text.
    Do not paraphrase, translate, or summarize it.
  - For *_REPLACE operations, existing_anchor_text and existing_href MUST
    exactly match one of the existing links given to you.
  - If nothing in the candidate list is genuinely relevant, return no
    proposal at all rather than forcing a weak link.
  - Respond ONLY in the LinkProposal JSON schema you are given. Do not
    output HTML, markdown, or any prose.
"""


def build_user_prompt(node: LinkableNode, candidates: List[Candidate]) -> str:
    """
    This is what actually gets sent to the model - never the full post HTML,
    never other nodes' text, never a place to type a raw URL.
    """
    lines = [f'TEXT: "{node.text}"', ""]

    if node.existing_links:
        lines.append("EXISTING LINKS IN THIS TEXT:")
        for l in node.existing_links:
            lines.append(f'  - anchor_text="{l.anchor_text}" href="{l.href}"')
    else:
        lines.append("EXISTING LINKS IN THIS TEXT: none")
    lines.append("")

    lines.append("CANDIDATE PAGES YOU MAY LINK TO (pick target_post_id from here only):")
    for c in candidates:
        lines.append(f'  - target_post_id={c.target_post_id} title="{c.title}"')

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# BATCHED version - the middle ground between "one call per node" (safest,
# but repeats the system prompt on every call) and "one call for the whole
# post" (cheapest, but risks the model losing track of which node is which
# once you stuff 200+ paragraphs into one prompt). This sends a GROUP of
# nodes in a single call: the system prompt is paid for once per batch
# instead of once per node, while each individual node block is still small
# and clearly separated, so anchor-text matching stays as reliable as the
# per-node version.
#
# The response schema is just `list[LinkProposal]` (models.py, unchanged) -
# the model returns ONE ENTRY PER NODE IT WANTS TO EDIT, and can leave a
# node out entirely if nothing in that node's candidates is worth linking.
# validator.py's validate_all() already takes a List[LinkProposal], so
# nothing downstream of the LLM call needs to change AT ALL to support
# batching - only how the list gets built changes.
#
# NOTE the cross-node duplicate-target problem this might raise (e.g. two
# different nodes in the same batch both picking the same target_post_id)
# is NOT solved here or by prompting - it's caught deterministically by
# validator.py's MAX_LINKS_PER_TARGET_PER_RUN cap, after every proposal in
# the run (batched or not) has come back. See validator.py for why.
# ---------------------------------------------------------------------------

BATCH_SYSTEM_PROMPT = """You are an internal-linking assistant for a WordPress blog.
You will be given MULTIPLE nodes at once, each one a separate paragraph/
list-item/heading from the same post, clearly separated by a
"--- NODE <id> ---" header. Treat each node completely independently -
text, existing links, and candidates in one node's block have nothing to
do with any other node's block.

For each node, you may propose AT MOST ONE link edit, chosen from these
operations: URL_REPLACE, STRING_REPLACE, URL_STRING_REPLACE, INJECTION.

Hard rules (apply separately, per node):
  - You may ONLY pick target_post_id values that appear in THAT NODE'S OWN
    candidate list. Never invent an id or url, and never use a candidate
    listed under a different node.
  - new_anchor_text MUST be an exact, verbatim substring of THAT NODE'S text.
    Do not paraphrase, translate, or summarize it.
  - For *_REPLACE operations, existing_anchor_text and existing_href MUST
    exactly match one of the existing links given for that node.
  - If nothing in a node's candidate list is genuinely relevant, DO NOT
    include an entry for that node at all - it is fine, and expected, for
    your output to have fewer entries than there were nodes.
  - Every entry you DO return must set node_id to the exact id from that
    node's own "--- NODE <id> ---" header.
  - Respond ONLY as a JSON array of proposals in the schema you are given.
    Do not output HTML, markdown, or any prose outside the array.
"""


def build_batch_user_prompt(nodes_and_candidates: List[Tuple[LinkableNode, List[Candidate]]]) -> str:
    """
    One prompt covering several nodes at once. Still never includes the
    full post HTML or any node's surrounding context - just each node's
    own isolated text block, one after another.
    """
    lines: List[str] = []
    for node, candidates in nodes_and_candidates:
        lines.append(f"--- NODE {node.node_id} ---")
        lines.append(f'TEXT: "{node.text}"')

        if node.existing_links:
            lines.append("EXISTING LINKS IN THIS TEXT:")
            for l in node.existing_links:
                lines.append(f'  - anchor_text="{l.anchor_text}" href="{l.href}"')
        else:
            lines.append("EXISTING LINKS IN THIS TEXT: none")

        lines.append("CANDIDATE PAGES FOR THIS NODE (pick target_post_id from here only):")
        for c in candidates:
            lines.append(f'  - target_post_id={c.target_post_id} title="{c.title}"')
        lines.append("")

    return "\n".join(lines)

_client: Optional[genai.Client] = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Get a key at "
                "https://aistudio.google.com/apikey and export it:\n"
                "  export GEMINI_API_KEY=your-key-here"
            )
        _client = genai.Client(api_key=api_key)
    return _client


class GeminiProposalResponse(BaseModel):
    """
    The literal JSON schema shape Gemini is constrained to. Everything past
    has_proposal mirrors LinkProposal field-for-field (models.py) - this
    wrapper exists ONLY to give structured output a clean way to say "no
    edit for this node," it does not add any new capability the model
    could use to smuggle out a URL.
    """
    has_proposal: bool
    node_id: Optional[str] = None
    operation: Optional[Operation] = None
    existing_anchor_text: Optional[str] = None
    existing_href: Optional[str] = None
    new_anchor_text: Optional[str] = None
    target_post_id: Optional[int] = None
    reason: Optional[str] = None


def propose_edits_for_node(
    node: LinkableNode,
    candidates: List[Candidate],
    return_debug: bool = False,
):
    """
    Real Gemini call for a single node. Returns Optional[LinkProposal] (or
    None if Gemini declines to propose anything, or nothing survives
    back-conversion).

    return_debug=True additionally returns the exact (request_prompt,
    raw_response_json) pair, for the "show what's sent vs what comes back"
    demo - see run_gemini_demo.py.
    """
    if not candidates:
        return (None, None, None) if return_debug else None

    user_prompt = build_user_prompt(node, candidates)

    client = _get_client()

    # Gemini occasionally returns 503 UNAVAILABLE under load - transient,
    # unrelated to our request. A couple of short retries here means a
    # random spike doesn't crash a live demo; a real, non-transient error
    # (bad key, bad schema, 404) still raises immediately since we only
    # catch ServerError, not every exception.
    last_error = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=GeminiProposalResponse,
                    temperature=0.1,
                ),
            )
            break
        except errors.ServerError as e:
            last_error = e
            if attempt < 2:
                time.sleep(2 * (attempt + 1))  # 2s, then 4s
    else:
        raise last_error

    raw_json = response.text  # exactly what Gemini returned, pre-parsing
    parsed = GeminiProposalResponse.model_validate_json(raw_json)

    proposal: Optional[LinkProposal] = None
    if parsed.has_proposal:
        # Re-validate against the REAL LinkProposal schema (models.py) -
        # this is the actual enforcement point: if Gemini's wrapper fields
        # don't satisfy LinkProposal's requirements, this raises rather
        # than silently letting a malformed edit through to the validator.
        proposal = LinkProposal(
            node_id=parsed.node_id or node.node_id,
            operation=parsed.operation,
            existing_anchor_text=parsed.existing_anchor_text,
            existing_href=parsed.existing_href,
            new_anchor_text=parsed.new_anchor_text or "",
            target_post_id=parsed.target_post_id,
            reason=parsed.reason or "",
        )

    if return_debug:
        return proposal, user_prompt, raw_json
    return proposal


def _call_with_retry(user_prompt: str, system_prompt: str, response_schema):
    """Shared retry wrapper (see the comment in propose_edits_for_node) so
    both the per-node and batch paths get the same 503-resilience."""
    client = _get_client()
    last_error = None
    for attempt in range(3):
        try:
            return client.models.generate_content(
                model=GEMINI_MODEL,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    response_schema=response_schema,
                    temperature=0.1,
                ),
            )
        except errors.ServerError as e:
            last_error = e
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    raise last_error


def propose_edits_for_nodes_batch(
    nodes_and_candidates: List[Tuple[LinkableNode, List[Candidate]]],
    return_debug: bool = False,
):
    """
    BATCHED real Gemini call - the middle ground between one call per node
    and one call for the entire post. Sends `nodes_and_candidates` (a GROUP
    of nodes, see pipeline_batched.py's BATCH_SIZE) in ONE request, and
    gets back a JSON array of proposals: one entry per node Gemini decided
    to edit, and it may return fewer entries than nodes if some had
    nothing worth linking (see BATCH_SYSTEM_PROMPT).

    response_schema=list[LinkProposal] here - note this is the REAL
    LinkProposal from models.py directly, no wrapper needed this time,
    because "an empty/missing entry for a node" is how "no edit" is
    expressed at the array level - there's no per-node has_proposal flag
    to fake, unlike the single-node version above.

    Returns List[LinkProposal] - feed straight into validator.validate_all(),
    unchanged.
    """
    nodes_and_candidates = [(n, c) for n, c in nodes_and_candidates if c]
    if not nodes_and_candidates:
        return ([], None, None) if return_debug else []

    user_prompt = build_batch_user_prompt(nodes_and_candidates)
    response = _call_with_retry(user_prompt, BATCH_SYSTEM_PROMPT, list[LinkProposal])

    raw_json = response.text
    items = json.loads(raw_json)
    # Re-validate every item against the REAL LinkProposal schema - same
    # enforcement point as the single-node version: a malformed entry
    # raises here rather than reaching the validator.
    proposals = [LinkProposal.model_validate(item) for item in items]

    if return_debug:
        return proposals, user_prompt, raw_json
    return proposals