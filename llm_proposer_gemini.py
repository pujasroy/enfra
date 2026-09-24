"""
llm_proposer_gemini.py
=======================
STEP 3 from the theory (models.py's docstring): the ONE proposer this
pipeline uses, wired to a real Gemini API call. There used to be a
llm_proposer.py alongside this with a hand-written mock - that's gone now.
There also used to be a separate single-node call path (propose_edits_for_
node + SYSTEM_PROMPT + build_user_prompt) - that's gone too, once
pipeline.py switched to always calling propose_edits_for_nodes_batch()
(even for a single node, as a batch of one - see pipeline.py's main loop).
This file now owns exactly one call shape: the batched one, with
BATCH_SYSTEM_PROMPT / build_batch_user_prompt as its prompt-building half.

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
#   - each node's plain text (nothing else from the post - no surrounding HTML)
#   - a numbered shortlist of real Candidate pages (from candidates.py)
#   - the existing links already in that node (so it can propose URL_REPLACE /
#     STRING_REPLACE / URL_STRING_REPLACE against something real)
# and the response is forced into the LinkProposal schema (models.py) via
# Gemini's structured-output mode (response_schema=...) below - not a plain
# text completion regexed out afterwards.
#
# This is ALWAYS a "batch" of nodes, even when pipeline.py calls it with
# exactly one - see pipeline.py's main loop. A batch of one costs nothing
# extra over a dedicated single-node prompt (still one node's text, one
# candidate list, one "--- NODE <id> ---" header) and means there's only
# ONE call shape to reason about in this file, not two.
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

For each node, you may propose AT MOST ONE link edit, chosen from these six
operations: URL_REPLACE, STRING_REPLACE, URL_STRING_REPLACE, INJECTION,
GENERATED_REPLACE, GENERATED_INJECTION.

The first four are VERBATIM operations: the anchor text must already exist,
word for word, in the node's own text. The last two are GENERATED
operations: the FINAL displayed anchor is short new wording you write
yourself, for when no existing phrase in the node's text works as-is for
the best candidate - e.g. the node's wording is about an older, less
specific topic, and the most relevant candidate is a newer or more
specific page the node's exact words never quite name.

IMPORTANT: a GENERATED operation is NOT for inserting a link with no
connection to the node's actual text. It is a SMALL rewording of text that
is ALREADY there and ALREADY at least somewhat related - never a full
rewrite, and never used when a node has no real overlap with any
candidate at all. If nothing in a node's text has any real connection to
a relevant candidate, propose nothing for that node, exactly as you would
today.

STRONGLY PREFER a verbatim operation whenever any existing phrase in the
node's text can reasonably serve as the anchor. Only use a GENERATED
operation when you have checked and no existing phrase works AS WRITTEN,
but a real, related phrase in the node's text is still there to build
from.

Hard rules (apply separately, per node):
  - You may ONLY pick target_post_id values that appear in THAT NODE'S OWN
    candidate list. Never invent an id or url, and never use a candidate
    listed under a different node.
  - For URL_REPLACE, STRING_REPLACE, URL_STRING_REPLACE, INJECTION:
    new_anchor_text MUST be an exact, verbatim substring of THAT NODE'S
    text. Do not paraphrase, translate, or summarize it.
  - For GENERATED_REPLACE, GENERATED_INJECTION: write your new anchor into
    generated_text - a short, natural phrase (1-8 words), in the same
    voice/tone as the surrounding text. Also copy that same text into
    new_anchor_text (the field is always required by the schema, but for
    these two operations only generated_text is actually used).
  - existing_anchor_text and existing_href MUST exactly match one of the
    existing links given for that node, for URL_REPLACE, STRING_REPLACE,
    URL_STRING_REPLACE, and GENERATED_REPLACE (all four require replacing a
    link that is really there). Leave both null for INJECTION and
    GENERATED_INJECTION (neither has an existing link to point at).
  - For GENERATED_INJECTION ONLY: set existing_plain_text to a real,
    verbatim phrase from that node's text that is NOT already part of a
    link - this is the real text your generated_text is replacing. It must
    be an exact substring of the node's text, same rule as new_anchor_text
    for the verbatim ops. Leave existing_plain_text null for every other
    operation.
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
    The literal JSON schema shape Gemini is constrained to for a SINGLE
    object with an explicit "nothing to propose" case. Everything past
    has_proposal mirrors LinkProposal field-for-field (models.py) - this
    wrapper exists ONLY to give structured output a clean way to say "no
    edit for this node," it does not add any new capability the model
    could use to smuggle out a URL.

    Nothing in THIS file uses it anymore - propose_edits_for_nodes_batch()
    below doesn't need it, since an array can express "no proposal" just by
    omitting an entry (no wrapper flag required). It's kept here because
    candidates_agentic.py imports it for its own finalization step (an
    agentic conversation still ends in one single-object decision, not an
    array) - this file stays its single source of truth rather than a
    second copy living in candidates_agentic.py.
    """
    has_proposal: bool
    node_id: Optional[str] = None
    operation: Optional[Operation] = None
    existing_anchor_text: Optional[str] = None
    existing_href: Optional[str] = None
    new_anchor_text: Optional[str] = None
    target_post_id: Optional[int] = None
    reason: Optional[str] = None


def _call_with_retry(user_prompt: str, system_prompt: str, response_schema):
    """
    Shared retry wrapper around client.models.generate_content(). Gemini
    occasionally returns 503 UNAVAILABLE under load - transient, unrelated
    to our request - so this retries up to 3 times (2s, then 4s backoff)
    on THAT specific error only. A real, non-transient error (bad key, bad
    schema, 404 for a deprecated model) still raises immediately, since we
    only catch errors.ServerError, not every exception.
    """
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
    THE proposer call - real Gemini, structured output. Sends
    `nodes_and_candidates` (any number of nodes, including a batch of just
    one - see pipeline.py's main loop) in ONE request, and gets back a
    JSON array of proposals: one entry per node Gemini decided to edit,
    and it may return fewer entries than nodes if some had nothing worth
    linking (see BATCH_SYSTEM_PROMPT).

    response_schema=list[LinkProposal] here - note this is the REAL
    LinkProposal from models.py directly, no wrapper needed. "An
    empty/missing entry for a node" is how "no edit for that node" is
    expressed at the array level - unlike GeminiProposalResponse (above,
    still used by candidates_agentic.py), there's no per-node has_proposal
    flag to fake, because an array can just omit an entry instead.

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
    # Re-validate every item against the REAL LinkProposal schema - this is
    # the actual enforcement point: a malformed entry raises here rather
    # than silently reaching validator.py.
    proposals = [LinkProposal.model_validate(item) for item in items]

    if return_debug:
        return proposals, user_prompt, raw_json
    return proposals