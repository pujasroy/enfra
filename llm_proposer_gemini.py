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
import random
import json
from typing import List, Optional, Tuple

from google import genai
from google.genai import types, errors
from pydantic import BaseModel

from models import LinkableNode, Candidate, LinkProposal, Operation

# Overridable via env var so a model having a bad day (sustained 503s, not
# just a brief spike) can be swapped out in one command with no code edit -
# `export GEMINI_MODEL=some-other-model-name` - instead of editing this
# file and re-copying it into place.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")

# Optional, comma-separated list of models to fall back to if GEMINI_MODEL
# itself keeps returning 503s after using up its own retry budget - e.g.
# `export GEMINI_FALLBACK_MODELS=gemini-2.5-flash,gemini-2.0-flash`. Empty
# by default: we don't hardcode a guessed-at fallback model name here,
# since which specific models are healthy/available changes over time and
# a wrong guess would just be a second silent failure mode. Set this only
# with a model name you know is valid for your API key.
GEMINI_FALLBACK_MODELS = [
    m.strip() for m in os.environ.get("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()
]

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
"--- NODE <id> ---" header. Treat each node's TEXT and EXISTING LINKS
completely independently - what's in one node's block has nothing to do
with any other node's block.

The candidate pages (the real pages you may link to) may appear in one of
two layouts, depending on the request: either ONE shared "CANDIDATE
PAGES" list before all the node blocks (meaning that exact same list of
pages applies to every node below it), or a separate "CANDIDATE PAGES FOR
THIS NODE" list inside each individual node's own block. Either way, the
rule is the same: only ever pick a target_post_id that appears in a
candidate list actually shown to you.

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
  - You may ONLY pick target_post_id values that appear in a candidate
    list that applies to that node (the shared list above all nodes, if
    that's the layout you were given, or that node's own list otherwise).
    Never invent an id or url.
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


def _candidates_key(candidates: List[Candidate]) -> tuple:
    """Order-independent identity for a candidate list, used only to detect
    when every node in a batch was handed the SAME list (see below)."""
    return tuple(sorted((c.target_post_id, c.title, c.url) for c in candidates))


def build_batch_user_prompt(nodes_and_candidates: List[Tuple[LinkableNode, List[Candidate]]]) -> str:
    """
    One prompt covering several nodes at once. Still never includes the
    full post HTML or any node's surrounding context - just each node's
    own isolated text block, one after another.

    TOKEN-BUDGET NOTE: pipeline.py always hands every node in a batch the
    SAME candidate list (get_all_candidates() is computed once per post,
    not per node - see pipeline.py's docstring). Printing that identical
    list again under every single node header is pure waste: on a real,
    long post (100+ linkable nodes isn't unusual), that's the full
    candidate block repeated 100+ times for zero new information, and on
    a real run this alone was enough to blow past Gemini's free-tier
    per-minute input-token quota in a single request. So: if every entry
    shares the exact same candidate list (the normal case), it's printed
    ONCE, up front. Only if candidate lists actually differ per node (not
    how this is used today, but build_batch_user_prompt's signature
    doesn't rule it out) does it fall back to the old per-node listing -
    so nothing breaks for a caller that legitimately does need per-node
    candidates.
    """
    lines: List[str] = []

    candidate_keys = {_candidates_key(c) for _, c in nodes_and_candidates}
    shared_candidates = (
        nodes_and_candidates[0][1] if len(candidate_keys) == 1 and nodes_and_candidates else None
    )

    if shared_candidates is not None:
        lines.append("CANDIDATE PAGES (same list applies to every node below - pick target_post_id from here only):")
        for c in shared_candidates:
            lines.append(f'  - target_post_id={c.target_post_id} title="{c.title}"')
        lines.append("")

    for node, candidates in nodes_and_candidates:
        lines.append(f"--- NODE {node.node_id} ---")
        lines.append(f'TEXT: "{node.text}"')

        if node.existing_links:
            lines.append("EXISTING LINKS IN THIS TEXT:")
            for l in node.existing_links:
                lines.append(f'  - anchor_text="{l.anchor_text}" href="{l.href}"')
        else:
            lines.append("EXISTING LINKS IN THIS TEXT: none")

        if shared_candidates is None:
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
        # No timeout was set before, on either the client or the call - so
        # a genuinely stuck request (vs. a slow-but-fine one) looked
        # identical from the terminal: no error, no output, indefinitely.
        # This caps the underlying HTTP request (including whatever
        # retries the SDK does internally, below our own _call_with_retry)
        # at 2 minutes, so a real hang surfaces as an error we can retry
        # or report, instead of sitting there forever.
        _client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=120_000),  # ms
        )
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


_MAX_ATTEMPTS = 6
_BASE_BACKOFF_SECONDS = 3

# A 429 RESOURCE_EXHAUSTED (free-tier requests-per-minute quota) is a
# DIFFERENT failure mode from a 503 - it's not "the server is busy right
# now," it's "you've made too many calls in this rolling 60s window."
# Exponential backoff starting at 3s doesn't fit that: the fix is to wait
# out enough of the per-minute window, not to hammer the API faster and
# faster. Kept as a small, separate retry budget so a real quota problem
# (e.g. the free tier itself, not just one burst) still surfaces instead
# of silently stalling for minutes.
_MAX_QUOTA_ATTEMPTS = 3
_QUOTA_RETRY_SECONDS = 20


# Fallback models get a smaller retry budget than the primary - if we're
# already on plan B, the point is to find SOME model that's up, not to
# spend another 1.5 minutes exhaustively retrying each one in turn.
_FALLBACK_MAX_ATTEMPTS = 2


def _call_model_with_retry(client, model: str, user_prompt: str, system_prompt: str, response_schema, max_attempts: int):
    """
    Retries ONE specific model against the two known-transient Gemini
    failure modes:

      - errors.ServerError (503 UNAVAILABLE): the API is temporarily
        overloaded. Retries up to max_attempts times with exponential
        backoff (3s, 6s, 12s, ...) plus a little jitter, so a run doesn't
        keep re-hitting the API at the exact same moment a capacity spike
        is happening.
      - errors.ClientError with a 429 RESOURCE_EXHAUSTED body (free-tier
        requests-per-minute quota hit): retries up to _MAX_QUOTA_ATTEMPTS
        times, waiting _QUOTA_RETRY_SECONDS between tries - enough for
        the rolling per-minute window to have room again, without
        stalling a whole minute on every single call.

    Any other error (bad key, bad schema, a 404 for a deprecated model,
    a non-quota 4xx) still raises immediately - we only special-case
    these two known-transient shapes, not every exception.
    """
    last_error = None
    server_error_attempt = 0
    quota_attempt = 0
    while True:
        try:
            return client.models.generate_content(
                model=model,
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
            server_error_attempt += 1
            if server_error_attempt >= max_attempts:
                raise
            backoff = _BASE_BACKOFF_SECONDS * (2 ** (server_error_attempt - 1))
            jitter = random.uniform(0, 1)
            time.sleep(backoff + jitter)
        except errors.ClientError as e:
            is_quota_error = getattr(e, "code", None) == 429 or "RESOURCE_EXHAUSTED" in str(e)
            if not is_quota_error:
                raise
            last_error = e
            quota_attempt += 1
            if quota_attempt >= _MAX_QUOTA_ATTEMPTS:
                raise
            time.sleep(_QUOTA_RETRY_SECONDS)


def _call_with_retry(user_prompt: str, system_prompt: str, response_schema):
    """
    Tries GEMINI_MODEL first, with its full retry budget (_MAX_ATTEMPTS
    for 503s, _MAX_QUOTA_ATTEMPTS for 429s - see _call_model_with_retry).

    If it's STILL failing with a 503 after using that whole budget - i.e.
    this isn't a brief blip, the model is genuinely down/overloaded right
    now - and GEMINI_FALLBACK_MODELS lists any other model names, each one
    is tried in turn with a smaller retry budget (_FALLBACK_MAX_ATTEMPTS),
    stopping at the first one that succeeds. A 429 quota error does NOT
    trigger fallback - switching models doesn't fix "you've made too many
    requests this minute" on the same API key/project, so that still just
    raises after its own retries are exhausted.

    If there are no fallback models configured (the default), behavior is
    identical to before: the primary model's error is what gets raised.
    """
    client = _get_client()
    try:
        return _call_model_with_retry(
            client, GEMINI_MODEL, user_prompt, system_prompt, response_schema, _MAX_ATTEMPTS
        )
    except errors.ServerError as primary_error:
        if not GEMINI_FALLBACK_MODELS:
            raise
        print(
            f"'{GEMINI_MODEL}' is still unavailable after retrying - "
            f"trying fallback model(s): {', '.join(GEMINI_FALLBACK_MODELS)}"
        )
        last_error = primary_error
        for fallback_model in GEMINI_FALLBACK_MODELS:
            try:
                print(f"Trying fallback model '{fallback_model}'...")
                return _call_model_with_retry(
                    client, fallback_model, user_prompt, system_prompt, response_schema,
                    _FALLBACK_MAX_ATTEMPTS,
                )
            except errors.ServerError as e:
                last_error = e
                continue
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

    # Visible progress line. Since pipeline.py now sends every node in
    # ONE request instead of one call per node, a real post can make this
    # a genuinely large prompt - a call that legitimately takes 30-60+
    # seconds looks IDENTICAL to a frozen one if nothing prints between
    # the AFC warning and the result. This is just reassurance, not error
    # handling: the timeout set in _get_client() is what actually catches
    # a real hang.
    print(
        f"Calling Gemini with {len(nodes_and_candidates)} node(s) in a single "
        f"request - this can take a while for a full post, please wait..."
    )
    user_prompt = build_batch_user_prompt(nodes_and_candidates)
    response = _call_with_retry(user_prompt, BATCH_SYSTEM_PROMPT, list[LinkProposal])
    print("Gemini responded.")

    raw_json = response.text
    items = json.loads(raw_json)
    # Re-validate every item against the REAL LinkProposal schema - this is
    # the actual enforcement point: a malformed entry raises here rather
    # than silently reaching validator.py.
    proposals = [LinkProposal.model_validate(item) for item in items]

    if return_debug:
        return proposals, user_prompt, raw_json
    return proposals