"""
llm_proposer_groq.py
=====================
A second proposer, alongside llm_proposer_gemini.py, wired to Groq's API
instead of Gemini's - so you can A/B the same batch-of-nodes prompt against
a different provider without touching pipeline.py, candidates.py, or
page_summarizer.py at all.

WHY THIS EXISTS: Gemini's free tier caps some models at as low as 20
requests/DAY (see llm_proposer_gemini.py's _is_daily_quota_error
docstring) - Groq's free tier is far more generous (hundreds to low
thousands of requests/day depending on model, see
https://console.groq.com/docs/rate-limits), which matters a lot for a
prototype that's still being iterated on and re-run constantly.

WHAT'S SHARED vs. WHAT'S NEW:
  - BATCH_SYSTEM_PROMPT and build_batch_user_prompt are imported straight
    from llm_proposer_gemini.py, unchanged. The prompt text itself has
    nothing Gemini-specific in it - it's plain instructions plus plain
    text - so there's no reason to fork or duplicate it. If you tune the
    prompt, you only ever edit it in ONE place (llm_proposer_gemini.py)
    and both proposers pick up the change.
  - Everything below the prompt (the client, the retry/fallback logic,
    the actual API call, response parsing) is new, because Groq's SDK,
    error types, and structured-output mechanics are different from
    Gemini's.

HOW STRUCTURED OUTPUT WORKS HERE, DIFFERENTLY FROM GEMINI: Gemini has a
response_schema=... parameter that forces the response to validate against
a schema before it's ever returned. Groq's Python client (OpenAI-compatible)
only reliably offers response_format={"type": "json_object"} across all
models - a strict, model-enforced json_schema mode exists for some models
but not all (some Groq models, e.g. the gpt-oss family, are reported not
to support it properly - see
https://community.groq.com/t/openai-gpt-oss-models-doesnt-support-structure-output/181).
So instead this file:
  1. spells out the exact JSON shape it wants directly in the system
     prompt (see _SCHEMA_INSTRUCTIONS below), including "respond with a
     JSON OBJECT (not a bare array), shaped {"proposals": [...]}" - most
     JSON-object modes require an object at the top level, not an array;
  2. asks for response_format={"type": "json_object"}, which IS broadly
     supported;
  3. re-validates every returned item against the REAL LinkProposal
     pydantic schema (models.py) after parsing - same enforcement point
     as llm_proposer_gemini.py's propose_edits_for_nodes_batch. A
     malformed entry raises here, same as it always has, so nothing
     downstream ever sees an unvalidated object regardless of which
     provider produced it.
There is still no "href"/"url" field in the schema for the model to
smuggle a made-up link through - it can only ever pick a target_post_id
from the candidate list handed to it in the prompt, exactly as before.

Requires: pip install groq
Requires: the GROQ_API_KEY environment variable (get one at
https://console.groq.com/keys) - NOT hardcoded here.
"""

from __future__ import annotations
import os
import time
import random
import json
from typing import List, Optional, Tuple

from groq import Groq, RateLimitError, APIStatusError, APIConnectionError

from models import LinkableNode, Candidate, LinkProposal
from llm_proposer_gemini import BATCH_SYSTEM_PROMPT, build_batch_user_prompt
import llm_proposal_cache

# Overridable via env var, same pattern as GEMINI_MODEL - swap models with
# `export GROQ_MODEL=some-other-model-name`, no code edit needed.
#
# openai/gpt-oss-20b is the default. History of this default, in order:
#   1. llama-3.3-70b-versatile - 404'd as "model_not_found" on a real
#      account even though Groq's own docs list it as production.
#   2. openai/gpt-oss-20b - worked for several batches, then failed once
#      with a 400 "json_validate_failed" mid-run: the community report
#      noted below (gpt-oss models not reliably supporting structured
#      output) turned out to apply for real, not just in theory.
#      _call_model_with_retry now retries that SPECIFIC failure on the
#      same model a few times before giving up (see
#      _is_json_validate_failure) - it's a nondeterministic generation
#      hiccup, not a guaranteed failure, so simply asking again usually
#      works.
#   3. llama-3.1-8b-instant - ALSO 404'd as model_not_found on this same
#      account, despite being listed as production too. At this point the
#      pattern is clear: every Llama model tried has 404'd on this
#      specific account/key, while gpt-oss-20b is the one confirmed to
#      actually work (aside from the occasional retried JSON failure
#      above) - so back to gpt-oss-20b (4), now with the retry logic that
#      the first attempt at it didn't have yet.
#
# If your account's model access ever changes (or you're running this on
# a DIFFERENT Groq account/key than the one these 404s were observed on),
# check console.groq.com/playground - its model dropdown shows exactly
# what that key currently has access to - and export GROQ_MODEL to
# whatever's listed there.
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")

# Optional, comma-separated fallback models - same idea as
# GEMINI_FALLBACK_MODELS. openai/gpt-oss-120b (same family, different
# size) rather than a Llama model as the fallback, given every Llama model
# tried so far has 404'd on this account (see GROQ_MODEL's comment) - a
# same-family fallback at least has a real chance of actually being
# available, even though it doesn't fully avoid the gpt-oss structured-
# output flakiness. Override with `export GROQ_FALLBACK_MODELS=...` any
# time - worth re-adding a Llama model here if your account's access ever
# changes.
GROQ_FALLBACK_MODELS = [
    m.strip() for m in os.environ.get("GROQ_FALLBACK_MODELS", "openai/gpt-oss-120b").split(",") if m.strip()
]

_SCHEMA_INSTRUCTIONS = """
Respond with a single JSON OBJECT (not a bare array) of exactly this shape:
{"proposals": [ <zero or more proposal objects, one per node you are editing> ]}

Each proposal object must have exactly these fields:
  - node_id: string (required) - the exact id from that node's own header
  - operation: string (required) - one of "URL_REPLACE", "STRING_REPLACE",
    "URL_STRING_REPLACE", "INJECTION", "GENERATED_REPLACE",
    "GENERATED_INJECTION"
  - existing_anchor_text: string or null
  - existing_href: string or null
  - existing_plain_text: string or null
  - new_anchor_text: string (required, even for GENERATED_* operations -
    see the rules above for what to put there)
  - generated_text: string or null
  - target_post_id: integer (required) - must be one of the target_post_id
    values shown in a candidate list you were actually given
  - reason: string or null - a short note on why this edit makes sense

If a node has nothing worth linking, simply omit an entry for it - do not
include a null or empty placeholder entry. Output ONLY the JSON object,
no markdown code fences, no prose before or after it.
"""

_GROQ_SYSTEM_PROMPT = BATCH_SYSTEM_PROMPT + _SCHEMA_INSTRUCTIONS

_MAX_ATTEMPTS = 6
_BASE_BACKOFF_SECONDS = 3

# Same split as llm_proposer_gemini.py's quota handling: a rate limit that
# clears in seconds (per-minute/per-second style) is worth waiting out;
# see _call_with_retry for why a fallback model is tried regardless, since
# Groq's per-model daily caps mean a different model may simply have
# unused quota left even if this one's rate limit hasn't cleared yet.
_MAX_RATE_LIMIT_ATTEMPTS = 3
_RATE_LIMIT_RETRY_SECONDS = 20
_FALLBACK_MAX_ATTEMPTS = 2

# A json_validate_failed 400 (see _is_json_validate_failure below) is a
# GENERATION failure, not a request-shape problem - the model attempted a
# response and produced something that didn't parse/validate as the JSON
# object mode requires. This is nondeterministic (temperature=0.1 is low
# but not 0), so simply asking the SAME model again has a real chance of
# succeeding on the next attempt, unlike a genuinely malformed request
# (which would fail identically every time). Small budget, since this
# isn't a rate limit or a server hiccup - if it keeps failing, that's a
# real signal the model doesn't handle this particular prompt/schema well,
# and _call_with_retry's fallback-to-another-model is the right next step.
_MAX_JSON_VALIDATE_ATTEMPTS = 3

_client: Optional[Groq] = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Get a key at "
                "https://console.groq.com/keys and export it:\n"
                "  export GROQ_API_KEY=your-key-here"
            )
        _client = Groq(api_key=api_key, timeout=120.0)
    return _client


def _retry_after_seconds(e: RateLimitError, default: float) -> float:
    """
    Groq (like most OpenAI-compatible APIs) can send a Retry-After header
    telling you exactly how long to wait - prefer that over our own fixed
    guess whenever it's present, since it's the actual authoritative
    answer from the server rather than a guess baked into this file.
    """
    try:
        header_value = e.response.headers.get("retry-after")
        if header_value is not None:
            return float(header_value)
    except Exception:
        pass
    return default


def _is_json_validate_failure(e: APIStatusError) -> bool:
    """
    Groq's own structured-output enforcement rejected the model's
    response before ever returning it to us - the response body looks
    like {"error": {"code": "json_validate_failed", ...}} with a 400
    status. Seen for real on openai/gpt-oss-20b (see GROQ_MODEL's comment
    above) - this is Groq validating the model's OWN generation against
    its json_object mode and finding it invalid, not a problem with the
    request we sent. Checks e.body (the parsed JSON error response, per
    groq's APIError.body) first, falling back to a substring check on
    str(e) in case body isn't a dict for some reason (defensive, not
    expected in normal operation).
    """
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        code = body.get("error", {}).get("code") if isinstance(body.get("error"), dict) else None
        if code == "json_validate_failed":
            return True
    return "json_validate_failed" in str(e)


def _call_model_with_retry(client: Groq, model: str, user_prompt: str, system_prompt: str, max_attempts: int):
    """
    Retries ONE specific model against Groq's known-transient failure
    modes:
      - APIConnectionError / APIStatusError with a 5xx status: temporary
        server-side trouble, exponential backoff (same shape as Gemini's
        503 handling in llm_proposer_gemini.py).
      - RateLimitError (429): waits (Retry-After header if given,
        otherwise _RATE_LIMIT_RETRY_SECONDS) and retries up to
        _MAX_RATE_LIMIT_ATTEMPTS times.
      - APIStatusError 400 with code json_validate_failed (see
        _is_json_validate_failure): retries the SAME model up to
        _MAX_JSON_VALIDATE_ATTEMPTS times with a short backoff - this is a
        nondeterministic generation failure (the model produced invalid
        JSON this one time), not a fixed request problem, so trying again
        has a real chance of succeeding.

    Any other error (bad key -> AuthenticationError, a genuinely malformed
    request, or any other non-5xx APIStatusError) raises immediately -
    these aren't transient, retrying won't help.
    """
    last_error = None
    server_error_attempt = 0
    rate_limit_attempt = 0
    json_validate_attempt = 0
    while True:
        try:
            return client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
            )
        except RateLimitError as e:
            last_error = e
            rate_limit_attempt += 1
            if rate_limit_attempt >= _MAX_RATE_LIMIT_ATTEMPTS:
                raise
            wait_s = _retry_after_seconds(e, _RATE_LIMIT_RETRY_SECONDS)
            print(f"  [groq:{model}] rate limited (429) - waiting {wait_s:.0f}s "
                  f"before retry {rate_limit_attempt}/{_MAX_RATE_LIMIT_ATTEMPTS}...")
            time.sleep(wait_s)
        except APIConnectionError as e:
            last_error = e
            server_error_attempt += 1
            if server_error_attempt >= max_attempts:
                raise
            backoff = _BASE_BACKOFF_SECONDS * (2 ** (server_error_attempt - 1))
            print(f"  [groq:{model}] connection error - waiting {backoff:.0f}s "
                  f"before retry {server_error_attempt}/{max_attempts}...")
            time.sleep(backoff + random.uniform(0, 1))
        except APIStatusError as e:
            if e.status_code < 500:
                if _is_json_validate_failure(e):
                    last_error = e
                    json_validate_attempt += 1
                    if json_validate_attempt >= _MAX_JSON_VALIDATE_ATTEMPTS:
                        raise
                    print(f"  [groq:{model}] model returned invalid JSON - retrying "
                          f"{json_validate_attempt}/{_MAX_JSON_VALIDATE_ATTEMPTS}...")
                    time.sleep(_BASE_BACKOFF_SECONDS + random.uniform(0, 1))
                    continue
                raise  # a non-5xx 4xx (bad key, bad request) is never transient
            last_error = e
            server_error_attempt += 1
            if server_error_attempt >= max_attempts:
                raise
            backoff = _BASE_BACKOFF_SECONDS * (2 ** (server_error_attempt - 1))
            print(f"  [groq:{model}] server error ({e.status_code}) - waiting {backoff:.0f}s "
                  f"before retry {server_error_attempt}/{max_attempts}...")
            time.sleep(backoff + random.uniform(0, 1))


def _is_worth_fallback(e: Exception) -> bool:
    """
    True for errors where trying a DIFFERENT model could plausibly help:
    a 5xx (server trouble), a rate limit (this model's quota, not
    necessarily another's), a connection error, a 404 model_not_found
    (this exact model name isn't available/enabled on this key - the
    textbook case where switching models is the entire fix, discovered
    for real: GROQ_MODEL's original default, llama-3.3-70b-versatile, 404'd
    as model_not_found on a real account despite being publicly documented
    as a production model), OR a json_validate_failed that persisted
    through _call_model_with_retry's own same-model retry budget (see
    _is_json_validate_failure and _MAX_JSON_VALIDATE_ATTEMPTS) - at that
    point it's stopped looking like a one-off generation fluke and started
    looking like this specific model genuinely struggling with this
    prompt/schema, which is exactly the gpt-oss structured-output issue
    documented in this file's module docstring; a different model
    (particularly a different model FAMILY, e.g. Llama instead of
    gpt-oss) is worth trying.

    False for errors no model swap can fix: a bad API key
    (AuthenticationError, 401), a malformed request (BadRequestError, 400
    - other than the two 400 cases above), or anything else genuinely
    non-transient.
    """
    if isinstance(e, (RateLimitError, APIConnectionError)):
        return True
    if isinstance(e, APIStatusError):
        return e.status_code >= 500 or e.status_code == 404 or _is_json_validate_failure(e)
    return False


def _call_with_retry(user_prompt: str, system_prompt: str):
    """
    Tries GROQ_MODEL first with its full retry budget, then falls back to
    each model in GROQ_FALLBACK_MODELS (smaller retry budget each) on any
    error _is_worth_fallback() flags as plausibly model-specific -
    mirroring llm_proposer_gemini.py's _call_with_retry, and for the same
    underlying reason: a problem with one specific model (unavailable,
    rate-limited, wrong name) doesn't mean a different model is in the
    same boat.
    """
    client = _get_client()
    try:
        return _call_model_with_retry(client, GROQ_MODEL, user_prompt, system_prompt, _MAX_ATTEMPTS)
    except (RateLimitError, APIConnectionError, APIStatusError) as primary_error:
        if not _is_worth_fallback(primary_error):
            raise  # a bad key or malformed request - no model swap fixes this

        if not GROQ_FALLBACK_MODELS:
            raise

        print(f"'{GROQ_MODEL}' is unavailable ({type(primary_error).__name__}) - trying fallback model(s): {', '.join(GROQ_FALLBACK_MODELS)}")
        last_error = primary_error
        for fallback_model in GROQ_FALLBACK_MODELS:
            try:
                print(f"Trying fallback model '{fallback_model}'...")
                return _call_model_with_retry(client, fallback_model, user_prompt, system_prompt, _FALLBACK_MAX_ATTEMPTS)
            except (RateLimitError, APIConnectionError, APIStatusError) as e:
                if not _is_worth_fallback(e):
                    raise
                last_error = e
                continue
        raise last_error


# Groq's free tier caps tokens-per-minute PER REQUEST, not just per
# minute-window - a real run hit this directly: 160 nodes from one post in
# a single request came to ~21,000 estimated tokens against
# openai/gpt-oss-20b's free-tier TPM limit of 8,000, and the call was
# rejected outright (413) rather than queued or throttled. Unlike a 429
# (retryable after a wait), a 413 on a request that's simply too big will
# NEVER succeed no matter how many times or how long you retry the exact
# same request - the only fix is to send less at once. So
# propose_edits_for_nodes_batch below splits a large node list into
# several smaller Groq requests automatically, unlike
# llm_proposer_gemini.py's version (Gemini's higher free-tier token
# ceiling meant this was never needed there).
#
# Overridable via env var if a different model's TPM limit needs a
# different budget - below the observed 8,000/minute cap, leaving headroom
# for the system prompt, the model's own response tokens (also counted
# against TPM), and _estimate_tokens's char-based estimate being
# approximate, not exact.
#
# 4000, not 5500: a real run with a dense batch (candidate titles/anchor
# text heavy on quotes and punctuation) measured 8,254 ACTUAL tokens
# against an estimated 5,500 - _estimate_tokens's char/3 approximation
# undercounted by ~50% for that batch, and the resulting 8,254 > 8,000
# TPM cap came back as a hard, non-retryable 413 that crashed the whole
# run (costing you every batch's progress up to that point, not just the
# one oversized batch - the single biggest real "speed" loss observed in
# practice, worse than any amount of legitimate retry waiting). 4000
# leaves enough headroom that even a ~50% underestimate on a dense batch
# still lands under 8,000, at the cost of slightly smaller batches (a few
# more requests) than 5500 would produce - a trade worth making since a
# crash forces a full restart from batch 1, while a few extra requests
# just take a bit longer.
_MAX_PROMPT_TOKENS_PER_REQUEST = int(os.environ.get("GROQ_MAX_PROMPT_TOKENS_PER_REQUEST", "4000"))


def _estimate_tokens(text: str) -> int:
    """
    Cheap, deliberately PESSIMISTIC token estimate (no tokenizer dependency
    needed) - dividing by 3 rather than the more typical ~4 chars/token for
    plain English prose, because this prompt is dense with quoted strings,
    punctuation, and JSON-shaped instruction text (see _SCHEMA_INSTRUCTIONS),
    which tokenizes less efficiently than prose. Overestimating means
    smaller, safer batches; underestimating is what caused the original
    413 this function exists to prevent.
    """
    return len(text) // 3


def _split_into_batches(
    nodes_and_candidates: List[Tuple[LinkableNode, List[Candidate]]],
    all_nodes_in_order: Optional[List[LinkableNode]],
) -> List[List[Tuple[LinkableNode, List[Candidate]]]]:
    """
    Greedily fills each batch up to _MAX_PROMPT_TOKENS_PER_REQUEST
    (estimated), starting a new batch once the next node would push it
    over. Every batch still gets the FULL candidate list (each Groq call
    is stateless - there's no way to send the candidate list "once" across
    multiple requests), so this trades some repeated overhead for staying
    under the per-request token ceiling. A single node whose own CONTEXT +
    TEXT already exceeds the budget on its own still gets sent alone
    rather than dropped - better to attempt a big node and let Groq's own
    error surface if it's genuinely too large, than to silently skip real
    content.
    """
    batches: List[List[Tuple[LinkableNode, List[Candidate]]]] = []
    current: List[Tuple[LinkableNode, List[Candidate]]] = []
    for item in nodes_and_candidates:
        candidate_batch = current + [item]
        estimated = _estimate_tokens(
            build_batch_user_prompt(candidate_batch, all_nodes_in_order=all_nodes_in_order)
        )
        if estimated > _MAX_PROMPT_TOKENS_PER_REQUEST and current:
            batches.append(current)
            current = [item]
        else:
            current = candidate_batch
    if current:
        batches.append(current)
    return batches


def _call_groq_for_batch(batch: List[Tuple[LinkableNode, List[Candidate]]], all_nodes_in_order):
    """One real Groq call for one already-sized-to-fit batch of nodes."""
    user_prompt = build_batch_user_prompt(batch, all_nodes_in_order=all_nodes_in_order)
    response = _call_with_retry(user_prompt, _GROQ_SYSTEM_PROMPT)

    raw_json = response.choices[0].message.content
    parsed = json.loads(raw_json)
    # The prompt asks for {"proposals": [...]}; be a little defensive in
    # case a model ever returns a bare array despite the instructions.
    items = parsed["proposals"] if isinstance(parsed, dict) else parsed
    # Re-validate every item against the REAL LinkProposal schema - same
    # enforcement point as llm_proposer_gemini.py: a malformed entry raises
    # here rather than silently reaching validator.py.
    proposals = [LinkProposal.model_validate(item) for item in items]
    return proposals, user_prompt, raw_json


def propose_edits_for_nodes_batch(
    nodes_and_candidates: List[Tuple[LinkableNode, List[Candidate]]],
    all_nodes_in_order: Optional[List[LinkableNode]] = None,
    return_debug: bool = False,
):
    """
    Same call shape and same return type as
    llm_proposer_gemini.propose_edits_for_nodes_batch - a drop-in swap for
    pipeline.py (just import this module's version instead): pipeline.py
    still calls this ONCE with every eligible node in the post, exactly as
    before. The difference is entirely internal: if that would make a
    single Groq request too large (see _MAX_PROMPT_TOKENS_PER_REQUEST's
    comment), it's transparently split into multiple smaller Groq calls
    and the results are merged - pipeline.py never needs to know.

    CACHED PER NODE (see llm_proposal_cache.py) - same mechanism as
    llm_proposer_minimax.py: a node whose exact question (this model, this
    text, this exact candidate list) has already been answered is served
    from disk with zero Groq calls, which matters a lot more here than for
    MiniMax given Groq's free-tier daily quota is the thing actually
    running out.

    return_debug=True: for a single batch, returns (proposals, user_prompt,
    raw_json) exactly as before. If the node list actually got split into
    multiple Groq requests, user_prompt/raw_json instead contain ALL
    batches' prompts/responses concatenated with a separator - this only
    changes shape when chunking actually happened, which no existing
    caller currently exercises with more nodes than fit in one request.
    """
    nodes_and_candidates = [(n, c) for n, c in nodes_and_candidates if c]
    if not nodes_and_candidates:
        return ([], None, None) if return_debug else []

    all_proposals: List[LinkProposal] = []
    to_fetch: List[Tuple[LinkableNode, List[Candidate]]] = []
    cache_hits = 0

    for node, cands in nodes_and_candidates:
        key = llm_proposal_cache.cache_key(GROQ_MODEL, node, cands)
        cached = llm_proposal_cache.get_cached(key)
        if cached is not None:
            all_proposals.extend(cached)
            cache_hits += 1
        else:
            to_fetch.append((node, cands))

    if cache_hits:
        print(f"{cache_hits} node(s) already answered by {GROQ_MODEL} for this exact "
              f"candidate list - served from cache, 0 API calls.")

    if not to_fetch:
        return (all_proposals, None, None) if return_debug else all_proposals

    batches = _split_into_batches(to_fetch, all_nodes_in_order)

    if len(batches) > 1:
        print(
            f"{len(to_fetch)} node(s) would exceed Groq's per-request token "
            f"budget in one call - splitting into {len(batches)} smaller requests..."
        )

    all_prompts: List[str] = []
    all_raw_jsons: List[str] = []
    for i, batch in enumerate(batches, start=1):
        label = f"batch {i}/{len(batches)}" if len(batches) > 1 else "single request"
        print(f"Calling Groq ({GROQ_MODEL}) with {len(batch)} node(s) - {label} - please wait...")
        proposals, user_prompt, raw_json = _call_groq_for_batch(batch, all_nodes_in_order)
        print(f"Groq responded ({label}).")
        all_prompts.append(user_prompt)
        all_raw_jsons.append(raw_json)

        for node, cands in batch:
            node_proposals = [p for p in proposals if p.node_id == node.node_id]
            key = llm_proposal_cache.cache_key(GROQ_MODEL, node, cands)
            llm_proposal_cache.store(key, node_proposals)
            all_proposals.extend(node_proposals)

    if return_debug:
        separator = "\n\n--- NEXT BATCH ---\n\n"
        return all_proposals, separator.join(all_prompts), separator.join(all_raw_jsons)
    return all_proposals