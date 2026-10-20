"""
llm_proposer_minimax.py
=========================
A third proposer, same pattern as llm_proposer_groq.py, wired to MiniMax's
API instead of Groq's or Gemini's - a drop-in swap for pipeline.py (same
propose_edits_for_nodes_batch call shape and return type).

WHY THIS EXISTS: Groq's free tier shares one quota pool per model across
EVERYTHING using that model - this project's page_summarizer.py and the
actual interlinking proposal calls both hit the same GROQ_MODEL, so they
compound and exhaust the daily cap fast (observed directly: a real run hit
a ~1700-second Retry-After wait mid-run). MiniMax is a PAID API with no
free-tier daily cap to exhaust - the tradeoff is real (small) per-call
cost instead of being rate-limited into a half-hour wait.

MiniMax's chat completions API is OpenAI-compatible (same request/response
shape as openai's own SDK), so this uses the `openai` package pointed at
MiniMax's base_url instead of a MiniMax-specific SDK - one less dependency
to add, and the exact same exception types (RateLimitError,
APIConnectionError, APIStatusError) that llm_proposer_groq.py already
knows how to retry against.

WHAT'S SHARED vs. WHAT'S NEW (same split as llm_proposer_groq.py):
  - BATCH_SYSTEM_PROMPT and build_batch_user_prompt come from
    llm_proposer_gemini.py, unchanged - there's nothing provider-specific
    in the prompt text itself.
  - _SCHEMA_INSTRUCTIONS (the exact JSON shape spelled out in the system
    prompt) is imported from llm_proposer_groq.py rather than duplicated -
    it's provider-agnostic instruction text, not Groq-specific, and
    keeping one copy means a future schema tweak doesn't need to be made
    twice.
  - The client, retry/fallback logic, and the actual API call are new,
    using the `openai` package against MiniMax's endpoint.

STRUCTURED OUTPUT: MiniMax's docs don't clearly document a response_format
parameter the way Groq's do. This tries response_format={"type":
"json_object"} first (harmless if MiniMax ignores it, since the system
prompt already spells out the exact required shape); if MiniMax rejects
the parameter itself as unrecognized (a 400), it retries the SAME request
once without response_format, relying purely on the prompt instructions.
Every response is still re-validated against the real LinkProposal pydantic
schema (models.py) after parsing, same enforcement point as every other
proposer - a malformed entry raises here, not downstream.

TOKEN BUDGET: unlike Groq's free tier (hard 8,000 TPM cap that forced
splitting large posts into many small requests - see
_MAX_PROMPT_TOKENS_PER_REQUEST's comment in llm_proposer_groq.py), MiniMax
is a paid API with no equivalent documented per-request ceiling anywhere
near that small. MINIMAX_MAX_PROMPT_TOKENS_PER_REQUEST defaults to 100,000
here mainly as a sane ceiling against one single gigantic request, not
because MiniMax is expected to reject anything smaller - in practice this
means most posts fit in ONE request instead of Groq's many small ones,
which also means the ~21-page candidate list (repeated in full in every
request, since each call is stateless) gets sent far fewer times - a real
cost saving on top of avoiding Groq's rate limits.

Requires: pip install openai
Requires: the MINIMAX_API_KEY environment variable (get one from your
MiniMax account/console) - NOT hardcoded here.

Run (after pipeline.py's import is switched to this module):
    export MINIMAX_API_KEY=your-key-here
    python3 run_live_demo.py 12 --report demo_report_minimax.html
"""

from __future__ import annotations
import json
import os
import random
import re
import time
from typing import List, Optional, Tuple

from openai import (
    OpenAI,
    APIConnectionError,
    APIStatusError,
    RateLimitError,
)

from llm_proposer_gemini import BATCH_SYSTEM_PROMPT, build_batch_user_prompt
from llm_proposer_groq import _SCHEMA_INSTRUCTIONS
from models import Candidate, LinkableNode, LinkProposal
import llm_proposal_cache

MINIMAX_BASE_URL = "https://api.minimax.io/v1"

# M2.7, not the newer M3.1-Flash-Preview: M2.7 is the cheapest paid tier
# ($0.30/1M input, $1.20/1M output as of this writing) and plenty capable
# for this task (picking from a short candidate list, not open-ended
# reasoning) - override with `export MINIMAX_MODEL=...` if a different
# model is preferred.
MINIMAX_MODEL = os.environ.get("MINIMAX_MODEL", "MiniMax-M2.7")

# Anchor-style rules added after scoring runs against a real editor's links
# (score_against_gold.py): long invented anchors and edits to links that
# don't exist were the main failure modes. MiniMax is now only a fallback
# for paragraphs where Jev is very sure about a page but no term matched.
ANCHOR_STYLE_RULES = """

ANCHOR STYLE (strict - these override anything above):
  - An anchor is 1-4 words: a noun phrase naming the concept the target page
    explains, copied exactly from the node's text. Never link a whole clause,
    a verb phrase, or a sentence fragment.
  - Use INJECTION when a 1-4 word phrase in the node clearly names the target
    page's concept (e.g. "content decay" for a content-decay guide).
  - REWORDING: if the node talks about the target's concept but only in loose
    words (e.g. "pages losing traction" for a content-decay guide), use
    GENERATED_INJECTION: existing_plain_text = that exact phrase from the node
    (at most 6 words), generated_text = a 2-4 word rewording that names the
    concept the way the target page does (e.g. "decaying content pages").
    The sentence must keep its meaning, read naturally and stay grammatical
    with the new words; keep the original capitalisation style. An editor
    reviews every rewording before it is published.
  - Use STRING_REPLACE / URL_REPLACE / URL_STRING_REPLACE / GENERATED_REPLACE
    ONLY when that node's EXISTING LINKS list is non-empty, and only for a
    link that appears in it exactly. Never invent an existing link.
  - If the node doesn't genuinely talk about what the target page is about,
    propose nothing for that node.
"""
_MINIMAX_SYSTEM_PROMPT = BATCH_SYSTEM_PROMPT + _SCHEMA_INSTRUCTIONS + ANCHOR_STYLE_RULES
# Bump when the prompt changes so cached proposals from an older prompt are
# not reused (llm_proposal_cache keys on this, not on the prompt text).
_PROMPT_VERSION = "anchor-style-v2-rewording"

_MAX_ATTEMPTS = 5
_BASE_BACKOFF_SECONDS = 3
_MAX_RATE_LIMIT_ATTEMPTS = 3
_RATE_LIMIT_RETRY_SECONDS = 20

# Originally 100,000, then lowered to 12,000 after a real run proved the
# actual bottleneck is the OUTPUT side, not input: sending all 148 of a
# real post's nodes in ONE request asks the model to produce ~148 proposal
# objects' worth of JSON in a single response, and that response came back
# with EMPTY content - the model either hit its own output-token ceiling
# mid-generation (most likely, since MiniMax-M2.7 can spend a chunk of its
# budget on internal reasoning before ever emitting the visible answer) or
# otherwise failed to complete the full structured object.
#
# RAISED to 20,000 (2026-10): at 12,000, a real post was splitting into
# 4-8 separate batches - meaning cross-node context (see
# llm_proposer_gemini.py's CROSS-NODE RULE, added the same day) couldn't
# help when two nodes competing for the same target landed in DIFFERENT
# batches, since each batch is a stateless, independent call. Fewer,
# larger batches mean more node-pairs actually get compared by the model
# in the same request. This is raised together with _MAX_OUTPUT_TOKENS
# below (not in isolation) specifically to avoid reintroducing the
# empty-content failure this comment used to describe - if you see that
# error again, lower this back down first, since it directly controls how
# much the model has to produce per response. Override with
# `export MINIMAX_MAX_PROMPT_TOKENS_PER_REQUEST=...` either direction.
_MAX_PROMPT_TOKENS_PER_REQUEST = int(
    os.environ.get("MINIMAX_MAX_PROMPT_TOKENS_PER_REQUEST", "20000")
)

# Explicit output-token ceiling for the completion itself, separate from
# the INPUT budget above. Previously left unset, which meant relying on
# MiniMax's own default - whatever that default is, it wasn't enough to
# finish a 148-node response (see this file's empty-content handling in
# _call_minimax_for_batch).
#
# Raised 8,000 -> 16,000 after a second real failure: MiniMax-M2.7 is a
# REASONING model that emits its chain-of-thought as ordinary visible
# content (wrapped in <think>...</think>) before the real JSON answer - so
# the output budget has to cover the reasoning text PLUS the actual
# proposals, not just the proposals alone. A 33-node batch's reasoning
# alone was long enough that the combined response (reasoning + JSON)
# needed more than 8,000 tokens to complete; the symptom wasn't empty
# content that time; it was a response that LOOKED present but was really
# just unfinished/malformed because either the reasoning or the JSON got
# cut off mid-stream.
#
# RAISED AGAIN 16,000 -> 28,000 (2026-10), to match
# _MAX_PROMPT_TOKENS_PER_REQUEST going 12,000 -> 20,000 above - a bigger
# batch means more nodes' worth of both reasoning and JSON to fit in one
# response, so the output ceiling has to grow roughly in step with the
# input one, not stay fixed while input grows. If you see the empty-
# content or cut-off-<think> error again after this change, that's the
# signal this pairing still isn't generous enough for your real post
# sizes - lower MINIMAX_MAX_PROMPT_TOKENS_PER_REQUEST first (smaller
# batches = shorter reasoning + shorter answers), since the actual limit
# that matters here is MiniMax's own account-level output cap, not a
# number this file can know in advance. Override with
# `export MINIMAX_MAX_OUTPUT_TOKENS=...` either direction.
_MAX_OUTPUT_TOKENS = int(os.environ.get("MINIMAX_MAX_OUTPUT_TOKENS", "28000"))

_client: Optional[OpenAI] = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.environ.get("MINIMAX_API_KEY")
        if not api_key:
            raise RuntimeError(
                "MINIMAX_API_KEY is not set. Export it first:\n"
                "  export MINIMAX_API_KEY=your-key-here"
            )
        _client = OpenAI(api_key=api_key, base_url=MINIMAX_BASE_URL, timeout=120.0)
    return _client


def _retry_after_seconds(e: RateLimitError, default: float) -> float:
    try:
        header_value = e.response.headers.get("retry-after")
        if header_value is not None:
            return float(header_value)
    except Exception:
        pass
    return default


def _call_with_retry(user_prompt: str, system_prompt: str):
    """
    Retries against MiniMax's transient failure modes, same shape as
    llm_proposer_groq.py's version (rate limit -> wait and retry; 5xx ->
    exponential backoff; anything else -> raise immediately, since a bad
    key or malformed request will never succeed no matter how many times
    it's retried).

    Tries WITH response_format={"type": "json_object"} first; if MiniMax
    itself rejects that specific parameter as unrecognized (visible as a
    400 whose message complains about the parameter, not the prompt
    content), retries once without it - the system prompt's own
    _SCHEMA_INSTRUCTIONS are the real enforcement either way.
    """
    client = _get_client()
    use_json_object_mode = True
    last_error = None
    server_error_attempt = 0
    rate_limit_attempt = 0

    while True:
        try:
            kwargs = dict(
                model=MINIMAX_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=_MAX_OUTPUT_TOKENS,
            )
            if use_json_object_mode:
                kwargs["response_format"] = {"type": "json_object"}
            return client.chat.completions.create(**kwargs)
        except RateLimitError as e:
            last_error = e
            rate_limit_attempt += 1
            if rate_limit_attempt >= _MAX_RATE_LIMIT_ATTEMPTS:
                raise
            wait_s = _retry_after_seconds(e, _RATE_LIMIT_RETRY_SECONDS)
            print(f"  [minimax:{MINIMAX_MODEL}] rate limited (429) - waiting {wait_s:.0f}s "
                  f"before retry {rate_limit_attempt}/{_MAX_RATE_LIMIT_ATTEMPTS}...")
            time.sleep(wait_s)
        except APIConnectionError as e:
            last_error = e
            server_error_attempt += 1
            if server_error_attempt >= _MAX_ATTEMPTS:
                raise
            backoff = _BASE_BACKOFF_SECONDS * (2 ** (server_error_attempt - 1))
            print(f"  [minimax:{MINIMAX_MODEL}] connection error - waiting {backoff:.0f}s "
                  f"before retry {server_error_attempt}/{_MAX_ATTEMPTS}...")
            time.sleep(backoff + random.uniform(0, 1))
        except APIStatusError as e:
            if e.status_code < 500:
                if use_json_object_mode and e.status_code == 400:
                    # Could be MiniMax rejecting response_format itself, or
                    # a genuinely bad request - either way, dropping
                    # response_format and relying on the prompt's own
                    # schema instructions is a safe, cheap thing to try
                    # exactly once before giving up for real.
                    print(f"  [minimax:{MINIMAX_MODEL}] request with response_format=json_object "
                          f"was rejected (400) - retrying once without it...")
                    use_json_object_mode = False
                    continue
                raise  # a non-5xx 4xx is never transient
            last_error = e
            server_error_attempt += 1
            if server_error_attempt >= _MAX_ATTEMPTS:
                raise
            backoff = _BASE_BACKOFF_SECONDS * (2 ** (server_error_attempt - 1))
            print(f"  [minimax:{MINIMAX_MODEL}] server error ({e.status_code}) - waiting {backoff:.0f}s "
                  f"before retry {server_error_attempt}/{_MAX_ATTEMPTS}...")
            time.sleep(backoff + random.uniform(0, 1))


def _estimate_tokens(text: str) -> int:
    """Same deliberately pessimistic char/3 estimate as llm_proposer_groq.py."""
    return len(text) // 3


def _split_into_batches(
    nodes_and_candidates: List[Tuple[LinkableNode, List[Candidate]]],
    all_nodes_in_order: Optional[List[LinkableNode]],
) -> List[List[Tuple[LinkableNode, List[Candidate]]]]:
    """Same greedy-fill splitting logic as llm_proposer_groq.py, against
    this file's own (much larger) _MAX_PROMPT_TOKENS_PER_REQUEST - in
    practice this means most posts fit in a single batch here."""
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


def _call_minimax_for_batch(batch: List[Tuple[LinkableNode, List[Candidate]]], all_nodes_in_order):
    """One real MiniMax call for one already-sized-to-fit batch of nodes."""
    user_prompt = build_batch_user_prompt(batch, all_nodes_in_order=all_nodes_in_order)
    response = _call_with_retry(user_prompt, _MINIMAX_SYSTEM_PROMPT)

    choice = response.choices[0]
    raw_json = choice.message.content

    # A real failure seen in practice: a too-large batch (148 nodes in one
    # request) came back with EMPTY content - the model either ran out of
    # output tokens mid-generation or spent its whole budget on internal
    # reasoning before ever emitting the visible answer. json.loads("")
    # on its own just raises an opaque "Expecting value: line 1 column 1"
    # - unhelpful for figuring out WHY. Surface the actual cause (the
    # finish_reason the API itself reported) instead, so this points
    # straight at "batch too big, lower MINIMAX_MAX_PROMPT_TOKENS_PER_REQUEST
    # and/or raise MINIMAX_MAX_OUTPUT_TOKENS" rather than looking like a
    # generic JSON bug.
    if not raw_json or not raw_json.strip():
        finish_reason = getattr(choice, "finish_reason", "unknown")
        raise RuntimeError(
            f"MiniMax returned EMPTY content for a {len(batch)}-node batch "
            f"(finish_reason={finish_reason!r}). This almost always means the "
            f"batch was too large for the model to finish its JSON response "
            f"within the output-token budget (max_tokens={_MAX_OUTPUT_TOKENS}). "
            f"Fix: lower MINIMAX_MAX_PROMPT_TOKENS_PER_REQUEST (currently "
            f"{_MAX_PROMPT_TOKENS_PER_REQUEST}) so fewer nodes go into each "
            f"request, and/or raise MINIMAX_MAX_OUTPUT_TOKENS (currently "
            f"{_MAX_OUTPUT_TOKENS})."
        )

    # A third real failure mode: content is non-empty and STARTS with
    # <think> but never reaches a closing </think> - the model spent its
    # ENTIRE output budget on reasoning and got cut off before emitting
    # any real answer at all (distinct from the empty-content case above,
    # and from a clean <think>...</think>+answer response that
    # _extract_json_object() already handles by stripping the whole
    # block). Worth catching explicitly and naming it, rather than letting
    # it fall through to a confusing "no '{' found" or JSON parse error
    # further down - the actual fix (shrink the batch and/or raise the
    # output cap further) is the same as the empty-content case, but the
    # CAUSE (reasoning-only, never got to the answer) is different enough
    # to be worth saying plainly.
    if raw_json.lstrip().startswith("<think>") and "</think>" not in raw_json:
        finish_reason = getattr(choice, "finish_reason", "unknown")
        raise RuntimeError(
            f"MiniMax's response for a {len(batch)}-node batch was cut off while "
            f"still inside its own <think> reasoning block (finish_reason="
            f"{finish_reason!r}) - it never reached the actual JSON answer. "
            f"The reasoning alone used the whole output budget "
            f"(max_tokens={_MAX_OUTPUT_TOKENS}). Fix: lower "
            f"MINIMAX_MAX_PROMPT_TOKENS_PER_REQUEST (currently "
            f"{_MAX_PROMPT_TOKENS_PER_REQUEST}) for shorter batches/shorter "
            f"reasoning, and/or raise MINIMAX_MAX_OUTPUT_TOKENS further."
        )

    try:
        parsed = json.loads(_extract_json_object(raw_json))
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"MiniMax's response for a {len(batch)}-node batch was not parseable JSON "
            f"even after stripping markdown fences/preamble. First 300 chars of what "
            f"it actually returned:\n{raw_json[:300]!r}\n"
            f"(Original error: {e})"
        ) from e
    items = parsed["proposals"] if isinstance(parsed, dict) else parsed
    proposals = [LinkProposal.model_validate(item) for item in items]
    return proposals, user_prompt, raw_json


def _extract_json_object(text: str) -> str:
    """
    MiniMax (like most chat models) sometimes ignores "output ONLY the
    JSON object, no markdown fences" and wraps its answer in ```json ...
    ``` anyway, or adds a stray sentence before/after it - a real failure
    seen in practice: content was non-empty (so the empty-content check
    above didn't catch it) but json.loads() still failed with "Expecting
    value: line 1 column 1", because the very first character wasn't '{'.
    Rather than trust the model's formatting, find the first '{' and the
    LAST '}' in the response and parse only that slice - robust to
    surrounding fences/commentary either side, while still failing loudly
    (via the caller's try/except) if there's no JSON object in there at
    all.

    SECOND real failure seen in practice, fixed here too: MiniMax-M2.7
    (a reasoning model) sometimes emits its internal chain-of-thought as
    ordinary visible content, wrapped in <think>...</think>, BEFORE the
    real answer - e.g. "<think>\nLet me analyze each node...". That
    reasoning text can itself contain stray '{'/'}' characters (the model
    musing about the JSON shape, or quoting a candidate's data), so the
    naive first-'{'/last-'}' approach above can grab a brace pair that's
    actually INSIDE the reasoning, not the real answer - producing a
    slice that LOOKS like JSON but isn't (hence "Expecting property name
    enclosed in double quotes" rather than a clean parse). Strip any
    <think>...</think> block FIRST, so the brace search only ever looks
    at text after the model's reasoning, where the real answer lives.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return text  # let json.loads raise its own error on this as-is
    return text[start : end + 1]


def propose_edits_for_nodes_batch(
    nodes_and_candidates: List[Tuple[LinkableNode, List[Candidate]]],
    all_nodes_in_order: Optional[List[LinkableNode]] = None,
    return_debug: bool = False,
):
    """
    Same call shape and return type as llm_proposer_groq.py's version - a
    drop-in swap for pipeline.py (just import this module's version
    instead).

    CACHED PER NODE (see llm_proposal_cache.py): before calling MiniMax at
    all, every node is checked against the disk-persistent proposal cache,
    keyed by (model name, node text + existing links, exact candidate
    list). A node whose exact question has already been answered by this
    exact model is served from the cache with ZERO API calls - only
    genuinely new/changed nodes get batched and actually sent. This is
    what makes re-running the same post against the same candidate pool
    (e.g. re-testing after a crash, or comparing against a DIFFERENT
    node's or post's results) cheap after the first real pass, without
    ever serving a stale answer: a changed node, a changed candidate list,
    or a different model name is a guaranteed cache miss, same correctness
    principle as page_summarizer.py's content-hash cache.
    """
    nodes_and_candidates = [(n, c) for n, c in nodes_and_candidates if c]
    if not nodes_and_candidates:
        return ([], None, None) if return_debug else []

    all_proposals: List[LinkProposal] = []
    to_fetch: List[Tuple[LinkableNode, List[Candidate]]] = []
    cache_hits = 0

    for node, cands in nodes_and_candidates:
        key = llm_proposal_cache.cache_key(f"{MINIMAX_MODEL}|{_PROMPT_VERSION}", node, cands)
        cached = llm_proposal_cache.get_cached(key)
        if cached is not None:
            all_proposals.extend(cached)
            cache_hits += 1
        else:
            to_fetch.append((node, cands))

    if cache_hits:
        print(f"{cache_hits} node(s) already answered by {MINIMAX_MODEL} for this exact "
              f"candidate list - served from cache, 0 API calls.")

    if not to_fetch:
        return (all_proposals, None, None) if return_debug else all_proposals

    batches = _split_into_batches(to_fetch, all_nodes_in_order)

    if len(batches) > 1:
        print(
            f"{len(to_fetch)} node(s) would exceed MiniMax's per-request token "
            f"budget in one call - splitting into {len(batches)} smaller requests..."
        )

    all_prompts: List[str] = []
    all_raw_jsons: List[str] = []
    for i, batch in enumerate(batches, start=1):
        label = f"batch {i}/{len(batches)}" if len(batches) > 1 else "single request"
        print(f"Calling MiniMax ({MINIMAX_MODEL}) with {len(batch)} node(s) - {label} - please wait...")
        proposals, user_prompt, raw_json = _call_minimax_for_batch(batch, all_nodes_in_order)
        print(f"MiniMax responded ({label}).")
        all_prompts.append(user_prompt)
        all_raw_jsons.append(raw_json)

        # Split this batch's combined response back out per-node and cache
        # each node's own slice separately (including an empty list, if the
        # model proposed nothing for that node - a real, cacheable answer,
        # not "not yet asked") - so a future run can reuse exactly this
        # node's result even if it ends up batched differently next time.
        for node, cands in batch:
            node_proposals = [p for p in proposals if p.node_id == node.node_id]
            key = llm_proposal_cache.cache_key(f"{MINIMAX_MODEL}|{_PROMPT_VERSION}", node, cands)
            llm_proposal_cache.store(key, node_proposals)
            all_proposals.extend(node_proposals)

    if return_debug:
        combined_prompt = "\n\n---BATCH---\n\n".join(all_prompts)
        combined_raw = "\n\n---BATCH---\n\n".join(all_raw_jsons)
        return all_proposals, combined_prompt, combined_raw
    return all_proposals