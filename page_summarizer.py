"""
page_summarizer.py
====================
Upgrade to Candidate.excerpt (models.py): instead of WordPress's own
auto-excerpt (a blunt ~55-word truncation, mid-sentence if it has to -
see wp_client.py's _plain_excerpt), generate a real, purpose-written
1-2 sentence summary of what a page CURRENTLY covers, using an LLM - then
CACHE it, so this only ever costs a real API call the first time a page is
seen, or again later if that page's own content actually changes.

WHY CACHING IS THE WHOLE POINT, NOT AN OPTIMIZATION BOLTED ON AFTER:
candidates.py's get_all_candidates() re-fetches and re-scores EVERY page in
the site's candidate pool on EVERY SINGLE post refresh (see its docstring -
it's called once per refresh_internal_links(post_id) call, and there could
be many such calls across a real content-refresh run over a whole site).
Without caching, "summarize every candidate page" would mean re-summarizing
the same, unchanged page over and over - once per OTHER post being
refreshed - which is both wasteful (Gemini calls cost money and time) and
actively counter to the whole reason this file exists: we're trying to
catch STALE content, and a fresh LLM call every time doesn't need to
happen unless the content underneath has actually moved.

THE CACHE KEY IS A CONTENT HASH, NOT A TIMESTAMP: we hash the page's own
plain-text content and store {content_hash, summary} per post_id. On the
next lookup, if the hash still matches, the cached summary is still
provably accurate (the content hasn't changed a single character) - reuse
it, zero API calls. If the hash differs, the page was edited since we last
summarized it, so the cache entry is stale by definition - regenerate it.
This is a strictly stronger, self-invalidating cache than "cache for N
hours" would be: it never serves a stale summary past the ONE next check
(cheap, local, no API call), and never wastes a call regenerating an
unchanged page's summary just because time passed.

FAILS SAFE, ON PURPOSE: this is an enhancement layered on top of a feature
that already works (WordPress's own excerpt). If the LLM call fails for
any reason (no GEMINI_API_KEY set, network trouble, quota) or GEMINI_API_KEY
was never configured for this environment, get_or_generate_summary() falls
straight back to wp_fallback_excerpt (WordPress's own excerpt) instead of
raising - it must never be able to break a pipeline run just because an
optional quality upgrade couldn't run right now. A failed attempt is never
cached as if it were a real summary, precisely so the NEXT run (once the
key/network issue is fixed) tries again for real instead of being stuck
serving the fallback forever.

CACHE STORAGE: a local JSON file (page_summary_cache.json), same pattern
as local_wp_server.py's wp_live_state.json - fine for this prototype's
scale. In a real deployment this would more naturally live as WordPress
post meta (so it travels with the post, survives across environments, and
is visible/editable by a human in the WP admin) or a small database table
keyed by post_id - swapping _load_cache/_save_cache for that backend is
the only change needed; nothing else in this file assumes a JSON file.

PROVIDER-AGNOSTIC BY DESIGN: this used to import _call_with_retry directly
from llm_proposer_gemini.py, which meant every summary - no matter which
proposer (Gemini or Groq) was actually being used for the interlinking
decision itself - went through Gemini's API, including its free tier's
per-day quota (as low as 20 requests/day for some models). That's a
problem specifically FOR summaries: candidates.py calls
get_or_generate_summary() once per candidate page per run, so summarizing
a real site's candidate pool can easily need more calls in one run than
Gemini's free tier allows in a whole day, well before the interlinking
proposer itself ever gets a turn.

SUMMARIZER_LLM_PROVIDER (env var, default "groq") controls which backend
actually generates summaries - independent of whichever proposer
(llm_proposer_gemini vs llm_proposer_groq) pipeline.py is wired to for the
interlinking decision itself. Default is "groq" because Groq's free tier
is far more generous (hundreds-to-thousands of requests/day vs. Gemini's
low tens for some models - see llm_proposer_groq.py's module docstring),
and summarization is a high-volume, low-difficulty task (a factual 1-2
sentence description) where a smaller/faster model is plenty - exactly the
kind of call that should NOT be spent against a scarce daily quota shared
with the harder interlinking-judgment calls.
"""

from __future__ import annotations
import hashlib
import json
import os
from typing import Dict

from bs4 import BeautifulSoup
from pydantic import BaseModel

# Set to "gemini" to summarize via Gemini instead - e.g. if you'd rather
# keep every LLM call on one provider. Independent of which proposer
# pipeline.py uses for the actual interlinking decision.
SUMMARIZER_LLM_PROVIDER = os.environ.get("SUMMARIZER_LLM_PROVIDER", "groq").strip().lower()

CACHE_PATH = os.path.join(os.path.dirname(__file__), "page_summary_cache.json")

# How much of a page's plain text actually gets sent to the LLM for
# summarization. A full post can be thousands of words - we don't need all
# of it to write a 1-2 sentence "what is this page about" summary, and
# capping it keeps the cost of the (one-time, cached) summarization call
# small and bounded regardless of how long any given post is.
MAX_CONTENT_CHARS_FOR_SUMMARY = 3000


class _PageSummaryResponse(BaseModel):
    summary: str


SUMMARY_SYSTEM_PROMPT = """You summarize a single web page's CURRENT content for
an internal-linking tool. Your summary is used by another AI to judge
whether this page is still a good link target for a given paragraph
elsewhere on the site - so it must describe what the page ACTUALLY covers
right now, not what its title implies, not marketing language, and not a
call to action.

Write exactly one to two plain sentences, factual and specific (e.g. "A
comparison of five SEO content-optimization tools, focused on pricing and
feature differences." not "Great tools to boost your SEO!"). Do not repeat
the title verbatim if you can help it. Respond ONLY in the required JSON
schema.
"""

# Groq's client (see llm_proposer_groq.py) doesn't take a response_schema
# parameter the way Gemini's does - it wants the shape spelled out in the
# prompt, then a JSON object mode call, then our own validation after the
# fact. This is that same instruction, appended only for the Groq path.
_GROQ_SUMMARY_SYSTEM_PROMPT = SUMMARY_SYSTEM_PROMPT + """
Respond with a single JSON OBJECT of exactly this shape, nothing else:
{"summary": "<your one-to-two sentence summary>"}
No markdown code fences, no prose outside the object.
"""


def _load_cache() -> Dict[str, Dict]:
    if not os.path.exists(CACHE_PATH):
        return {}
    try:
        with open(CACHE_PATH) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        # A corrupted/partial cache file should never take down the
        # pipeline - treat it as empty and let it get rebuilt below.
        return {}


def _save_cache(cache: Dict[str, Dict]) -> None:
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=2)


def _content_hash(plain_text: str) -> str:
    """
    Hash of the page's PLAIN TEXT (not raw HTML) - so a purely cosmetic
    markup change (different heading tag, added <span> wrapper, whitespace)
    doesn't invalidate the cache and trigger a needless re-summarization;
    only a change a reader would actually notice does.
    """
    return hashlib.sha256(plain_text.encode("utf-8")).hexdigest()


def _generate_summary_via_gemini(user_prompt: str) -> str:
    # Local import: only pulls in google-genai (and requires GEMINI_API_KEY)
    # when this specific path is actually taken, so choosing the Groq
    # provider doesn't require Gemini's SDK to even be installed.
    from llm_proposer_gemini import _call_with_retry

    response = _call_with_retry(user_prompt, SUMMARY_SYSTEM_PROMPT, _PageSummaryResponse)
    parsed = _PageSummaryResponse.model_validate_json(response.text)
    return parsed.summary.strip()


def _generate_summary_via_groq(user_prompt: str) -> str:
    # Local import for the same reason as the Gemini branch above - only
    # requires the groq package/GROQ_API_KEY when this path is taken.
    from llm_proposer_groq import _call_with_retry

    response = _call_with_retry(user_prompt, _GROQ_SUMMARY_SYSTEM_PROMPT)
    raw_json = response.choices[0].message.content
    parsed = _PageSummaryResponse.model_validate_json(raw_json)
    return parsed.summary.strip()


def _generate_summary_via_llm(title: str, plain_text: str) -> str:
    user_prompt = (
        f'PAGE TITLE: "{title}"\n\n'
        f'PAGE CONTENT:\n"""\n{plain_text[:MAX_CONTENT_CHARS_FOR_SUMMARY]}\n"""'
    )
    if SUMMARIZER_LLM_PROVIDER == "gemini":
        return _generate_summary_via_gemini(user_prompt)
    if SUMMARIZER_LLM_PROVIDER == "groq":
        return _generate_summary_via_groq(user_prompt)
    raise ValueError(
        f"Unknown SUMMARIZER_LLM_PROVIDER={SUMMARIZER_LLM_PROVIDER!r} - expected 'groq' or 'gemini'."
    )


def get_or_generate_summary(
    post_id: int,
    title: str,
    content_html: str,
    wp_fallback_excerpt: str = "",
) -> str:
    """
    The one function candidates.py calls. Returns a real, LLM-written
    summary of what `content_html` currently says - generated once per
    distinct version of that content and cached from then on (see module
    docstring for why the cache key is a content hash, not a timestamp).

    Falls back to `wp_fallback_excerpt` (WordPress's own auto-excerpt,
    already computed for free - see wp_client.py) if summarization can't
    run right now for any reason, so this is always a safe upgrade, never
    a new way for the pipeline to break.
    """
    plain_text = BeautifulSoup(content_html or "", "html.parser").get_text(" ", strip=True)
    if not plain_text:
        return wp_fallback_excerpt

    content_hash = _content_hash(plain_text)
    cache = _load_cache()
    cached = cache.get(str(post_id))

    # The cache key is a content hash, not a provider - so on its own it
    # can't tell "this page's content hasn't changed" apart from "this page
    # was summarized by a DIFFERENT LLM than the one configured now" (e.g.
    # a page cached back when SUMMARIZER_LLM_PROVIDER was "gemini" still
    # matching by content hash after switching to "groq"). That would
    # silently keep serving an old provider's summary and look like proof
    # the new provider works when it was never actually called. So the
    # provider that generated a cached entry is stored too, and a
    # provider mismatch is treated the same as a content change -
    # regenerate for real, on the currently configured provider.
    if (
        cached is not None
        and cached.get("content_hash") == content_hash
        and cached.get("provider") == SUMMARIZER_LLM_PROVIDER
    ):
        # Content hasn't changed one bit since we last summarized it, and
        # it was generated by the same provider configured right now - the
        # cached summary is still provably accurate. Zero API calls.
        return cached["summary"]

    try:
        summary = _generate_summary_via_llm(title, plain_text)
    except Exception as e:
        # No API key, network trouble, quota, malformed response - whatever
        # it is, an optional quality upgrade must never be able to break a
        # pipeline run. Fall back, and deliberately DON'T cache this
        # fallback as if it were a real summary, so the next run (once
        # whatever's wrong is fixed) tries again for real instead of being
        # stuck serving the fallback forever.
        #
        # Printed (not swallowed silently) so a real failure is visible
        # instead of looking identical to "this page just has no content" -
        # see the module docstring's fail-safe note. This is exactly the
        # kind of detail that made the earlier Gemini quota bug take two
        # guesses to diagnose instead of one.
        print(f"  [page_summarizer] post_id={post_id} summary generation failed ({type(e).__name__}: {e}) - falling back to WordPress excerpt")
        return wp_fallback_excerpt or ""

    cache[str(post_id)] = {"content_hash": content_hash, "summary": summary, "provider": SUMMARIZER_LLM_PROVIDER}
    _save_cache(cache)
    return summary