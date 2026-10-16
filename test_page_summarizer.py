"""
test_page_summarizer.py
=========================
Offline test (no Gemini/network needed - _generate_summary_via_llm is
mocked) for page_summarizer.py's caching behavior:
  1. First lookup for a page generates a summary via the LLM.
  2. A second lookup with UNCHANGED content hits the cache - no LLM call.
  3. A lookup after the content actually CHANGES regenerates the summary.
  4. If the LLM call fails (e.g. no GEMINI_API_KEY), it falls back to
     WordPress's own excerpt instead of raising, and does NOT cache that
     failure - the next attempt still tries the LLM for real.

Run: python3 test_page_summarizer.py
"""
import os
from unittest.mock import patch

import page_summarizer as ps


def _clean_cache():
    if os.path.exists(ps.CACHE_PATH):
        os.remove(ps.CACHE_PATH)


def test_generate_then_cache_hit_then_regenerate_on_change():
    _clean_cache()
    calls = {"n": 0}

    def fake_generate(title, plain_text):
        calls["n"] += 1
        return f"summary #{calls['n']}"

    with patch.object(ps, "_generate_summary_via_llm", side_effect=fake_generate):
        s1 = ps.get_or_generate_summary(post_id=42, title="Guide", content_html="<p>Version A.</p>")
        assert calls["n"] == 1
        assert s1 == "summary #1"

        s2 = ps.get_or_generate_summary(post_id=42, title="Guide", content_html="<p>Version A.</p>")
        assert calls["n"] == 1, "unchanged content must hit the cache, not call the LLM again"
        assert s2 == s1

        s3 = ps.get_or_generate_summary(post_id=42, title="Guide", content_html="<p>Version B, changed.</p>")
        assert calls["n"] == 2, "changed content must invalidate the cache and regenerate"
        assert s3 == "summary #2"
    _clean_cache()


def test_llm_failure_falls_back_and_is_not_cached():
    _clean_cache()

    def raising_generate(title, plain_text):
        raise RuntimeError("simulated: no GEMINI_API_KEY configured")

    with patch.object(ps, "_generate_summary_via_llm", side_effect=raising_generate):
        result = ps.get_or_generate_summary(
            post_id=7, title="Pricing", content_html="<p>Pricing details here.</p>",
            wp_fallback_excerpt="Pricing details here...",
        )
        assert result == "Pricing details here..."
        assert not os.path.exists(ps.CACHE_PATH), "a failed attempt must never be cached as a real summary"

        # Now the LLM starts working again (key fixed, network back) - the
        # very next call must try for real, not stay stuck on the fallback.
        with patch.object(ps, "_generate_summary_via_llm", return_value="real summary now"):
            result2 = ps.get_or_generate_summary(
                post_id=7, title="Pricing", content_html="<p>Pricing details here.</p>",
                wp_fallback_excerpt="Pricing details here...",
            )
            assert result2 == "real summary now"
    _clean_cache()


def test_empty_content_returns_fallback_without_calling_llm():
    _clean_cache()
    with patch.object(ps, "_generate_summary_via_llm") as mock_generate:
        result = ps.get_or_generate_summary(
            post_id=1, title="Empty", content_html="", wp_fallback_excerpt="fallback text",
        )
        assert result == "fallback text"
        mock_generate.assert_not_called()
    _clean_cache()


def main():
    test_generate_then_cache_hit_then_regenerate_on_change()
    print("PASS: one-time generation, cache hit on unchanged content, regeneration on real change")
    test_llm_failure_falls_back_and_is_not_cached()
    print("PASS: LLM failure falls back to WordPress's excerpt and is never cached as real")
    test_empty_content_returns_fallback_without_calling_llm()
    print("PASS: empty content skips the LLM entirely and returns the fallback")
    print("\nALL PAGE-SUMMARIZER TESTS PASSED.")


if __name__ == "__main__":
    main()
