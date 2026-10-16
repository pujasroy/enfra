"""
run_summarizer_demo.py
========================
Standalone check for page_summarizer.py ONLY - before wiring it into
candidates.py/wp_client.py's real chain, this lets you see, page by page,
exactly what summary the real LLM generates, side by side with
WordPress's own auto-excerpt, so you can judge the quality difference
yourself first.

Does NOT touch the interlinking pipeline at all (no parser, no
candidates.py, no validator, no patcher) - just:
  1. fetches every seeded page from local_wp_server.py (id, title,
     content, WordPress's own excerpt)
  2. calls page_summarizer.get_or_generate_summary() on each one for real
  3. prints WordPress's excerpt vs. the LLM's summary, so you can compare

Setup (two terminals):

    Terminal 1 (leave running):
        pip3 install fastapi uvicorn requests --break-system-packages
        python3 local_wp_server.py

    Terminal 2:
        export GEMINI_API_KEY=your-key-here
        python3 run_summarizer_demo.py

Run it a SECOND time right after, with no changes to any page, and you
should see "(from cache - no LLM call)" for every page - proving the
content-hash caching in page_summarizer.py actually works, not just that
it compiles. To prove regeneration too, edit any post's content in
wp_live_state.json (or push a change through local_wp_server.py) and run
again - only that one page should show a fresh LLM call.

--clear-cache wipes page_summary_cache.json first, so every page is
guaranteed to hit the real LLM this run (useful right after you've been
iterating on the prompt in page_summarizer.py and want a clean read).
"""

from __future__ import annotations
import os
import sys

import requests

from wp_client import WordPressClient
import page_summarizer as ps

BASE_URL = "http://127.0.0.1:8000"


def main():
    if "--clear-cache" in sys.argv and os.path.exists(ps.CACHE_PATH):
        os.remove(ps.CACHE_PATH)
        print(f"Cleared {ps.CACHE_PATH} - every page below will hit the real LLM.\n")

    # Which key is actually required depends on page_summarizer's
    # SUMMARIZER_LLM_PROVIDER (default "groq" - see its module docstring
    # for why: Groq's free tier comfortably covers summarizing a whole
    # candidate pool in one run, Gemini's free tier often doesn't).
    required_key = "GEMINI_API_KEY" if ps.SUMMARIZER_LLM_PROVIDER == "gemini" else "GROQ_API_KEY"
    if not os.environ.get(required_key):
        print(f"{required_key} is not set (SUMMARIZER_LLM_PROVIDER={ps.SUMMARIZER_LLM_PROVIDER!r}) - export it first:\n  export {required_key}=your-key-here")
        sys.exit(1)

    try:
        wp = WordPressClient(base_url=BASE_URL)
        pages = wp.list_candidate_pages()
        titles = {
            p["id"]: p["title"]["rendered"]
            for p in requests.get(f"{BASE_URL}/wp-json/wp/v2/posts", params={"per_page": 100}, timeout=10).json()
        }
    except requests.ConnectionError:
        print(f"Could not reach {BASE_URL} - is local_wp_server.py running in another terminal?")
        sys.exit(1)

    print(f"Found {len(pages)} candidate page(s). Generating summaries...\n")

    for page in pages:
        pid = page["id"]
        title = titles.get(pid, "(unknown title)")
        wp_excerpt = page.get("excerpt", "")

        cache = ps._load_cache()
        content_hash = ps._content_hash(
            ps.BeautifulSoup(page.get("content", ""), "html.parser").get_text(" ", strip=True)
        )
        was_cached = cache.get(str(pid), {}).get("content_hash") == content_hash

        summary = ps.get_or_generate_summary(
            post_id=pid,
            title=title,
            content_html=page.get("content", ""),
            wp_fallback_excerpt=wp_excerpt,
        )

        print(f"--- post_id={pid}: {title!r} {'(from cache - no LLM call)' if was_cached else '(NEW LLM call)'} ---")
        print(f"  WordPress excerpt:  {wp_excerpt!r}")
        print(f"  LLM summary:        {summary!r}")
        print()


if __name__ == "__main__":
    main()