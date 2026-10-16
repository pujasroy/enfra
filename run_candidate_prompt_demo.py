"""
run_candidate_prompt_demo.py
==============================
THE demo for showing your manager the real thing: not just "here's a
summary the LLM wrote" (that's run_summarizer_demo.py) but "here is the
EXACT prompt text the interlinking LLM receives, with those real
LLM-written summaries already embedded as candidate excerpts" - i.e. the
actual next file/stage the summarizer's output flows into.

Chain this proves, end to end, with real calls at every step:
  1. candidates.py's get_all_candidates() fetches every real page from
     WordPress (via wp_client.py) and calls page_summarizer.
     get_or_generate_summary() for each one - a REAL LLM call (Groq by
     default - see page_summarizer.SUMMARIZER_LLM_PROVIDER), cached by
     content hash after the first run.
  2. Each of those becomes a real Candidate (models.py) with `.excerpt`
     set to that real LLM summary (or WordPress's own excerpt, if
     summarization ever fails - see page_summarizer.py's fail-safe).
  3. llm_proposer_gemini.build_batch_user_prompt() (the SAME prompt
     builder both llm_proposer_gemini.py and llm_proposer_groq.py use for
     the actual interlinking call) is handed those real candidates plus
     one sample node, and we print the literal string it produces - this
     is word-for-word what the interlinking LLM would actually read.

Nothing here is mocked or hand-typed: every excerpt shown in the printed
prompt is either a real LLM-generated summary or a clearly-labeled
fallback, exactly as it would be in a real refresh run.

Setup (two terminals):

    Terminal 1 (leave running):
        pip3 install fastapi uvicorn requests --break-system-packages
        python3 local_wp_server.py

    Terminal 2:
        pip3 install groq   # or: export SUMMARIZER_LLM_PROVIDER=gemini
        export GROQ_API_KEY=your-key-here      # or GEMINI_API_KEY, see above
        python3 run_candidate_prompt_demo.py

Run it a second time and you'll see the SAME excerpts reappear instantly
(no "Calling Groq/Gemini..." lines) - that's the content-hash cache in
page_summarizer.py confirming it isn't re-summarizing unchanged pages.
"""
from __future__ import annotations
import os
import sys

import requests

from wp_client import WordPressClient
import page_summarizer as ps
from candidates import get_all_candidates
from llm_proposer_gemini import build_batch_user_prompt
from models import LinkableNode

BASE_URL = "http://127.0.0.1:8000"

# A stand-in for "one paragraph from the post currently being refreshed" -
# in a real run this would be actual node text pulled from the post by
# parser.py. Kept as an obviously-labeled sample here so nothing about the
# CANDIDATE PAGES block itself (the part we actually want to show off) is
# confused for real post content.
SAMPLE_NODE = LinkableNode(
    node_id="sample-n1",
    text=(
        "If your rankings have been slipping even though you haven't touched "
        "the page in a while, the content itself may be the problem - not "
        "just technical SEO factors."
    ),
    existing_links=[],
)


def main():
    required_key = "GEMINI_API_KEY" if ps.SUMMARIZER_LLM_PROVIDER == "gemini" else "GROQ_API_KEY"
    if not os.environ.get(required_key):
        print(f"{required_key} is not set (SUMMARIZER_LLM_PROVIDER={ps.SUMMARIZER_LLM_PROVIDER!r}) - export it first:\n  export {required_key}=your-key-here")
        sys.exit(1)

    try:
        wp = WordPressClient(base_url=BASE_URL)
        page_titles = {
            p["id"]: p["title"]["rendered"]
            for p in requests.get(f"{BASE_URL}/wp-json/wp/v2/posts", params={"per_page": 100}, timeout=10).json()
        }
    except requests.ConnectionError:
        print(f"Could not reach {BASE_URL} - is local_wp_server.py running in another terminal?")
        sys.exit(1)

    print(f"Fetching all candidate pages and generating real summaries via {ps.SUMMARIZER_LLM_PROVIDER}...\n")
    candidates = get_all_candidates(wp, page_titles)
    print(f"Built {len(candidates)} real Candidate(s), each with an LLM-generated excerpt.\n")

    prompt = build_batch_user_prompt([(SAMPLE_NODE, candidates)], all_nodes_in_order=[SAMPLE_NODE])

    print("=" * 78)
    print("THIS is the literal prompt text the interlinking LLM receives -")
    print("note the real excerpt=\"...\" on each candidate page below, generated")
    print("by the summarizer, not WordPress's blunt auto-excerpt.")
    print("=" * 78)
    print(prompt)


if __name__ == "__main__":
    main()