"""
benchmark_candidate_filter_cost.py
====================================
Makes the manager's actual complaint - "sending the entire inventory in
every call is very expensive" - concrete, with numbers, instead of leaving
it as a vague intuition. Two separate things are measured, because they're
genuinely different costs:

  1. PROMPT COST (the real money/latency problem): how many characters -
     approximated as chars/4 =~ tokens, the standard rough heuristic; no
     real tokenizer library is available offline here, and this is only
     ever meant to show the right ORDER OF MAGNITUDE, not a billing-exact
     figure - would get_all_candidates()'s full inventory add to ONE
     node's prompt, vs. get_candidates()'s top-K shortlist. This is what
     actually scales badly with site size, and it's what pipeline.py's
     CANDIDATE_POOL_FILTER_THRESHOLD switch exists to cap.

  2. FILTER COMPUTE COST (a secondary concern, but a real one once the
     filter is doing real work on every node of every post): does the
     numpy-vectorized scoring in candidates.py's _score_all_pages stay
     fast as the candidate pool grows into the hundreds/thousands, or
     does it become its own bottleneck? Uses FAKE but realistically-
     shaped (384-dim, matching all-MiniLM-L6-v2's real output size)
     random embeddings - no huggingface.co download needed - because
     this part only exercises the numpy math, not embedding quality.

Run: python3 benchmark_candidate_filter_cost.py
"""
from __future__ import annotations
import time
from unittest.mock import patch

import numpy as np

import candidates as cd
from models import LinkableNode

# Real all-MiniLM-L6-v2 output dimensionality - matched here so the
# vectorized-scoring benchmark below moves exactly as much data as the
# real pipeline would, even though the vectors themselves are random.
_EMBED_DIM = 384

POOL_SIZES = [20, 100, 500, 2000, 5000]
TOP_K = cd.DEFAULT_TOP_K

# Rough chars-per-token heuristic (English prose, GPT-family tokenizers
# land close to this) - good enough to show the right ORDER OF MAGNITUDE
# of the savings, not an exact billing figure.
_CHARS_PER_TOKEN = 4


def _synthetic_page(i: int) -> dict:
    title = f"Page Title Number {i}: A Realistic-Length Blog Post Headline"
    # ~220 chars, in the ballpark of a real page_summarizer.py summary +
    # url, so the per-page cost estimate below isn't understating things.
    summary = (
        f"This is a representative one-to-two sentence LLM-generated summary "
        f"for synthetic page {i}, written to roughly match the length of a "
        f"real page_summarizer.py summary used in production."
    )
    url = f"https://example-client-site.com/blog/synthetic-page-{i}/"
    return {"title": title, "summary": summary, "url": url}


def _prompt_chars_for_full_inventory(pages: list) -> int:
    """
    Rough stand-in for what get_all_candidates() puts into ONE node's
    prompt: title + url + excerpt, once per page, every single node.
    """
    return sum(len(p["title"]) + len(p["url"]) + len(p["summary"]) for p in pages)


def benchmark_prompt_cost():
    print("=" * 78)
    print("1. PROMPT COST: full inventory (get_all_candidates) vs. top-%d "
          "shortlist (get_candidates)" % TOP_K)
    print("=" * 78)
    print(f"{'pool size':>10} | {'full-list ~tokens':>18} | {'top-%d ~tokens' % TOP_K:>14} | {'reduction':>10}")
    print("-" * 62)

    for n in POOL_SIZES:
        pages = [_synthetic_page(i) for i in range(n)]
        full_chars = _prompt_chars_for_full_inventory(pages)
        filtered_chars = _prompt_chars_for_full_inventory(pages[:TOP_K])

        full_tokens = full_chars // _CHARS_PER_TOKEN
        filtered_tokens = filtered_chars // _CHARS_PER_TOKEN
        reduction = 1 - (filtered_tokens / full_tokens)

        print(f"{n:>10} | {full_tokens:>18,} | {filtered_tokens:>14,} | {reduction:>9.1%}")

    print(
        "\nThis is PER NODE, and a real post commonly has dozens of linkable "
        "nodes batched into one call (see pipeline.py's comment on "
        "propose_edits_for_nodes_batch) - at 500+ candidate pages, the "
        "full-inventory prompt alone can already approach or exceed many "
        "models' practical context budgets before a single node's actual "
        "paragraph text or instructions are even counted."
    )


def benchmark_filter_compute_cost():
    print("\n" + "=" * 78)
    print("2. FILTER COMPUTE COST: does candidates.py's own scoring stay fast "
          "as the pool grows?")
    print("=" * 78)
    print(f"{'pool size':>10} | {'score_all_pages (ms)':>22}")
    print("-" * 36)

    rng = np.random.default_rng(seed=42)
    node = LinkableNode(node_id="bench", text="A representative paragraph of real post content.")

    for n in POOL_SIZES:
        # Pre-generate n+1 random, L2-normalized 384-dim vectors (the node's
        # own, plus one per page) - deterministic (seeded), and shaped
        # exactly like real MiniLM output, so the numpy math being timed is
        # the real thing even though the vectors' VALUES are fake.
        raw = rng.standard_normal((n + 1, _EMBED_DIM)).astype(np.float32)
        raw /= np.linalg.norm(raw, axis=1, keepdims=True)
        vectors_by_text = {}
        node_text = node.text
        vectors_by_text[node_text] = tuple(raw[0].tolist())

        pages = []
        for i in range(n):
            p = _synthetic_page(i)
            embed_text = cd._page_embedding_text(p["title"], p["summary"])
            vectors_by_text[embed_text] = tuple(raw[i + 1].tolist())
            pages.append({
                "id": i, "url": p["url"], "content": f"<p>{p['summary']}</p>", "excerpt": p["summary"],
            })
        page_titles = {i: _synthetic_page(i)["title"] for i in range(n)}

        class _FakeWP:
            def list_candidate_pages(self):
                return pages

        def fake_embed_cached(text):
            return vectors_by_text[text]

        def fake_get_summary(post_id, title, content_html, wp_fallback_excerpt=""):
            return _synthetic_page(post_id)["summary"]

        with patch.object(cd, "_embed_cached", side_effect=fake_embed_cached), \
             patch.object(cd, "get_or_generate_summary", side_effect=fake_get_summary):
            # Warm-up call (first call in a process also pays numpy/BLAS
            # thread-pool setup cost, which isn't representative of
            # steady-state per-node cost in a real run).
            cd._score_all_pages(node, _FakeWP(), page_titles)

            start = time.perf_counter()
            cd._score_all_pages(node, _FakeWP(), page_titles)
            elapsed_ms = (time.perf_counter() - start) * 1000

        print(f"{n:>10} | {elapsed_ms:>22.2f}")

    print(
        "\nScoring is a single batched numpy matrix-vector product (see "
        "_score_all_pages) rather than a per-page Python loop, so it stays "
        "effectively linear-but-fast even at thousands of pages - the real "
        "cost driver at scale is embedding/summarizing pages the FIRST "
        "time (one-time, cached - see candidates.py's module docstring), "
        "not re-scoring them on every subsequent node."
    )


if __name__ == "__main__":
    benchmark_prompt_cost()
    benchmark_filter_compute_cost()
