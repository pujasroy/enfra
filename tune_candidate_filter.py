"""
tune_candidate_filter.py
==========================
The actual data-driven tuning pass behind candidates.py's defaults
(MIN_SIMILARITY, LEXICAL_BONUS_WEIGHT, DEFAULT_TOP_K) - sweeps both knobs
over a labeled eval set and reports precision/recall/F1 per setting,
instead of the previous version's single eyeballed MIN_SIMILARITY=0.35
("a reasonable starting point ... tune this against real content once
you have example data" - that "once you have..." is this file).

NEEDS THE REAL EMBEDDING MODEL - unlike test_candidates_filter.py (which
deliberately fakes the model to test scoring MECHANICS offline),
MEANINGFUL precision/recall numbers require the real all-MiniLM-L6-v2
model actually judging real text, so this script is NOT runnable in the
network-locked sandbox this pipeline was prototyped in (same limitation
candidates.py's own module docstring and the README already call out).
Run it on an unrestricted machine:

    pip3 install -r requirements.txt
    python3 tune_candidate_filter.py

WHAT THE EVAL SET COVERS (see EVAL_CASES below) - deliberately not just
more copies of the motivating Zoho case, since a threshold tuned against
one scenario tells you nothing about its false-positive rate:
  - a product-name mention where the match should be rescued by the
    lexical bonus, as in test_agentic_flow.py's original scenario
  - a straightforward topical match with good word overlap (the easy case
    any reasonable threshold should get right)
  - a genuine paraphrase with LOW lexical overlap, relying on semantic
    similarity alone (checks the lexical bonus isn't doing all the work
    and semantic similarity still matters)
  - two similarly-worded DISTRACTOR pages that should NOT be picked over
    the real match (checks the filter doesn't just grab whatever's most
    generically "blog-shaped")
  - a node with NOTHING genuinely linkable in the whole pool (checks
    MIN_SIMILARITY actually suppresses false positives instead of always
    returning top_k regardless of quality)

IMPORTANT ON SAMPLE SIZE: this eval set is intentionally small (it's hand
-written, not harvested from real traffic) - treat its precision/recall
numbers as "does raising LEXICAL_BONUS_WEIGHT from 0.25 to 0.4 clearly
help or hurt, on cases we understand", not as a statistically rigorous
benchmark. Before trusting a change against a real client site, extend
EVAL_CASES with real (node text, correct target page) pairs pulled from
that site - the harness itself doesn't change, only the data does.
"""
from __future__ import annotations
import itertools
import os
from typing import Dict, List, Optional, Set

# Bounds how long a blocked/offline environment hangs before giving up on
# reaching huggingface.co, instead of hanging indefinitely - these must be
# set BEFORE sentence-transformers' first real network call, which
# candidates.py's _get_model() only makes lazily on first use, so setting
# them here at import time is early enough. On a normal, unrestricted
# machine with real network access this has no effect either way.
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "8")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "15")

from models import LinkableNode
import candidates as cd


class _EvalWP:
    def __init__(self, pages):
        self._pages = pages

    def list_candidate_pages(self):
        return self._pages


# ---------------------------------------------------------------------------
# Labeled eval set. Each case is one node of real-shaped text, a small pool
# of real-shaped candidate pages (title + the summary page_summarizer.py
# would have produced for it), and the set of post_ids a human reviewer
# would actually accept as a good link target - empty set means "nothing
# in this pool should be proposed".
# ---------------------------------------------------------------------------

EVAL_CASES = [
    {
        "name": "product-name mention (lexical-bonus case)",
        "node_text": (
            "Most teams refresh content quarterly, and some even wire this "
            "into their Zoho Projects integration to track it as a task."
        ),
        "pages": [
            {"id": 900, "title": "Zoho Projects Integration for Enfra",
             "summary": "A walkthrough of linking Zoho Projects tasks to Enfra content updates."},
            {"id": 101, "title": "Content Optimization Strategy",
             "summary": "A framework for prioritizing which existing pages to optimize first."},
            {"id": 500, "title": "Enfra Pricing Plans",
             "summary": "Monthly and annual pricing tiers for the Enfra platform."},
        ],
        "expected_ids": {900},
    },
    {
        "name": "straightforward topical match (easy case)",
        "node_text": "If your older blog posts have gone stale, a regular content refresh keeps them ranking.",
        "pages": [
            {"id": 102, "title": "Content Refresh Checklist",
             "summary": "A step-by-step checklist for updating stale blog posts to stay ranked."},
            {"id": 500, "title": "Enfra Pricing Plans",
             "summary": "Monthly and annual pricing tiers for the Enfra platform."},
        ],
        "expected_ids": {102},
    },
    {
        "name": "paraphrase with low lexical overlap (semantic-only case)",
        "node_text": "New hires often struggle to find where account settings even live when they first join.",
        "pages": [
            {"id": 200, "title": "Account Setup Guide",
             "summary": "Where to find and configure your profile, billing, and notification settings."},
            {"id": 500, "title": "Enfra Pricing Plans",
             "summary": "Monthly and annual pricing tiers for the Enfra platform."},
        ],
        "expected_ids": {200},
    },
    {
        "name": "similarly-worded distractors (precision case)",
        "node_text": "Our API rate limits reset every sixty seconds, so bursty integrations should add backoff.",
        "pages": [
            {"id": 301, "title": "API Rate Limiting Guide",
             "summary": "How Enfra's API enforces per-minute rate limits and how to handle 429 responses."},
            {"id": 302, "title": "API Authentication Guide",
             "summary": "How to generate and rotate API keys for the Enfra API."},
            {"id": 303, "title": "API Changelog",
             "summary": "A running log of versioned changes to the Enfra public API."},
        ],
        "expected_ids": {301},
    },
    {
        "name": "nothing genuinely linkable (false-positive case)",
        "node_text": "In summary, these habits compound over time into a meaningfully stronger team.",
        "pages": [
            {"id": 301, "title": "API Rate Limiting Guide",
             "summary": "How Enfra's API enforces per-minute rate limits and how to handle 429 responses."},
            {"id": 500, "title": "Enfra Pricing Plans",
             "summary": "Monthly and annual pricing tiers for the Enfra platform."},
            {"id": 200, "title": "Account Setup Guide",
             "summary": "Where to find and configure your profile, billing, and notification settings."},
        ],
        "expected_ids": set(),
    },
]


def _to_wp_and_titles(case):
    pages = [
        {"id": p["id"], "url": f"https://example.com/{p['id']}/", "content": f"<p>{p['summary']}</p>", "excerpt": p["summary"]}
        for p in case["pages"]
    ]
    titles = {p["id"]: p["title"] for p in case["pages"]}
    summaries = {p["id"]: p["summary"] for p in case["pages"]}
    return _EvalWP(pages), titles, summaries


def _score_case(case, min_similarity: float, lexical_bonus_weight: float, top_k: int):
    """
    Runs the REAL scoring pipeline (real embeddings, canned summaries so
    this doesn't also need an LLM key) for one eval case at one candidate
    (min_similarity, lexical_bonus_weight) setting, returns the set of
    post_ids that would be proposed to the LLM.
    """
    wp, titles, summaries = _to_wp_and_titles(case)
    node = LinkableNode(node_id="eval", text=case["node_text"])

    old_min, old_lex = cd.MIN_SIMILARITY, cd.LEXICAL_BONUS_WEIGHT
    cd.MIN_SIMILARITY, cd.LEXICAL_BONUS_WEIGHT = min_similarity, lexical_bonus_weight
    try:
        from unittest.mock import patch

        def fake_summary(post_id, title, content_html, wp_fallback_excerpt=""):
            return summaries[post_id]

        with patch.object(cd, "get_or_generate_summary", side_effect=fake_summary):
            candidates = cd.get_candidates(node, wp, titles, top_k=top_k)
    finally:
        cd.MIN_SIMILARITY, cd.LEXICAL_BONUS_WEIGHT = old_min, old_lex

    return {c.target_post_id for c in candidates}


def _precision_recall_f1(tp: int, fp: int, fn: int):
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def evaluate(min_similarity: float, lexical_bonus_weight: float, top_k: int = cd.DEFAULT_TOP_K, verbose: bool = False):
    tp = fp = fn = 0
    for case in EVAL_CASES:
        got = _score_case(case, min_similarity, lexical_bonus_weight, top_k)
        expected = case["expected_ids"]
        tp += len(got & expected)
        fp += len(got - expected)
        fn += len(expected - got)
        if verbose:
            verdict = "OK" if got == expected else "MISS"
            print(f"  [{verdict}] {case['name']}: expected={expected or '{}'} got={got or '{}'}")
    return _precision_recall_f1(tp, fp, fn)


def sweep():
    print("=" * 90)
    print("Sweeping MIN_SIMILARITY x LEXICAL_BONUS_WEIGHT over the labeled eval set")
    print("=" * 90)

    min_sim_grid = [0.25, 0.30, 0.35, 0.38, 0.42, 0.50]
    lexical_grid = [0.0, 0.15, 0.25, 0.35, 0.50]

    results = []
    print(f"{'MIN_SIMILARITY':>15} | {'LEXICAL_BONUS':>13} | {'precision':>9} | {'recall':>7} | {'F1':>6}")
    print("-" * 62)
    for min_sim, lexical in itertools.product(min_sim_grid, lexical_grid):
        precision, recall, f1 = evaluate(min_sim, lexical)
        results.append((f1, precision, recall, min_sim, lexical))
        print(f"{min_sim:>15.2f} | {lexical:>13.2f} | {precision:>9.2f} | {recall:>7.2f} | {f1:>6.2f}")

    results.sort(reverse=True)
    best_f1, best_precision, best_recall, best_min_sim, best_lexical = results[0]

    print("\nBest by F1 on this eval set: "
          f"MIN_SIMILARITY={best_min_sim}, LEXICAL_BONUS_WEIGHT={best_lexical} "
          f"(precision={best_precision:.2f}, recall={best_recall:.2f}, F1={best_f1:.2f})")

    current_f1_tuple = next(
        (r for r in results if r[3] == cd.MIN_SIMILARITY and r[4] == cd.LEXICAL_BONUS_WEIGHT), None
    )
    if current_f1_tuple is not None:
        print(f"candidates.py's CURRENT defaults (MIN_SIMILARITY={cd.MIN_SIMILARITY}, "
              f"LEXICAL_BONUS_WEIGHT={cd.LEXICAL_BONUS_WEIGHT}) score F1={current_f1_tuple[0]:.2f} "
              "on this same eval set.")
        if abs(current_f1_tuple[0] - best_f1) > 1e-9:
            print(
                "If this gap holds up once EVAL_CASES is extended with real "
                "cases from an actual client site, update candidates.py's "
                "MIN_SIMILARITY/LEXICAL_BONUS_WEIGHT defaults (or set the "
                "CANDIDATES_MIN_SIMILARITY / CANDIDATES_LEXICAL_BONUS_WEIGHT "
                "env vars per-deployment) to the winning values above."
            )
        else:
            print("That's already the best setting on this eval set - no change needed yet.")

    print("\nVerbose run at the current defaults:")
    evaluate(cd.MIN_SIMILARITY, cd.LEXICAL_BONUS_WEIGHT, verbose=True)


if __name__ == "__main__":
    try:
        sweep()
    except Exception as e:
        print(
            f"\nCouldn't run the real-model sweep ({type(e).__name__}: {e}).\n"
            "This almost always means the sentence-transformers model "
            "(all-MiniLM-L6-v2) couldn't be downloaded from huggingface.co - "
            "expected in a network-locked sandbox (see candidates.py's and "
            "README's notes on this), and this script needs the REAL model "
            "to produce meaningful precision/recall numbers at all (unlike "
            "test_candidates_filter.py, which fakes the model on purpose to "
            "test scoring mechanics offline). Run this on an unrestricted "
            "machine instead."
        )
        raise
