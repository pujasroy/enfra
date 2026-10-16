"""
test_candidates_filter.py
===========================
Offline test for candidates.py's v2 filtering MECHANICS - no network, no
GROQ_API_KEY/GEMINI_API_KEY, no huggingface.co download needed.

SAME LIMITATION AS candidates.py's OWN DOCSTRING AND test_agentic_flow.py's:
the real all-MiniLM-L6-v2 model needs a one-time download from
huggingface.co, unavailable in this network-locked sandbox. So - exactly
like those two files - _get_model() is monkeypatched with a small FAKE
embedder here, built from hand-picked vectors for the handful of strings
this test actually uses, not real semantic embeddings. That means this
file does NOT (and can't, in here) prove anything about real-world
precision/recall at a given MIN_SIMILARITY - that needs the real model on
an unrestricted machine, which is what tune_candidate_filter.py is for.
What THIS file proves is that the scoring MECHANISM itself - the part
that's actually new - does what it claims:

  1. Pages are embedded as "title. summary", not title alone (the fake
     model's vectors are only set up to score correctly if the summary
     text is actually in the embedded string).
  2. The lexical-overlap bonus can rescue a real match whose semantic
     score alone would fall below MIN_SIMILARITY - the whole point of
     blending it in (the "Zoho" case: a product name that doesn't embed
     distinctively).
  3. The disk-persistent cache really avoids re-calling the (fake) model
     for a string it's already seen, and really DOES re-call it once that
     string changes.
  4. Bulk/vectorized scoring (_score_all_pages) produces IDENTICAL scores
     to computing each pair by hand with the existing per-pair
     _cosine_similarity - i.e. the numpy batching is a performance change
     only, not a behavior change.
  5. MIN_SIMILARITY and top_k actually cut the list down, in order.

Run: python3 test_candidates_filter.py
"""
from __future__ import annotations
import os
import tempfile
from unittest.mock import patch

import numpy as np

import candidates as cd
from models import LinkableNode


# ---------------------------------------------------------------------------
# A small, fully controlled fake embedding space. Each known string maps to
# an explicit 4-dim vector (pre-normalized by hand) so every score in this
# file is exactly predictable - not an approximation of what the real
# MiniLM model would say about any of this text.
# ---------------------------------------------------------------------------

_VECTORS = {
    # The node mentioning Zoho - deliberately given a vector that is NOT
    # close to the Zoho page's own vector, simulating the real-world case
    # where a product name doesn't embed distinctively (module docstring
    # point 2) - the lexical bonus has to do the actual work of rescuing
    # this match.
    "Most teams refresh content quarterly, and some even wire this into their Zoho Projects integration to track it as a task.":
        (1.0, 0.0, 0.0, 0.0),
    "Zoho Projects Integration for Enfra": (0.0, 1.0, 0.0, 0.0),
    # title+summary for the Zoho page - deliberately given a MODERATE
    # semantic score (cosine 0.3 against the node's (1,0,0,0) vector) that
    # on its own falls short of MIN_SIMILARITY (0.38). This is the
    # realistic shape of the case the lexical bonus exists for: not zero
    # semantic signal (a product name sharing real words with its own page
    # title will usually show SOME cosine similarity), but a score that's
    # plausible-but-marginal on its own, which partial lexical overlap
    # (this node's text literally contains 3 of the title's 4 distinctive
    # words) can tip over the line.
    "Zoho Projects Integration for Enfra. A walkthrough of linking Zoho Projects tasks to Enfra content updates.":
        (0.3, 0.9539392, 0.0, 0.0),

    # A page whose TITLE alone is a decent semantic match, but whose
    # title+summary pulls it even closer - proves summary text is actually
    # part of what gets embedded and scored, not just along for the ride.
    "A guide to refreshing old blog content for SEO.":
        (0.9, 0.0, 0.1, 0.0),
    "Content Refresh Checklist": (0.6, 0.0, 0.4, 0.0),
    "Content Refresh Checklist. A step-by-step checklist for updating stale blog posts to stay ranked.":
        (0.95, 0.0, 0.05, 0.0),  # much closer once the summary is included

    # A page with nothing to do with either node - stays far from both.
    "Enfra Pricing Plans": (0.0, 0.0, 0.0, 1.0),
    "Enfra Pricing Plans. Monthly and annual pricing tiers for the Enfra platform.":
        (0.0, 0.0, 0.0, 1.0),
}


class _FakeSentenceTransformer:
    """Stands in for the real SentenceTransformer - records every .encode()
    call so tests can assert on cache hits/misses, and returns the
    hand-picked vector for any string this test actually uses."""
    def __init__(self):
        self.encode_calls = []

    def encode(self, text, normalize_embeddings=True):
        self.encode_calls.append(text)
        if text not in _VECTORS:
            raise KeyError(f"test bug: no fake vector defined for {text!r}")
        return np.array(_VECTORS[text], dtype=np.float32)


class _FakeWP:
    def __init__(self, pages):
        self._pages = pages

    def list_candidate_pages(self):
        return self._pages


ZOHO_NODE = LinkableNode(
    node_id="n1",
    text="Most teams refresh content quarterly, and some even wire this "
         "into their Zoho Projects integration to track it as a task.",
)

PAGES = [
    {"id": 900, "url": "https://enfra.ai/integrations/zoho-projects/",
     "content": "<p>A walkthrough of linking Zoho Projects tasks to Enfra content updates.</p>",
     "excerpt": "fallback excerpt"},
    {"id": 102, "url": "https://enfra.ai/blog/content-refresh-checklist/",
     "content": "<p>A step-by-step checklist for updating stale blog posts to stay ranked.</p>",
     "excerpt": "fallback excerpt"},
    {"id": 500, "url": "https://enfra.ai/pricing/",
     "content": "<p>Monthly and annual pricing tiers for the Enfra platform.</p>",
     "excerpt": "fallback excerpt"},
]

PAGE_TITLES = {
    900: "Zoho Projects Integration for Enfra",
    102: "Content Refresh Checklist",
    500: "Enfra Pricing Plans",
}

# Matches the (content_html -> summary) pairing the fake vectors above
# assume - i.e. "pretend the LLM summarizer already produced exactly this
# summary for this content, cached".
_FAKE_SUMMARIES = {
    900: "A walkthrough of linking Zoho Projects tasks to Enfra content updates.",
    102: "A step-by-step checklist for updating stale blog posts to stay ranked.",
    500: "Monthly and annual pricing tiers for the Enfra platform.",
}


def _fake_get_or_generate_summary(post_id, title, content_html, wp_fallback_excerpt=""):
    return _FAKE_SUMMARIES[post_id]


def _with_temp_cache_file():
    """Points candidates.py's disk cache at a fresh temp file for this test
    run, so it never reads/writes the real embedding_cache.json next to the
    other scratchpad files, and resets the in-process lru_cache + disk-cache
    globals so each scenario starts from a clean slate.

    BUG FIXED HERE: this used to only reset the IN-MEMORY cache dict and
    return a temp path for the caller to optionally patch EMBED_CACHE_PATH
    with - but only ONE scenario actually did that patch. _flush_embed_cache_disk()
    runs via atexit (at process exit, not at test end), so whichever
    scenario ran LAST left its fake 4-dim vectors in cd._embed_cache_disk,
    and at interpreter exit they got written straight into the REAL
    embedding_cache.json (still pointed at by cd.EMBED_CACHE_PATH, never
    redirected for those scenarios) - silently corrupting the real
    pipeline's cache with fake, wrong-dimension vectors under the SAME
    cache keys (sha256("all-MiniLM-L6-v2::<text>")) the real model would
    use, since CANDIDATES_EMBEDDING_MODEL is never overridden here either.
    Now EMBED_CACHE_PATH itself is redirected on every call, unconditionally,
    so no scenario can ever reach the real file no matter the run order."""
    cd._embed_cached.cache_clear()
    cd._embed_cache_disk.clear()
    cd._embed_cache_loaded = True  # pretend we already "loaded" an empty disk cache
    cd._embed_cache_dirty = False
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    tmp.close()
    cd.EMBED_CACHE_PATH = tmp.name
    return tmp.name


def scenario_1_lexical_bonus_rescues_weak_semantic_match():
    print("=" * 78)
    print("SCENARIO 1: lexical-overlap bonus rescues a real match whose")
    print("            semantic score alone falls below MIN_SIMILARITY")
    print("=" * 78)

    _with_temp_cache_file()
    fake_model = _FakeSentenceTransformer()

    with patch.object(cd, "_get_model", return_value=fake_model), \
         patch.object(cd, "get_or_generate_summary", side_effect=_fake_get_or_generate_summary):
        scored = cd._score_all_pages(ZOHO_NODE, _FakeWP(PAGES), PAGE_TITLES)

    by_id = {pid: score for score, pid, *_ in scored}
    zoho_score = by_id[900]

    # The Zoho page's SEMANTIC score alone is 0.3 (see its fake vector's
    # comment) - realistic-but-marginal, and below MIN_SIMILARITY on its
    # own. The node text contains 3 of the title's 4 distinctive words
    # ("zoho", "projects", "integration" - not "enfra"), so the lexical
    # bonus should be the thing that actually tips this one over the line.
    semantic_only = cd._cosine_similarity(
        tuple(_VECTORS[ZOHO_NODE.text]),
        tuple(_VECTORS["Zoho Projects Integration for Enfra. A walkthrough of linking Zoho Projects tasks to Enfra content updates."]),
    )
    print(f"\nSemantic-only score for the Zoho page: {semantic_only:.3f} (below MIN_SIMILARITY={cd.MIN_SIMILARITY} alone)")
    print(f"Blended (semantic + lexical bonus) score: {zoho_score:.3f}")
    print(f"Blended score for the pricing page (unrelated): {by_id[500]:.3f}")
    assert semantic_only < cd.MIN_SIMILARITY, "test setup bug: this scenario needs a marginal semantic score to begin with"
    assert zoho_score > semantic_only, "the lexical bonus should have added something on top of the semantic score"
    assert zoho_score >= cd.MIN_SIMILARITY, (
        f"expected the lexical bonus to push the marginal Zoho match ({zoho_score:.3f}) "
        f"past MIN_SIMILARITY ({cd.MIN_SIMILARITY})"
    )
    assert by_id[500] < zoho_score, "the unrelated pricing page must score lower than the real match"
    print("\nPASS: lexical-overlap bonus correctly rescued a marginal, product-name-bearing "
          "match that semantic similarity alone would have left below threshold.")


def scenario_2_summary_text_actually_affects_the_score():
    print("\n" + "=" * 78)
    print("SCENARIO 2: pages are embedded as title+summary, not title alone -")
    print("            the summary text measurably changes the score")
    print("=" * 78)

    node = LinkableNode(node_id="n2", text="A guide to refreshing old blog content for SEO.")
    pages = [PAGES[1]]  # just the content-refresh-checklist page
    titles = {102: PAGE_TITLES[102]}

    _with_temp_cache_file()
    fake_model = _FakeSentenceTransformer()

    with patch.object(cd, "_get_model", return_value=fake_model), \
         patch.object(cd, "get_or_generate_summary", side_effect=_fake_get_or_generate_summary):
        scored = cd._score_all_pages(node, _FakeWP(pages), titles)

    # Confirm the model was actually asked to embed "title. summary", not
    # just "title" - i.e. this isn't passing by accident.
    embedded_texts = fake_model.encode_calls
    print(f"\nStrings actually sent to the embedding model: {embedded_texts}")
    assert any(". " in t and PAGE_TITLES[102] in t for t in embedded_texts if t != node.text), (
        "expected the page to be embedded as 'title. summary', not title alone"
    )

    title_only_score = cd._cosine_similarity(
        tuple(_VECTORS[node.text]), tuple(_VECTORS[PAGE_TITLES[102]])
    )
    actual_score = scored[0][0]
    print(f"What a title-ONLY embedding would have scored: {title_only_score:.3f}")
    print(f"What the title+summary embedding actually scored: {actual_score:.3f}")
    assert actual_score > title_only_score, (
        "the richer title+summary signal should score higher here than title alone would have"
    )
    print("\nPASS: the summary text is genuinely part of what gets embedded and scored.")


def scenario_3_disk_cache_hits_and_invalidates_correctly():
    print("\n" + "=" * 78)
    print("SCENARIO 3: the persistent embedding cache avoids re-encoding a")
    print("            string it's already seen, and re-encodes once it changes")
    print("=" * 78)

    cache_path = _with_temp_cache_file()
    fake_model = _FakeSentenceTransformer()

    with patch.object(cd, "_get_model", return_value=fake_model), \
         patch.object(cd, "EMBED_CACHE_PATH", cache_path):
        v1 = cd._embed_cached("Enfra Pricing Plans")
        calls_after_first = len(fake_model.encode_calls)
        v2 = cd._embed_cached("Enfra Pricing Plans")  # same string again
        calls_after_second = len(fake_model.encode_calls)

        assert v1 == v2
        assert calls_after_second == calls_after_first, (
            "encoding the exact same string twice should hit the in-process "
            "lru_cache and never call the model a second time"
        )

        # Simulate "a fresh process": flush what we have to disk (normally
        # atexit's job), then wipe BOTH the in-process lru_cache AND the
        # in-memory disk-cache dict itself - so the only way the next call
        # can avoid re-encoding is by actually reading cache_path back off
        # disk, not by coasting on a dict that happened to still be warm.
        cd._flush_embed_cache_disk()
        cd._embed_cached.cache_clear()
        cd._embed_cache_disk.clear()
        cd._embed_cache_loaded = False  # force a real reload from disk
        v3 = cd._embed_cached("Enfra Pricing Plans")
        calls_after_reload = len(fake_model.encode_calls)
        assert v3 == v1
        assert calls_after_reload == calls_after_first, (
            "after an in-process cache clear, the SAME string should be served "
            "from the on-disk cache, not re-encoded"
        )

        # A genuinely different string must still be a real cache miss.
        cd._embed_cached("Enfra Pricing Plans. Monthly and annual pricing tiers for the Enfra platform.")
        calls_after_new_string = len(fake_model.encode_calls)
        assert calls_after_new_string == calls_after_reload + 1, (
            "a different string must still trigger a real model call"
        )

    os.unlink(cache_path)
    print("\nPASS: persistent cache hits on an unchanged string across a simulated "
          "process restart, and still misses correctly on a genuinely new string.")


def scenario_4_vectorized_scoring_matches_naive_per_pair_scoring():
    print("\n" + "=" * 78)
    print("SCENARIO 4: numpy-batched scoring gives IDENTICAL results to the")
    print("            original per-pair _cosine_similarity - pure perf change")
    print("=" * 78)

    _with_temp_cache_file()
    fake_model = _FakeSentenceTransformer()

    with patch.object(cd, "_get_model", return_value=fake_model), \
         patch.object(cd, "get_or_generate_summary", side_effect=_fake_get_or_generate_summary):
        scored = cd._score_all_pages(ZOHO_NODE, _FakeWP(PAGES), PAGE_TITLES)

        node_vec = cd._embed_cached(ZOHO_NODE.text)
        node_text_lower = ZOHO_NODE.text.lower()
        naive = {}
        for page in PAGES:
            pid = page["id"]
            title = PAGE_TITLES[pid]
            summary = _FAKE_SUMMARIES[pid]
            embed_text = cd._page_embedding_text(title, summary)
            page_vec = cd._embed_cached(embed_text)
            semantic = cd._cosine_similarity(node_vec, page_vec)
            lexical = cd._lexical_overlap(title, node_text_lower)
            naive[pid] = semantic + cd.LEXICAL_BONUS_WEIGHT * lexical

    by_id = {pid: score for score, pid, *_ in scored}
    for pid in naive:
        print(f"  post_id={pid}: vectorized={by_id[pid]:.6f}  naive={naive[pid]:.6f}")
        assert abs(by_id[pid] - naive[pid]) < 1e-5, f"mismatch for post_id={pid}"

    print("\nPASS: vectorized batch scoring is numerically identical to naive per-pair scoring.")


def scenario_5_threshold_and_top_k_actually_cut_the_list():
    print("\n" + "=" * 78)
    print("SCENARIO 5: MIN_SIMILARITY and top_k actually filter/cap the result")
    print("=" * 78)

    # Deliberately just the Zoho page and the unrelated pricing page here
    # (not the content-refresh page too) - that one's fake vectors were
    # crafted for scenario 2's own node text, and happens to share enough
    # generic words ("content", "refresh") with THIS node's text to
    # outscore the real match, which would make this scenario about an
    # artifact of the fixture instead of about threshold/top_k behavior.
    pages = [PAGES[0], PAGES[2]]
    titles = {900: PAGE_TITLES[900], 500: PAGE_TITLES[500]}

    _with_temp_cache_file()
    fake_model = _FakeSentenceTransformer()

    with patch.object(cd, "_get_model", return_value=fake_model), \
         patch.object(cd, "get_or_generate_summary", side_effect=_fake_get_or_generate_summary):
        full = cd.get_candidates(ZOHO_NODE, _FakeWP(pages), titles, top_k=10)
        capped = cd.get_candidates(ZOHO_NODE, _FakeWP(pages), titles, top_k=1)

    returned_ids = {c.target_post_id for c in full}
    print(f"\nWith no effective cap: {returned_ids}")
    assert 500 not in returned_ids, "the unrelated pricing page must be dropped by MIN_SIMILARITY"
    assert 900 in returned_ids, "the real Zoho match must survive filtering"

    print(f"With top_k=1: {[c.target_post_id for c in capped]}")
    assert len(capped) == 1
    assert capped[0].target_post_id == 900, "top_k=1 must keep the HIGHEST-scoring match"
    print("\nPASS: threshold drops the irrelevant page, top_k caps and keeps the best match.")


def scenario_6_context_window_rescues_a_referring_node():
    print("\n" + "=" * 78)
    print("SCENARIO 6: a node with NOTHING distinctive on its own gets rescued")
    print("            once its immediate neighbor's context is included")
    print("=" * 78)

    # node_a introduces "Zoho Projects integration" explicitly (same text
    # as ZOHO_NODE). node_b immediately follows it and only refers back to
    # "it" - on its own, node_b has zero lexical overlap with the Zoho
    # page's title and (per its fake vector below) zero semantic score
    # either. This is exactly the "...this integration..." case the
    # context window exists for.
    node_a = ZOHO_NODE
    node_b_text = "It also saves a lot of manual effort, especially for busy teams."
    node_b = LinkableNode(node_id="n2", text=node_b_text, tag_name="p")
    all_nodes = [node_a, node_b]

    combined_text = f"{node_a.text} {node_b_text}"
    _VECTORS[node_b_text] = (0.0, 0.0, 0.0, 1.0)  # orthogonal to the Zoho page, same as the pricing page
    # Same marginal semantic score as scenario 1's standalone Zoho node -
    # the point here is that node_b ALONE would never have been embedded
    # with this text at all; only the WINDOWED query is.
    _VECTORS[combined_text] = (0.3, 0.9539392, 0.0, 0.0)

    _with_temp_cache_file()
    fake_model = _FakeSentenceTransformer()

    with patch.object(cd, "_get_model", return_value=fake_model), \
         patch.object(cd, "get_or_generate_summary", side_effect=_fake_get_or_generate_summary):
        isolated = cd.get_candidates(node_b, _FakeWP([PAGES[0]]), {900: PAGE_TITLES[900]})
        windowed = cd.get_candidates(node_b, _FakeWP([PAGES[0]]), {900: PAGE_TITLES[900]}, all_nodes_in_order=all_nodes)

    print(f"\nnode_b scored in isolation: {[c.target_post_id for c in isolated]} (expected: none)")
    print(f"node_b scored with its preceding neighbor in the window: {[c.target_post_id for c in windowed]} (expected: [900])")
    assert isolated == [], "node_b alone has nothing to match on and must be dropped"
    assert len(windowed) == 1 and windowed[0].target_post_id == 900, (
        "widening the query with node_a's text should have rescued the real match"
    )
    print("\nPASS: the context window correctly rescues a node that only makes sense "
          "next to its neighbor, without ever attaching the match to the wrong node_id.")


if __name__ == "__main__":
    scenario_1_lexical_bonus_rescues_weak_semantic_match()
    scenario_2_summary_text_actually_affects_the_score()
    scenario_3_disk_cache_hits_and_invalidates_correctly()
    scenario_4_vectorized_scoring_matches_naive_per_pair_scoring()
    scenario_5_threshold_and_top_k_actually_cut_the_list()
    scenario_6_context_window_rescues_a_referring_node()
    print("\nAll offline candidate-filter mechanics tests passed.")