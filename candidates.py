"""
candidates.py
=============
STEP 2 from the theory: the candidate generator.

Runs BEFORE any LLM call. For each LinkableNode, produces a short shortlist
of real, existing pages that are plausibly relevant. The LLM will only ever
be allowed to pick target_post_id values from this list - it never gets to
invent one.

REAL VERSION (no more keyword-overlap mock): uses `sentence-transformers`
with the `all-MiniLM-L6-v2` model - the most widely used local embedding
model for exactly this kind of short-text similarity task. No API key
needed, runs fully offline once the model is downloaded once (~80MB,
cached locally by the library after the first run).

How it works, end to end:
  1. Embed the node's paragraph text into a vector (list of numbers that
     represents its *meaning*, not just its words).
  2. Embed every candidate page's title the same way.
  3. Compare vectors with cosine similarity - a score from -1 to 1 saying
     how close in meaning two pieces of text are, regardless of whether
     they share literal words. ("New users setting up their profile" and
     "Account Setup Guide" score highly here even with zero shared words -
     this is the actual upgrade over the old keyword-overlap mock.)
  4. Keep only matches above MIN_SIMILARITY, return the top_k highest.

NOTE ON RUNNING THIS: the model download requires reaching
huggingface.co. If you're running this inside a network-locked sandbox
(like the one this pipeline was originally prototyped in), that download
will be blocked. It will work normally on an unrestricted machine (e.g.
your own laptop) - `pip3 install sentence-transformers` then just run it;
the first call downloads and caches the model automatically.
"""

from __future__ import annotations
from typing import List, Dict
from functools import lru_cache

from models import Candidate, LinkableNode
from wp_client import WordPressClient

# Cosine similarity threshold below which a candidate is considered
# "not actually relevant" and dropped rather than force-fed to the LLM.
# 0.35-0.4 is a reasonable starting point for MiniLM on short text;
# tune this against real content once you have example data.
MIN_SIMILARITY = 0.35


@lru_cache(maxsize=1)
def _get_model():
    """
    Loads the embedding model once and reuses it for the whole process
    (loading it is the slow part - encoding individual strings afterward
    is fast). lru_cache(maxsize=1) turns this into a lazy singleton: the
    first call loads the model, every call after reuses the same instance.
    """
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


@lru_cache(maxsize=4096)
def _embed_cached(text: str):
    """
    Per-string embedding cache. Page titles in particular get re-embedded
    on every get_candidates() call (once per node) without this - caching
    by the exact string means each distinct title/node text is only ever
    embedded once per process, no matter how many nodes/posts you run.
    Returns a tuple (not a numpy array) so it's hashable for lru_cache.
    """
    model = _get_model()
    vector = model.encode(text, normalize_embeddings=True)
    return tuple(vector.tolist())


def _cosine_similarity(vec_a: tuple, vec_b: tuple) -> float:
    """
    Both vectors are already L2-normalized (normalize_embeddings=True
    above), so cosine similarity collapses to a plain dot product -
    cheaper than computing norms every time.
    """
    return sum(a * b for a, b in zip(vec_a, vec_b))


def get_candidates(
    node: LinkableNode,
    wp: WordPressClient,
    page_titles: Dict[int, str],   # post_id -> title (in production: from your page index)
    top_k: int = 3,
) -> List[Candidate]:
    """
    Returns up to top_k real pages semantically relevant to this node's
    text. This is the ONLY place candidate URLs get "discovered" - and
    they come straight from wp.list_candidate_pages(), i.e. from
    WordPress itself, never invented.
    """
    node_vector = _embed_cached(node.text)

    scored = []
    for page in wp.list_candidate_pages():
        pid = page["id"]
        title = page_titles.get(pid, "")
        if not title:
            continue

        title_vector = _embed_cached(title)
        similarity = _cosine_similarity(node_vector, title_vector)

        if similarity >= MIN_SIMILARITY:
            scored.append((similarity, pid, title, page["url"]))

    scored.sort(reverse=True, key=lambda x: x[0])

    return [
        Candidate(target_post_id=pid, title=title, url=url)
        for _, pid, title, url in scored[:top_k]
    ]