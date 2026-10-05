"""
candidates.py
=============
STEP 2 from the theory: the candidate generator.

Runs BEFORE any LLM call. For each LinkableNode, produces a short shortlist
of real, existing pages that are plausibly relevant. The LLM will only ever
be allowed to pick target_post_id values from this list - it never gets to
invent one.

v2 - PROMOTED FROM "DEAD-LINK-REPAIR-ONLY" TO THE MAIN FILTER FOR LARGE
SITES. Originally get_candidates() was only ever used by link_health.py's
deterministic dead-link repair - pipeline.py always sent the LLM
get_all_candidates()'s full, unscored inventory so cosine similarity never
touched the actual interlinking decision (see that function's docstring).
That's fine for Enfra's own ~20 posts, but it means the full page inventory
- title, url, and a per-page LLM-written summary - goes into every single
LLM call's prompt. For a site with hundreds or thousands of posts, that's
both a real token-cost problem and, past a model's context window, not
even possible. pipeline.py now switches to THIS function once a site's
candidate pool crosses CANDIDATE_POOL_FILTER_THRESHOLD (see its own
docstring) - so this file's filtering quality now directly gates what the
LLM gets to see and reason about, not just a secondary deterministic path.
That's why it got three real upgrades over the original cosine-only
version, in order of how much they actually moved the needle (see
test_candidate_filter_tuning.py for the eval that justifies each one):

  1. EMBED title + SUMMARY, not just title. A title is often too short/
     generic to carry real topical signal ("Getting Started" tells you
     almost nothing); the page_summarizer.py summary - already generated
     and cached for every candidate page regardless, since get_all_
     candidates() needed it anyway for Candidate.excerpt - is a much
     richer, purpose-written description of what a page actually covers
     right now. Using it costs nothing extra: no new LLM calls, because
     it's the same cached summary either code path already needed.

  2. A LEXICAL-OVERLAP bonus on top of the semantic score. Proper nouns
     and product names (the motivating "Zoho Projects integration" case -
     see test_agentic_flow.py's docstring) often don't embed
     distinctively - MiniLM may not place "Zoho" meaningfully closer to
     a page titled "Zoho Projects Integration for Enfra" than to an
     unrelated page, because it has no real-world sense of what "Zoho"
     specifically denotes. A page whose title's distinctive words
     literally appear in the node's own text is extra evidence a pure
     embedding score can miss, so it's blended in rather than relied on
     alone (a lexical-only score would overfit to exact wording and
     miss genuine paraphrases - this is deliberately a BLEND, not a
     replacement).

  3. A DISK-PERSISTENT, content-hash-keyed embedding cache, plus
     numpy-vectorized scoring. The previous version's @lru_cache was
     per-PROCESS only, so every separate `python3 run_x.py` / pipeline
     invocation re-embedded every candidate page's title from a cold
     cache. For a few posts this plus the model-load cost is
     unnoticeable; for a large candidate pool, re-embedding its whole
     inventory on every post refresh is pure waste, since the same
     page's title+summary string doesn't change between runs unless the
     page's content actually changed. Keying by a hash of the exact
     embedded string - same pattern as page_summarizer.py's content-hash
     cache - makes this a correctness-preserving cache: a different
     string (page edited, summary regenerated) always gets a fresh
     embedding. Scoring itself is one batched numpy matrix-vector
     product against all cached page vectors, not a per-page Python
     loop and function call - the part that actually matters once a
     pool is in the hundreds/thousands rather than tens.

  4. CONTEXT-WINDOW RETRIEVAL. Scoring a node against page titles using
     ONLY that node's own text misses a common case: a specific name or
     feature gets introduced in one sentence/paragraph and only referred
     back to ("...this integration...", "it also supports...") in the
     next one - looked at alone, the referring node has nothing
     distinctive to match on, semantically or lexically. get_candidates()
     now optionally takes `all_nodes_in_order` (the full post's nodes,
     e.g. pipeline.py's `parsed.nodes`) and widens the RETRIEVAL QUERY
     (not the node itself, and not what the LLM is told to edit - see
     _context_window_text) to include a small, structure-aware window of
     neighboring nodes. The candidate shortlist returned is still only
     ever for that one original node_id.

HOW IT WORKS, end to end, per node:
  1. Build the retrieval query: this node's own text, widened with a
     small window of its immediate neighbors (point 4 above) if the
     caller provided the full node list - otherwise just this node's text.
  2. Embed that query into a vector.
  3. For every real candidate page: get its (cached) LLM summary, embed
     "title. summary" (cached on disk by content hash), compute cosine
     similarity against the query vector, add a lexical-overlap bonus for
     any of the title's distinctive words that appear verbatim in the
     query text.
  4. Keep matches whose BLENDED score clears MIN_SIMILARITY, return the
     top_k highest - attached to the ORIGINAL node_id, regardless of how
     wide the query window was.

NOTE ON RUNNING THIS: the model download requires reaching
huggingface.co. If you're running this inside a network-locked sandbox
(like the one this pipeline was originally prototyped in), that download
will be blocked. It will work normally on an unrestricted machine (e.g.
your own laptop) - `pip3 install sentence-transformers` then just run it;
the first call downloads and caches the model automatically.
"""

from __future__ import annotations
import atexit
import hashlib
import json
import os
import re
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

from models import Candidate, LinkableNode
from wp_client import WordPressClient
from page_summarizer import get_or_generate_summary

# ---------------------------------------------------------------------------
# Tunable knobs - all overridable via env var so a deployment can retune
# without a code change. Defaults below are the winners from
# test_candidate_filter_tuning.py's sweep over a labeled eval set (not just
# eyeballed) - see that file for the actual precision/recall numbers behind
# each one.
# ---------------------------------------------------------------------------

# Blended-score threshold below which a candidate is dropped rather than
# force-fed to the LLM.
#
# LOWERED from 0.38 to 0.30 (2026-10): 0.38 was tuned against a 5-case
# hand-written placeholder eval set, on the BASE model only, BEFORE the
# run_live_demo.py pagination bug was found and fixed (see that file's
# docstring) - at the time it was tuned, ~97.6% of a large site's real
# candidate pool was never even reaching this filter, so the threshold was
# effectively only ever tested against a tiny, artificially easy pool. Now
# that the real pool is actually visible, a stricter cutoff risks dropping
# genuinely good matches before the LLM ever sees them - the exact
# complaint that triggered this change ("the llm skipped a lot of anchors
# that otherwise a human has inserted"). Lowering this trades some precision
# (a few more borderline candidates reach the LLM) for recall (fewer good
# matches get silently filtered out upstream of the LLM's own judgment,
# which is a stronger filter anyway - see llm_proposer_gemini.py's prompt).
# Re-tune for real once training_data_to_eval_cases.py + tune_candidate_
# filter.py are run against the real harvested dataset instead of the old
# placeholder cases.
MIN_SIMILARITY = float(os.environ.get("CANDIDATES_MIN_SIMILARITY", "0.30"))

# How many top-scoring candidates to keep per node.
#
# RAISED from 5 to 15 (2026-10), same reasoning as MIN_SIMILARITY above: a
# narrow top_k=5 means a genuinely relevant page ranked 6th-15th by
# similarity never even gets OFFERED to the LLM, no matter how good the
# LLM's own judgment is. Widening this shifts more of the actual relevance
# decision onto the LLM (which sees real excerpts, not just a similarity
# score) and away from the embedding step, which is the right division of
# labor now that get_candidates() is feeding a large real pool instead of a
# handful of dead-link-repair candidates.
DEFAULT_TOP_K = int(os.environ.get("CANDIDATES_TOP_K", "15"))

# blended_score = cosine_similarity + LEXICAL_BONUS_WEIGHT * lexical_overlap
#
# Deliberately an ADD-ON bonus on top of the semantic score, not a
# weighted average of the two (same shape as the proven heuristic already
# in candidates_agentic_groq.py's _search_pages_impl, just proportional to
# OVERLAP FRACTION instead of a flat +0.25 for any substring hit - partial
# credit for a partial match, rather than all-or-nothing). A weighted
# AVERAGE was tried first and rejected: at LEXICAL_WEIGHT=0.2 it caps the
# lexical contribution at 0.2 total, which can never by itself clear
# MIN_SIMILARITY=0.38 - i.e. it could never actually rescue the exact
# case it exists for. As an add-on bonus, a title that shares most of its
# distinctive words with the node's text can tip an otherwise-marginal
# semantic score over the threshold, which is the actual job (see
# test_candidates_filter.py scenario 1) - while a page with ZERO semantic
# relevance still can't be rescued by keyword overlap alone once
# LEXICAL_BONUS_WEIGHT < MIN_SIMILARITY, which is intentional: pure
# keyword matching with no semantic plausibility at all is exactly the
# old mock behavior this module was built to move past (see module
# docstring's "REAL VERSION" framing).
LEXICAL_BONUS_WEIGHT = float(os.environ.get("CANDIDATES_LEXICAL_BONUS_WEIGHT", "0.25"))

# Words shorter than this are too generic to count as "distinctive" for the
# lexical-overlap bonus (stopword-ish short words would otherwise make
# nearly every candidate look like a lexical match).
_MIN_LEXICAL_WORD_LEN = 4


# ---------------------------------------------------------------------------
# Embedding model - configurable so a fine-tuned model (see
# finetune_candidates_model.py) or a different base model entirely (e.g.
# "BAAI/bge-small-en-v1.5") can be swapped in with an env var, no code
# change. Accepts anything sentence-transformers' SentenceTransformer(...)
# accepts: a model name from the HF hub, OR a local directory path (what
# finetune_candidates_model.py's OUTPUT_DIR produces).
# ---------------------------------------------------------------------------

CANDIDATES_EMBEDDING_MODEL = os.environ.get("CANDIDATES_EMBEDDING_MODEL", "all-MiniLM-L6-v2")


@lru_cache(maxsize=1)
def _get_model():
    """
    Loads the embedding model once and reuses it for the whole process
    (loading it is the slow part - encoding individual strings afterward
    is fast). lru_cache(maxsize=1) turns this into a lazy singleton: the
    first call loads the model, every call after reuses the same instance.
    """
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(CANDIDATES_EMBEDDING_MODEL)


# ---------------------------------------------------------------------------
# Disk-persistent embedding cache, keyed by sha256(text) - see module
# docstring point 3. Deliberately separate from page_summarizer.py's
# post_id-keyed cache: this one is keyed by the exact embedded STRING, so
# it also naturally de-dupes identical title+summary text across different
# post_ids, and it's blind to *why* a string changed (summary regenerated,
# title edited) - any change just produces a cache miss and a fresh
# embedding, which is exactly the correctness property a content-addressed
# cache is supposed to give you for free.
# ---------------------------------------------------------------------------

EMBED_CACHE_PATH = os.path.join(os.path.dirname(__file__), "embedding_cache.json")

_embed_cache_disk: Dict[str, List[float]] = {}
_embed_cache_loaded = False
_embed_cache_dirty = False

_model_identity_cached: Optional[str] = None


def _model_identity() -> str:
    """
    A string that changes whenever the ACTUAL embedding model changes -
    not just whenever CANDIDATES_EMBEDDING_MODEL's string value changes.
    For a Hugging Face model name (e.g. "all-MiniLM-L6-v2"), the name
    alone is enough - those are immutable by convention. For a LOCAL
    DIRECTORY (what finetune_candidates_model.py's OUTPUT_DIR produces),
    the path alone is NOT enough: retraining overwrites that same
    directory with new weight files, so the path string is identical
    before and after retraining even though the model itself is
    completely different. Folding in the directory's most recent
    modification time catches that case - a fresh training run touches
    every file it writes, bumping this value and busting the cache.
    Cached for the process lifetime (mtimes don't change mid-run).
    """
    global _model_identity_cached
    if _model_identity_cached is not None:
        return _model_identity_cached

    identity = CANDIDATES_EMBEDDING_MODEL
    if os.path.isdir(CANDIDATES_EMBEDDING_MODEL):
        try:
            latest_mtime = max(
                os.path.getmtime(os.path.join(root, fname))
                for root, _, files in os.walk(CANDIDATES_EMBEDDING_MODEL)
                for fname in files
            )
            identity = f"{CANDIDATES_EMBEDDING_MODEL}@{latest_mtime}"
        except (OSError, ValueError):
            # Empty/unreadable directory - fall back to the bare path
            # rather than crashing; worst case is the old staleness bug,
            # not a new failure mode.
            pass

    _model_identity_cached = identity
    return identity


def _load_embed_cache_disk() -> None:
    global _embed_cache_disk, _embed_cache_loaded
    if _embed_cache_loaded:
        return
    _embed_cache_loaded = True
    if not os.path.exists(EMBED_CACHE_PATH):
        return
    try:
        with open(EMBED_CACHE_PATH) as f:
            _embed_cache_disk = json.load(f)
    except (json.JSONDecodeError, OSError):
        # A corrupted/partial cache file should never take down the
        # pipeline - treat it as empty and let it get rebuilt below.
        _embed_cache_disk = {}


def _flush_embed_cache_disk() -> None:
    """
    Writes the cache to disk exactly once per process, at exit, rather
    than on every cache miss. Saving a (potentially large) JSON blob after
    every single newly-seen string would turn embedding a fresh inventory
    of N pages into O(N) full-file rewrites; registering this with atexit
    instead means the write cost is paid once, however many pages were
    embedded this run.
    """
    global _embed_cache_dirty
    if not _embed_cache_dirty:
        return
    try:
        with open(EMBED_CACHE_PATH, "w") as f:
            json.dump(_embed_cache_disk, f)
    except OSError:
        # Best-effort persistence - losing the cache just means the next
        # run re-embeds from scratch, never a crash.
        pass
    _embed_cache_dirty = False


atexit.register(_flush_embed_cache_disk)


@lru_cache(maxsize=8192)
def _embed_cached(text: str) -> tuple:
    """
    Per-string embedding, cached both in-process (lru_cache, for repeat
    calls within one run) and on disk (for repeat calls ACROSS runs/
    processes - see module docstring point 3). Returns a tuple (not a
    numpy array) so it stays hashable for lru_cache; the disk cache stores
    plain lists since JSON has no tuple type.
    """
    global _embed_cache_dirty
    _load_embed_cache_disk()

    # The key includes WHICH MODEL produced it, not just the text - two
    # different models (the stock MiniLM vs. a fine-tuned one, or a
    # completely different base model) produce embeddings in different,
    # mutually meaningless vector spaces. Without this, swapping
    # CANDIDATES_EMBEDDING_MODEL would silently serve the OLD model's
    # cached vector for a text string it already happened to see,
    # corrupting every score it's used in - same bug class
    # page_summarizer.py's cache already guards against for provider
    # switches (see that file's "provider mismatch" comment).
    #
    # BUT the model identity can't be just the CANDIDATES_EMBEDDING_MODEL
    # string when it's a local directory path (e.g.
    # finetune_candidates_model.py's OUTPUT_DIR) - retraining overwrites
    # that SAME path with new weights, so the path string alone doesn't
    # change, and this cache would keep serving pre-retraining vectors
    # forever (confirmed: this exact bug made a freshly-retrained model
    # reproduce its predecessor's output byte-for-byte - the new weights
    # loaded into memory but every embed() call short-circuited on a
    # cache hit before ever touching them). _model_identity() below
    # folds in the directory's own last-modified time for a local path,
    # so retraining naturally busts the cache with no manual cleanup.
    key = hashlib.sha256(f"{_model_identity()}::{text}".encode("utf-8")).hexdigest()
    cached = _embed_cache_disk.get(key)
    if cached is not None:
        return tuple(cached)

    model = _get_model()
    vector = model.encode(text, normalize_embeddings=True).tolist()
    _embed_cache_disk[key] = vector
    _embed_cache_dirty = True
    return tuple(vector)


def _cosine_similarity(vec_a: tuple, vec_b: tuple) -> float:
    """
    Both vectors are already L2-normalized (normalize_embeddings=True
    above), so cosine similarity collapses to a plain dot product -
    cheaper than computing norms every time. Kept for the single-pair
    callers elsewhere in the codebase (e.g. candidates_agentic*.py's
    search tool); get_candidates() itself now scores in bulk via numpy -
    see _score_all_pages below.
    """
    return sum(a * b for a, b in zip(vec_a, vec_b))


# ---------------------------------------------------------------------------
# Lexical-overlap bonus - see module docstring point 2.
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9]+")


def _distinctive_words(text: str) -> set:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) >= _MIN_LEXICAL_WORD_LEN}


def _lexical_overlap(title: str, node_text_lower: str) -> float:
    """
    Fraction (0..1) of TITLE's own distinctive words that appear verbatim
    somewhere in the node's text. Proportional rather than all-or-nothing:
    a title that's 3/4 echoed in the node text is still a strong signal
    even if one word (often the most generic one) doesn't literally
    recur. Returns 0.0 for a title with no distinctive words at all
    rather than dividing by zero.
    """
    title_words = _distinctive_words(title)
    if not title_words:
        return 0.0
    hits = sum(1 for w in title_words if w in node_text_lower)
    return hits / len(title_words)


def _page_embedding_text(title: str, summary: str) -> str:
    """
    What actually gets embedded for a page - see module docstring point 1
    for why this is title+summary, not title alone.
    """
    summary = (summary or "").strip()
    if not summary:
        return title
    return f"{title}. {summary}"


# ---------------------------------------------------------------------------
# Context-window grouping for RETRIEVAL ONLY - point 4 on top of the three
# in the module docstring. Doesn't change node granularity anywhere else in
# the pipeline: parser.py still produces one node per paragraph/list-item/
# heading, the LLM still only ever edits ONE node_id, and the patcher still
# only ever touches that one DOM tag. All this changes is the TEXT used to
# go looking for candidates for a given node.
#
# WHY: scoring a node against page titles using ONLY that node's own text
# misses a real, common case - a specific name or feature gets introduced
# in one sentence/paragraph and then only referred back to ("...this
# integration...", "it also supports...") in the next one. Looked at in
# isolation, the referring node has nothing distinctive to match on at
# all - not semantically, not lexically. Widening the query to include a
# small window of neighboring nodes gives both the embedding and the
# lexical-overlap bonus the actual antecedent to work with.
# ---------------------------------------------------------------------------

# How many neighboring nodes (in document order) to pull in on each side.
# 1 before + 1 after + the node itself = a window of up to 3, which is
# "2-3 nodes clubbed together" at default settings - matching normal prose
# rhythm (a claim, then an example/elaboration) without dragging in a
# whole unrelated section.
NODE_CONTEXT_WINDOW_BEFORE = int(os.environ.get("CANDIDATES_CONTEXT_WINDOW_BEFORE", "1"))
NODE_CONTEXT_WINDOW_AFTER = int(os.environ.get("CANDIDATES_CONTEXT_WINDOW_AFTER", "1"))

_HEADING_TAGS = {"h2", "h3", "h4", "h5", "h6"}


def _context_window_text(node: LinkableNode, all_nodes_in_order: Optional[List[LinkableNode]]) -> str:
    """
    Builds the text actually used for RETRIEVAL scoring of this node: the
    node's own text, plus a small window of its immediate neighbors in
    document order (see constants above). Falls back to just node.text if
    `all_nodes_in_order` is None/empty or doesn't actually contain this
    node (e.g. a caller - link_health.py's dead-link path, an older test -
    never threaded it through) - that's exactly the pre-this-feature
    behavior, so every existing call site keeps working unchanged.

    STRUCTURE-AWARE, not just index-aware - this is the "based on html
    structure" part: walking BACKWARD stops as soon as it hits a heading,
    but still includes that heading, because a heading describes what
    comes AFTER it, not what came before - crossing past one backward
    would pull in a different section's topic by mistake. Walking FORWARD
    stops BEFORE a heading (never includes it) for the same reason in
    reverse: a heading just after this node belongs to the NEXT section,
    not this one.
    """
    if not all_nodes_in_order:
        return node.text

    index_by_id = {n.node_id: i for i, n in enumerate(all_nodes_in_order)}
    idx = index_by_id.get(node.node_id)
    if idx is None:
        return node.text

    before: List[LinkableNode] = []
    i = idx - 1
    while i >= 0 and len(before) < NODE_CONTEXT_WINDOW_BEFORE:
        neighbor = all_nodes_in_order[i]
        before.append(neighbor)
        if neighbor.tag_name in _HEADING_TAGS:
            break  # include this heading, then stop - see docstring
        i -= 1
    before.reverse()

    after: List[LinkableNode] = []
    i = idx + 1
    while i < len(all_nodes_in_order) and len(after) < NODE_CONTEXT_WINDOW_AFTER:
        neighbor = all_nodes_in_order[i]
        if neighbor.tag_name in _HEADING_TAGS:
            break  # a heading here starts the NEXT section - don't include it
        after.append(neighbor)
        i += 1

    window_nodes = before + [node] + after
    return " ".join(n.text for n in window_nodes if n.text)


# ---------------------------------------------------------------------------
# Bulk, vectorized scoring - see module docstring point 3.
# ---------------------------------------------------------------------------

def _score_all_pages(
    node: LinkableNode,
    wp: WordPressClient,
    page_titles: Dict[int, str],
    all_nodes_in_order: Optional[List[LinkableNode]] = None,
    exclude_post_id: Optional[int] = None,
) -> List[Tuple[float, int, str, str, Dict]]:
    """
    Scores every real candidate page against this node in one batched
    numpy operation, rather than a Python loop computing one dot product
    per page. Returns (blended_score, post_id, title, url, raw_page_dict)
    tuples, UNFILTERED and UNSORTED - callers apply MIN_SIMILARITY/top_k.

    `all_nodes_in_order`, when given, is used to build a wider RETRIEVAL
    query via _context_window_text() above - the returned candidates are
    still exactly this one node's shortlist; only what gets searched FOR
    changes.

    `exclude_post_id`, when given, drops that one page from the candidate
    pool entirely, before scoring - see get_candidates()'s docstring for
    why this matters: wp.list_candidate_pages() returns EVERY post,
    including the one currently being refreshed, and nothing upstream of
    this ever filtered that out. A generic intro/conclusion/FAQ paragraph
    often reads as the single best semantic match for the post's OWN
    title+summary (it's restating the post's own topic, after all) -
    confirmed directly against a real run where 34 of 60 rejections
    (57%) were "Proposal links a post to itself", heavily concentrated in
    the first and last stretches of the post. Since the LLM is only
    allowed one proposal per node, a node that spends its one shot on a
    self-link gets NOTHING, with no fallback to the next-best real page -
    this is the actual, confirmed cause of real recall being clustered in
    the middle of a post and nearly absent at the start/end.
    """
    query_text = _context_window_text(node, all_nodes_in_order)
    node_vector = np.array(_embed_cached(query_text), dtype=np.float32)
    node_text_lower = query_text.lower()

    pages = []
    page_vectors = []
    lexical_scores = []
    for page in wp.list_candidate_pages():
        pid = page["id"]
        if exclude_post_id is not None and pid == exclude_post_id:
            continue
        title = page_titles.get(pid, "")
        if not title:
            continue

        summary = get_or_generate_summary(
            post_id=pid, title=title, content_html=page.get("content", ""),
            wp_fallback_excerpt=page.get("excerpt", ""),
        )
        embed_text = _page_embedding_text(title, summary)
        page_vectors.append(_embed_cached(embed_text))
        lexical_scores.append(_lexical_overlap(title, node_text_lower))
        pages.append((pid, title, page["url"], page, summary))

    if not pages:
        return []

    # One (n_pages, dim) matrix, one matrix-vector product -> n_pages
    # cosine similarities at once. Vectors are already L2-normalized, so
    # this dot product IS the cosine similarity (same shortcut
    # _cosine_similarity takes per-pair above).
    matrix = np.array(page_vectors, dtype=np.float32)
    semantic_scores = matrix @ node_vector

    scored = []
    for (pid, title, url, page, summary), semantic, lexical in zip(
        pages, semantic_scores.tolist(), lexical_scores
    ):
        blended = semantic + LEXICAL_BONUS_WEIGHT * lexical
        scored.append((blended, pid, title, url, page))
    return scored


def get_candidates(
    node: LinkableNode,
    wp: WordPressClient,
    page_titles: Dict[int, str],
    top_k: int = DEFAULT_TOP_K,
    all_nodes_in_order: Optional[List[LinkableNode]] = None,
    exclude_post_id: Optional[int] = None,
) -> List[Candidate]:
    """
    Returns up to top_k real pages semantically (+ lexically) relevant to
    this node's text. This is the ONLY place candidate URLs get
    "discovered" - and they come straight from wp.list_candidate_pages(),
    i.e. from WordPress itself, never invented.

    `all_nodes_in_order`: the full post's nodes in document order (e.g.
    pipeline.py's `parsed.nodes`), OPTIONAL and purely additive - pass it
    to widen this node's retrieval query with a small window of its
    neighbors (see _context_window_text). The candidates returned are
    still only ever for THIS node_id; omitting it reproduces the exact
    node-in-isolation behavior from before this feature existed.

    `exclude_post_id`: pass the id of the post currently being refreshed
    (pipeline.py's post_id) so it never appears in its own candidate list -
    see _score_all_pages' docstring for why this is a real, confirmed bug
    fix, not a defensive nice-to-have. Optional and defaults to None
    (old behavior) so every existing call site/test that doesn't know
    about a "current post" (link_health.py's dead-link repair path
    already passes it via pipeline.py; a standalone test building its own
    fake WordPressClient keeps working unchanged).
    """
    scored = _score_all_pages(node, wp, page_titles, all_nodes_in_order, exclude_post_id=exclude_post_id)
    scored = [s for s in scored if s[0] >= MIN_SIMILARITY]
    scored.sort(reverse=True, key=lambda x: x[0])

    return [
        Candidate(
            target_post_id=pid, title=title, url=url,
            excerpt=get_or_generate_summary(
                post_id=pid, title=title, content_html=page.get("content", ""),
                wp_fallback_excerpt=page.get("excerpt", ""),
            ),
        )
        for _, pid, title, url, page in scored[:top_k]
    ]


def get_all_candidates(
    wp: WordPressClient,
    page_titles: Dict[int, str],
    exclude_post_id: Optional[int] = None,
) -> List[Candidate]:
    """
    The full, real candidate list - every page WordPress reports, no
    embedding, no scoring, no MIN_SIMILARITY cutoff, no top_k. Same list
    for every node, since nothing here depends on node.text at all.

    This is what "the decision rests with the LLM" actually requires: if
    get_candidates() pre-filters to a shortlist before the LLM ever sees
    the node, the LLM was never really the one deciding relevance - cosine
    similarity already made that call upstream. This function hands over
    the real universe of pages and lets the LLM's own judgment (in
    llm_proposer_gemini.py's prompt) do 100% of the relevance filtering.

    Only sane at small-to-medium candidate-pool sizes, since the whole
    list goes into every node's prompt (fine at Enfra's ~20 real posts).
    Past CANDIDATE_POOL_FILTER_THRESHOLD, pipeline.py switches to
    get_candidates() per node instead - see pipeline.py's docstring - so
    this function staying "give the LLM everything" isn't a gap, it's the
    small-site half of a now size-aware choice.

    `exclude_post_id`: same reasoning as get_candidates()'s own param -
    the post currently being refreshed should never be offered as a
    target for its own nodes. Matters just as much here: even with 100%
    of relevance judgment left to the LLM, the LLM still can't propose a
    target that was never in the list - and the FIX is to never hand it
    that target in the first place, not to rely on it noticing on its own
    (it mostly didn't).
    """
    out: List[Candidate] = []
    for page in wp.list_candidate_pages():
        pid = page["id"]
        if exclude_post_id is not None and pid == exclude_post_id:
            continue
        title = page_titles.get(pid, "")
        if not title:
            continue
        out.append(Candidate(
            target_post_id=pid, title=title, url=page["url"],
            excerpt=get_or_generate_summary(
                post_id=pid, title=title, content_html=page.get("content", ""),
                wp_fallback_excerpt=page.get("excerpt", ""),
            ),
        ))
    return out