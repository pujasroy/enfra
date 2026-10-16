"""
llm_proposal_cache.py
========================
A disk-persistent cache for LLM link-proposal calls - the one real gap in
this project's caching story. page_summarizer.py caches summaries by
content hash; candidates.py's embedding_cache.json caches embeddings by
text hash; but the actual propose_edits_for_nodes_batch() call to
Groq/MiniMax had NO cache at all - every re-run of run_live_demo.py on the
same post, same candidate pool, same model paid full API cost again from
scratch, even for an identical request. Across a single evening of
debugging (413 crashes, model switches, rate-limit retries), that meant
re-proposing the same unchanged nodes dozens of times.

CACHE KEY: a hash of everything that could change the LLM's actual answer:
  - the proposer's model name (so switching models - e.g. comparing Groq's
    qwen vs MiniMax - never serves one model's answer under another's
    name, same correctness principle as page_summarizer.py's provider
    field)
  - the node's own text AND its existing_links (an edit to either changes
    what the LLM is being asked)
  - the full candidate list actually offered for this node (target_post_id,
    title, url, excerpt) - a different candidate pool is a different
    question, so it must be a different cache entry
Anything else about the request (the fixed system prompt, temperature)
doesn't vary at runtime, so it doesn't need to be part of the key.

This is intentionally NOT a semantic/fuzzy cache - it's exact-match only,
same as every other cache in this project. A single-character edit to a
node's text is a cache miss, by design: the point is to eliminate exact
repeat work (re-running the same test), not to second-guess the LLM's
sensitivity to small wording changes.

Usage (see llm_proposer_minimax.py / llm_proposer_groq.py):
    key = cache_key(model_name, node, candidates)
    cached = get_cached(key)
    if cached is not None:
        proposals = cached  # zero API calls
    else:
        proposals = <call the LLM for real>
        store(key, proposals)
"""
from __future__ import annotations
import hashlib
import json
import os
from typing import Dict, List, Optional

from models import Candidate, LinkableNode, LinkProposal

CACHE_PATH = os.path.join(os.path.dirname(__file__), "llm_proposal_cache.json")

_cache: Optional[Dict[str, List[dict]]] = None


def _load() -> Dict[str, List[dict]]:
    global _cache
    if _cache is None:
        if os.path.exists(CACHE_PATH):
            with open(CACHE_PATH) as f:
                _cache = json.load(f)
        else:
            _cache = {}
    return _cache


def _save() -> None:
    with open(CACHE_PATH, "w") as f:
        json.dump(_cache, f, indent=2)


def cache_key(model_name: str, node: LinkableNode, candidates: List[Candidate]) -> str:
    """
    Deterministic key: candidates are sorted by target_post_id first so the
    SAME set of candidates in a different order (which can happen - see
    candidates.py's scoring, which isn't guaranteed stable across runs for
    ties) still hits the same cache entry, rather than silently missing on
    an order difference that doesn't actually change the question asked.
    """
    existing = [(l.anchor_text, l.href) for l in node.existing_links]
    candidate_sig = sorted(
        (c.target_post_id, c.title, c.url, c.excerpt) for c in candidates
    )
    payload = json.dumps(
        {
            "model": model_name,
            "node_text": node.text,
            "existing_links": existing,
            "candidates": candidate_sig,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_cached(key: str) -> Optional[List[LinkProposal]]:
    cache = _load()
    entry = cache.get(key)
    if entry is None:
        return None
    return [LinkProposal.model_validate(item) for item in entry]


def store(key: str, proposals: List[LinkProposal]) -> None:
    cache = _load()
    cache[key] = [p.model_dump() for p in proposals]
    _save()