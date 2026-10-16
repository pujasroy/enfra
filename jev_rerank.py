"""
jev_rerank.py - candidate refinement with TypeSafe's Jev.

Where this sits in the pipeline
-------------------------------
    parser.parse_post            -> LinkableNodes
    candidates.get_candidates    -> LOOSE shortlist (high recall, e.g. top 30, sim >= 0.20)
    jev_rerank.rerank_candidates -> Jev judges every candidate (precision)   <-- NEW
    jev_rerank.pick_target       -> Jev picks one target or "none"           <-- NEW
    llm_proposer                 -> anchor + operation (only for surviving nodes/targets)
    validator / patcher          -> unchanged

MiniLM's job shrinks to "don't miss anything plausible". Jev decides what is
actually relevant, with a calibrated probability you can threshold.

How it uses Jev (one HTTP request per node)
-------------------------------------------
For a node with N candidates we send ONE /v1/systemone request containing:
  * N Noul questions  - "is candidate i a genuinely useful link for this
                         paragraph?" -> independent 0..1 per candidate.
                         Used for keep / review / drop.
  * 1 Choice question - "which ONE candidate (or none) is the best link?"
                         -> probability distribution over candidates + none,
                         plus a confidence value. Used to pick the target.
All questions are evaluated in parallel by Jev, so N barely affects latency.

Failure mode
------------
If the Jev call fails (no key, network, rate limit), we fall back to the old
cosine-threshold behaviour and mark results source="fallback", so the
pipeline never breaks because of this module.

Requires: Python 3.10+, `pip install typesafe-sdk`, env TYPESAFE_API_KEY.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence
from urllib.parse import urlparse

log = logging.getLogger("jev_rerank")

# --------------------------------------------------------------------------
# Config (override with env vars, no code changes needed while tuning)
# --------------------------------------------------------------------------
JEV_MODEL = os.getenv("JEV_MODEL", "jev-latest")  # pin e.g. "jev-1.13.0" in prod

# Noul thresholds for keep / review / drop
KEEP_THRESHOLD = float(os.getenv("JEV_KEEP_THRESHOLD", "0.70"))
DROP_THRESHOLD = float(os.getenv("JEV_DROP_THRESHOLD", "0.30"))

# Choice: minimum confidence to auto-apply a target without human review
PICK_MIN_CONFIDENCE = float(os.getenv("JEV_PICK_MIN_CONFIDENCE", "0.50"))

# Baseline cosine cutoff, used only by the fallback path
FALLBACK_SIM_THRESHOLD = float(os.getenv("JEV_FALLBACK_SIM_THRESHOLD", "0.35"))

# Safety limits. A Choice question accepts up to 255 options (we add "none").
MAX_CANDIDATES = 254
# Questions per HTTP request. TypeSafe doesn't publish a hard cap that we
# found; keep this conservative and raise it once you've tested.
MAX_QUESTIONS_PER_CALL = int(os.getenv("JEV_MAX_QUESTIONS_PER_CALL", "64"))

NONE_KEY = "none"

RELEVANCE_QUESTION = (
    "Would a reader of this paragraph genuinely benefit from an internal link "
    "to `candidate_page`, because the page covers the specific topic the "
    "paragraph is discussing?"
)
RELEVANCE_CRITERIA_TRUE = (
    "The page directly expands on, defines, or is the main resource for "
    "something the paragraph discusses"
)
RELEVANCE_CRITERIA_FALSE = (
    "The page is only loosely related, shares a keyword but a different "
    "topic, or would distract the reader"
)
PICK_QUESTION = (
    "Which ONE page is the best internal link to add to this paragraph? "
    "Choose none if no page is a genuinely relevant link."
)


# --------------------------------------------------------------------------
# Result types
# --------------------------------------------------------------------------
@dataclass
class RankedCandidate:
    candidate: Any                    # your original candidate object, untouched
    post_id: Any
    title: str
    url: str
    similarity: Optional[float]       # MiniLM score, if the candidate had one
    relevance: float                  # Jev Noul probability (0..1)
    pick_probability: float           # share of Jev Choice distribution
    decision: str                     # "keep" | "review" | "drop"
    source: str = "jev"               # "jev" | "fallback"


@dataclass
class TargetDecision:
    candidate: Optional[RankedCandidate]  # None => don't link this node
    confidence: float
    none_probability: float
    requires_review: bool
    reason: str
    source: str = "jev"


@dataclass
class NodeRerank:
    ranked: List[RankedCandidate]
    target: TargetDecision
    latency_ms: float
    input_tokens: int = 0
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def survivors(self) -> List[RankedCandidate]:
        """Candidates to hand to the proposer (keep + review)."""
        return [r for r in self.ranked if r.decision != "drop"]


# --------------------------------------------------------------------------
# Candidate attribute access (works with dataclasses, pydantic models, dicts)
# --------------------------------------------------------------------------
def _get(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def _cand_fields(c: Any) -> Dict[str, Any]:
    url = _get(c, "url", "link", "permalink", default="") or ""
    return {
        "post_id": _get(c, "post_id", "id", "target_post_id"),
        "title": str(_get(c, "title", "post_title", default="") or "").strip(),
        "url": url,
        "path": urlparse(url).path if url else "",
        "summary": str(_get(c, "excerpt", "summary", "description", default="") or "")[:400],
        "similarity": _get(c, "score", "similarity", "cosine", default=None),
    }


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------
_client = None


def get_client():
    """Lazily create one TypeSafeClient and reuse it (keeps the HTTP pool warm)."""
    global _client
    if _client is None:
        from typesafe_sdk import TypeSafeClient  # imported lazily so --mock works without it

        if not os.getenv("TYPESAFE_API_KEY"):
            raise RuntimeError("TYPESAFE_API_KEY is not set")
        _client = TypeSafeClient(model=JEV_MODEL)
    return _client


def close_client() -> None:
    global _client
    if _client is not None and hasattr(_client, "close"):
        _client.close()
    _client = None


def _question_types():
    from typesafe_sdk import Choice, Noul, NoulCriteria

    return Choice, Noul, NoulCriteria


# --------------------------------------------------------------------------
# Question building
# --------------------------------------------------------------------------
def _option_key(i: int) -> str:
    # Keys go back to us, not the model; index-based keys avoid any issues
    # with odd characters in post ids.
    return f"c{i}"


def _build_questions(fields: Sequence[Dict[str, Any]], include_choice: bool, offset: int,
                     question_factory=None) -> Dict[str, Any]:
    Choice, Noul, NoulCriteria = question_factory or _question_types()
    qs: Dict[str, Any] = {}
    for j, f in enumerate(fields):
        i = offset + j
        qs[f"rel_{i}"] = Noul(
            instructions={
                "candidate_page": {
                    "title": f["title"],
                    "url_path": f["path"],
                    **({"summary": f["summary"]} if f["summary"] else {}),
                },
                "question": RELEVANCE_QUESTION,
            },
            criteria=NoulCriteria(true=RELEVANCE_CRITERIA_TRUE, false=RELEVANCE_CRITERIA_FALSE),
        )
    return qs


def _build_choice(all_fields: Sequence[Dict[str, Any]], question_factory=None):
    Choice, _, _ = question_factory or _question_types()
    criteria = {
        _option_key(i): (f"{f['title']} ({f['path']})" if f["path"] else f["title"])
        for i, f in enumerate(all_fields)
    }
    criteria[NONE_KEY] = "None of these pages is a genuinely relevant link for this paragraph"
    return Choice(instructions=PICK_QUESTION, criteria=criteria)


def _build_state(node_text: str, context: Optional[str], post_title: Optional[str]) -> Dict[str, Any]:
    state: Dict[str, Any] = {"paragraph": node_text}
    if context:
        state["surrounding_text"] = context[:2000]
    if post_title:
        state["article_title"] = post_title
    return state


# --------------------------------------------------------------------------
# Cache (per process). Same node text + same candidate set => same answer.
# --------------------------------------------------------------------------
_cache: Dict[str, NodeRerank] = {}


def _cache_key(node_text: str, fields: Sequence[Dict[str, Any]], context: Optional[str]) -> str:
    h = hashlib.sha1()
    h.update(JEV_MODEL.encode())
    h.update(node_text.encode())
    h.update((context or "").encode())
    for f in fields:
        h.update(f"|{f['post_id']}|{f['title']}".encode())
    return h.hexdigest()


# --------------------------------------------------------------------------
# Main entry points
# --------------------------------------------------------------------------
def rerank_candidates(
    node_text: str,
    candidates: Iterable[Any],
    *,
    context: Optional[str] = None,
    post_title: Optional[str] = None,
    client: Any = None,
    question_factory=None,
    use_cache: bool = True,
) -> NodeRerank:
    """
    Judge every candidate for one node with Jev and pick a target.

    candidates: whatever get_candidates() returns. Objects or dicts with
                post_id/id, title, url/link, optional excerpt and score.
    client:     inject a client (tests / mock); defaults to a shared TypeSafeClient.
    """
    cands = list(candidates)[:MAX_CANDIDATES]
    fields = [_cand_fields(c) for c in cands]

    if not cands:
        return NodeRerank(
            ranked=[],
            target=TargetDecision(None, 1.0, 1.0, False, "no candidates"),
            latency_ms=0.0,
        )

    key = _cache_key(node_text, fields, context)
    if use_cache and key in _cache:
        return _cache[key]

    t0 = time.perf_counter()
    try:
        cli = client or get_client()
        state = _build_state(node_text, context, post_title)

        answers: Dict[str, Any] = {}
        tokens = 0
        for start in range(0, len(fields), MAX_QUESTIONS_PER_CALL - 1):
            chunk = fields[start:start + MAX_QUESTIONS_PER_CALL - 1]
            qs = _build_questions(chunk, include_choice=(start == 0), offset=start,
                                  question_factory=question_factory)
            if start == 0:
                qs["pick"] = _build_choice(fields, question_factory)
            resp = cli.system_one(state=state, questions=qs, model=JEV_MODEL)
            answers.update(dict(resp.answers))
            usage = getattr(resp, "usage", None)
            tokens += int(_get(usage, "input_tokens", default=0) or 0) if usage else 0

        result = _assemble(cands, fields, answers)
        result.latency_ms = (time.perf_counter() - t0) * 1000
        result.input_tokens = tokens
    except Exception as exc:  # never let Jev take the pipeline down
        log.warning("Jev rerank failed (%s); falling back to cosine threshold", exc)
        result = _fallback(cands, fields)
        result.latency_ms = (time.perf_counter() - t0) * 1000

    if use_cache and result.target.source == "jev":
        _cache[key] = result
    return result


def _assemble(cands: Sequence[Any], fields: Sequence[Dict[str, Any]], answers: Dict[str, Any]) -> NodeRerank:
    pick = answers.get("pick")
    probs: Dict[str, float] = dict(_get(pick, "probabilities", default={}) or {})
    pick_choice = _get(pick, "choice", default=NONE_KEY)
    pick_conf = float(_get(pick, "confidence", default=0.0) or 0.0)

    ranked: List[RankedCandidate] = []
    for i, (c, f) in enumerate(zip(cands, fields)):
        rel = float(_get(answers.get(f"rel_{i}"), "noul", default=0.0) or 0.0)
        if rel >= KEEP_THRESHOLD:
            decision = "keep"
        elif rel <= DROP_THRESHOLD:
            decision = "drop"
        else:
            decision = "review"
        ranked.append(RankedCandidate(
            candidate=c, post_id=f["post_id"], title=f["title"], url=f["url"],
            similarity=f["similarity"], relevance=rel,
            pick_probability=float(probs.get(_option_key(i), 0.0)),
            decision=decision,
        ))

    # Sort: Jev relevance first, then its pick share
    order = sorted(range(len(ranked)), key=lambda k: (ranked[k].relevance, ranked[k].pick_probability), reverse=True)
    by_index = {i: ranked[i] for i in range(len(ranked))}
    ranked_sorted = [by_index[k] for k in order]

    none_p = float(probs.get(NONE_KEY, 0.0))
    target = _decide_target(pick_choice, pick_conf, none_p, by_index)
    return NodeRerank(ranked=ranked_sorted, target=target, latency_ms=0.0, raw={"pick": probs})


def _decide_target(pick_choice: str, conf: float, none_p: float,
                   by_index: Dict[int, RankedCandidate]) -> TargetDecision:
    if pick_choice == NONE_KEY:
        return TargetDecision(None, conf, none_p, requires_review=conf < PICK_MIN_CONFIDENCE,
                              reason="Jev chose none")

    try:
        idx = int(str(pick_choice).lstrip("c"))
        chosen = by_index[idx]
    except (ValueError, KeyError):
        return TargetDecision(None, conf, none_p, True, f"unexpected choice key {pick_choice!r}")

    # The two signals must agree. A pick the Noul pass dropped is suspicious.
    if chosen.decision == "drop":
        return TargetDecision(chosen, conf, none_p, True,
                              "Choice picked a candidate the relevance check dropped")
    review = conf < PICK_MIN_CONFIDENCE or chosen.decision == "review"
    reason = "auto" if not review else (
        "low pick confidence" if conf < PICK_MIN_CONFIDENCE else "borderline relevance")
    return TargetDecision(chosen, conf, none_p, review, reason)


def _fallback(cands: Sequence[Any], fields: Sequence[Dict[str, Any]]) -> NodeRerank:
    ranked = []
    for c, f in zip(cands, fields):
        sim = float(f["similarity"]) if f["similarity"] is not None else 0.0
        ranked.append(RankedCandidate(
            candidate=c, post_id=f["post_id"], title=f["title"], url=f["url"],
            similarity=f["similarity"], relevance=sim, pick_probability=0.0,
            decision="keep" if sim >= FALLBACK_SIM_THRESHOLD else "drop",
            source="fallback",
        ))
    ranked.sort(key=lambda r: r.relevance, reverse=True)
    top = next((r for r in ranked if r.decision == "keep"), None)
    target = TargetDecision(top, 0.0, 0.0, requires_review=True,
                            reason="Jev unavailable; cosine fallback", source="fallback")
    return NodeRerank(ranked=ranked, target=target, latency_ms=0.0)


def pick_target(node_text: str, candidates: Iterable[Any], **kw) -> TargetDecision:
    """Convenience wrapper when you only need the final target."""
    return rerank_candidates(node_text, candidates, **kw).target
