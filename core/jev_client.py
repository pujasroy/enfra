"""
jev_client.py - talking to Jev (TypeSafe): the client, its answer cache, and its cost counter.
===============================================================================================

WHERE IT SITS
  core/ (shared). Both apps ask Jev through this: the map app to sort pages into topics and
  rate topics against a page (map_app/topic_maps.py), the interlinking app for every linking
  decision (interlinking_app/jev_linker.py, term_linker.py, cluster_linker.py).

JEV'S THREE ANSWER TYPES
  Choice  pick one option, with a probability per option
  Noul    yes/no, as a score 0-1
  Score   a rubric score
  A request = a "state" (shared context) + up to NOULS_PER_CALL questions about it.

MAIN NAMES
  JevClient.ask(stage, state, spec) -> answers   cached by exact request (jev_answer_cache.json,
                                                 in the data folder): a repeated question is free
  JevStats            tokens, calls and cost per stage; .lines() prints a summary
  JEV_MOCK=1          an offline word-overlap stand-in (free, meaningless answers) - _mock_answer
  is_linkable(node)   a paragraph that may hold a link (not a heading, not a CTA button)
  build_sections(nodes)  the post split at its H2s ("(intro)" = before the first H2)

SETTINGS (environment)
  JEV_MODEL               jev-latest    pin e.g. jev-1.13.0 in production
  JEV_PRICE_PER_M_INPUT   0.042         $ per million input tokens (output is free)
  JEV_ANSWER_CACHE        <data>/jev_answer_cache.json
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import data_dir

def _env_f(name, default):
    return float(os.environ.get(name, default))


def _env_i(name, default):
    return int(os.environ.get(name, default))


JEV_MODEL = os.environ.get("JEV_MODEL", "jev-latest")


PRICE_PER_M = _env_f("JEV_PRICE_PER_M_INPUT", "0.042")


NOULS_PER_CALL = 64


MAX_OPTIONS = 254  # Choice allows 255; one is "none"


NONE_KEY = "none"


ANSWER_CACHE_PATH = os.environ.get("JEV_ANSWER_CACHE", data_dir.path("jev_answer_cache.json"))


HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}


CTA_RE = re.compile(
    r"\b(sign up|signup|get started|start (your )?free|try \w+( \w+)? (for )?free|"
    r"book a (demo|call)|request a demo|get a demo|contact (sales|us)|talk to sales|"
    r"subscribe( now)?|download (the|our|your)|join (now|free|today)|create (a )?free account)\b",
    re.I,
)


@dataclass
class JevStats:
    tokens: Dict[str, int] = field(default_factory=lambda: {"terms": 0, "stage1": 0, "delta": 0, "stage2": 0, "stage3": 0,
                                                            "topics": 0, "roles": 0, "sort": 0, "cluster": 0,
                                                            "anchors": 0, "editor": 0})
    calls: Dict[str, int] = field(default_factory=lambda: {"terms": 0, "stage1": 0, "delta": 0, "stage2": 0, "stage3": 0,
                                                           "topics": 0, "roles": 0, "sort": 0, "cluster": 0,
                                                            "anchors": 0, "editor": 0})
    term_links: int = 0
    terms_judged: int = 0
    fallback_links: int = 0
    link_budget: int = 0
    crowd_moved: int = 0                # links moved off a crowded spot to a later mention
    crowd_dropped: int = 0              # pages left out because every mention sat in a crowded spot
    topic_note: str = ""                # TOPIC_PIPELINE: map, cluster, candidates
    topic_moved: int = 0                # first mentions moved to the topic's introduction page
    cluster_note: str = ""              # cluster_linker: the post's cluster and what happened to each page
    title_links_found: int = 0          # places a paragraph quotes a page's title word for word
    anchor_spans: tuple = (0, 0)        # anchors Jev checked for how many words they cover, and how many changed
    editor_links: tuple = (0, 0)        # editor links Jev reviewed, and how many it repointed to a better page
    editor_swaps: list = field(default_factory=list)
    minimax_failed: list = field(default_factory=list)
    cluster_backups: dict = field(default_factory=dict)   # page id -> (runner-up paragraph, its words)  # paragraphs MiniMax gave no answer for
    rewordings: tuple = (0, 0)          # MiniMax rewordings Jev checked, and how many it kept   # [{node_id, anchor, href, old, new, old_fit, new_fit}]
    comma_anchors: tuple = (0, 0)       # anchors with a comma Jev checked, and how many it accepted as one name
    cue_fallback: int = 0               # pointer-phrase paragraphs ("check out our guide on...") sent to MiniMax
    cluster_links: int = 0              # cluster pages linked this run (by phrase + via MiniMax)
    cluster_targets: List[Dict] = field(default_factory=list)   # per cluster page: url, kind, fit, status
    cluster_rated: List[Dict] = field(default_factory=list)     # every cluster page: url, title, fit, kind, why
    cluster_role: str = ""                                       # "hub" / "spoke" (the post itself)
    cluster_subtopics: List[int] = field(default_factory=list)  # the post's subtopics in the map
    cached_answers: int = 0
    sections_full: int = 0
    sections_reused: int = 0
    delta_pages_checked: int = 0
    delta_pages_added: int = 0
    nodes_considered: int = 0
    nodes_linked: int = 0
    nodes_review: int = 0
    nodes_none: int = 0
    seconds: float = 0.0
    mock: bool = False
    # section index -> Stage 1 shortlist (page ids), kept for diagnostics
    shortlists: Dict[int, List[int]] = field(default_factory=dict)
    # node_id -> every term judged there, with each candidate page's score
    term_trace: Dict[str, List[Dict]] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return sum(self.tokens.values())

    @property
    def cost(self) -> float:
        return self.total_tokens / 1e6 * PRICE_PER_M

    def lines(self) -> List[str]:
        mode = "MOCK (word overlap, not real Jev)" if self.mock else f"Jev {JEV_MODEL}"
        out = [f"mode: {mode}"]
        for st in ("terms", "stage1", "delta", "stage2", "stage3", "topics", "roles", "sort", "cluster",
                   "anchors", "editor"):
            if self.calls[st]:
                out.append(f"{st:<7} {self.calls[st]:>4} calls  {self.tokens[st]:>10,} tokens  "
                           f"${self.tokens[st] / 1e6 * PRICE_PER_M:.4f}")
        out.append(f"total   {sum(self.calls.values()):>4} calls  {self.total_tokens:>10,} tokens  "
                   f"${self.cost:.4f}   ({self.cached_answers} answers from cache, free)")
        out.append(f"links: {self.term_links} term links ({self.terms_judged} terms judged) + "
                   f"{self.fallback_links} fallback picks, ceiling {self.link_budget}")
        if self.topic_note:
            out.append(f"topics: {self.topic_note}; {self.topic_moved} first mentions moved to the topic's introduction")
        if self.title_links_found or self.cue_fallback:
            out.append(f"writer pointers: {self.title_links_found} exact page titles found, "
                       f"{self.cue_fallback} 'check out our guide on...' paragraphs sent to MiniMax")
        if self.comma_anchors[0]:
            out.append(f"punctuated anchors: {self.comma_anchors[0]} checked by Jev, {self.comma_anchors[1]} read as one name")
        if self.cluster_note:
            out.append(f"cluster: {self.cluster_note}")
        if self.anchor_spans[0]:
            out.append(f"anchor spans: {self.anchor_spans[0]} checked by Jev, {self.anchor_spans[1]} widened / narrowed")
        if self.rewordings[0]:
            out.append(f"rewordings: {self.rewordings[0]} checked by Jev, {self.rewordings[1]} kept")
        if self.editor_links[0]:
            out.append(f"editor links: {self.editor_links[0]} reviewed by Jev, {self.editor_links[1]} repointed to a better page")
        if self.crowd_moved or self.crowd_dropped:
            out.append(f"crowding: {self.crowd_moved} links moved to a less busy mention, "
                       f"{self.crowd_dropped} pages skipped (every mention was in a crowded spot)")
        out.append(f"sections: {self.sections_full} scored fresh, {self.sections_reused} reused "
                   f"(delta: {self.delta_pages_checked} pages re-checked, {self.delta_pages_added} added)")
        out.append(f"nodes: {self.nodes_considered} considered -> {self.nodes_linked} with a pick "
                   f"({self.nodes_review} need review), {self.nodes_none} none   "
                   f"time {self.seconds:.1f}s")
        return out


class JevClient:
    def __init__(self, mock: Optional[bool] = None, stats: Optional[JevStats] = None):
        self.mock = (os.environ.get("JEV_MOCK", "0") == "1") if mock is None else mock
        self.stats = stats or JevStats()
        self.stats.mock = self.mock
        self._sdk = None
        self._cache = _load_json(ANSWER_CACHE_PATH, {}) if not self.mock else {}
        self._dirty = 0
        self._lock = threading.Lock()
        self._local = threading.local()   # one SDK client per worker thread

    def count(self, attr: str, n: int = 1) -> None:
        with self._lock:
            setattr(self.stats, attr, getattr(self.stats, attr) + n)

    def close(self) -> None:
        self.flush()
        if self._sdk is not None and hasattr(self._sdk, "close"):
            self._sdk.close()

    def flush(self) -> None:
        with self._lock:
            if self._dirty and not self.mock:
                _save_json(ANSWER_CACHE_PATH, dict(self._cache), merge=True)
                self._dirty = 0

    def ask(self, stage: str, state: Dict, spec: Dict[str, Dict]) -> Dict[str, Dict]:
        payload = json.dumps({"m": JEV_MODEL, "s": state, "q": spec}, sort_keys=True)
        key = hashlib.sha1(payload.encode()).hexdigest()
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self.stats.cached_answers += 1
                return hit["a"]
        if self.mock:
            answers, tokens = _mock_answer(state, spec), len(payload) // 4
        else:
            answers, tokens = self._real(state, spec)
        flush = False
        with self._lock:
            self.stats.tokens[stage] += tokens
            self.stats.calls[stage] += 1
            if not self.mock:
                self._cache[key] = {"a": answers}
                self._dirty += 1
                flush = self._dirty >= 25
        if flush:
            self.flush()
        return answers

    def _real(self, state: Dict, spec: Dict[str, Dict]):
        from typesafe_sdk import Choice, Noul, NoulCriteria, Score, TypeSafeClient
        sdk = getattr(self._local, "sdk", None)
        if sdk is None:
            if not os.environ.get("TYPESAFE_API_KEY"):
                raise RuntimeError("TYPESAFE_API_KEY is not set")
            sdk = self._local.sdk = TypeSafeClient(model=JEV_MODEL)
            with self._lock:
                self._sdk = sdk  # remembered so close() has something to close
        qs = {}
        for qid, q in spec.items():
            if q["type"] == "choice":
                qs[qid] = Choice(instructions=q["instructions"], criteria=q["criteria"])
            elif q["type"] == "score":   # ordered rubric, criteria = list of levels from 0
                qs[qid] = Score(instructions=q["instructions"], criteria=q["criteria"])
            elif q.get("criteria"):
                qs[qid] = Noul(instructions=q["instructions"],
                               criteria=NoulCriteria(true=q["criteria"]["true"], false=q["criteria"]["false"]))
            else:
                qs[qid] = Noul(instructions=q["instructions"])
        resp = sdk.system_one(state=state, questions=qs, model=JEV_MODEL)
        out = {}
        for qid, a in dict(resp.answers).items():
            if getattr(a, "noul", None) is not None:
                out[qid] = {"noul": float(a.noul)}
            elif getattr(a, "score", None) is not None:
                out[qid] = {"score": float(a.score), "confidence": float(a.confidence),
                            "probabilities": {k: float(v) for k, v in dict(a.probabilities).items()}}
            else:
                out[qid] = {"choice": a.choice, "confidence": float(a.confidence),
                            "probabilities": {k: float(v) for k, v in dict(a.probabilities).items()}}
        usage = getattr(resp, "usage", None)
        return out, int(getattr(usage, "input_tokens", 0) or 0)


_WORD = re.compile(r"[a-z0-9]+")


_STOP = set("the a an of to for and or in on with how what is are your you best guide vs this that".split())


def _words(s) -> set:
    return {w for w in _WORD.findall(str(s).lower()) if w not in _STOP and len(w) > 2}


def _mock_answer(state: Dict, spec: Dict) -> Dict:
    ctx = _words(" ".join(str(v) for v in state.values()))
    out = {}
    for qid, q in spec.items():
        if q["type"] == "score":
            t = _words(json.dumps(q["instructions"]))
            top = len(q["criteria"]) - 1
            out[qid] = {"score": round(top * min(1.0, len(ctx & t) / max(1, len(t))), 2), "confidence": 0.5,
                        "probabilities": {}}
            continue
        ins = q["instructions"] if isinstance(q["instructions"], dict) else {}
        if q["type"] == "noul":
            page = ins.get("candidate_page") or ins.get("page") or {}
            t = _words(page.get("title", ""))
            out[qid] = {"noul": round(min(0.98, 0.05 + len(ctx & t) / max(1, len(t))), 2)}
            continue
        # a question about one page (topic maps, cluster step): compare the options with that page
        here = _words(json.dumps(ins["page"])) if "page" in ins else ctx
        scores = {k: len(here & _words(v)) / max(1, len(_words(v)))
                  for k, v in q["criteria"].items() if k != NONE_KEY}
        best = max(scores.values(), default=0)
        scores[NONE_KEY] = 0.6 if best < 0.34 else 0.02
        tot = sum(scores.values()) or 1
        probs = {k: round(v / tot, 3) for k, v in scores.items()}
        top = max(probs, key=lambda k: probs[k])
        out[qid] = {"choice": top, "probabilities": probs, "confidence": probs[top]}
    return out


def _load_json(path, default):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


_FILE_LOCK = threading.Lock()   # several jobs (web app) may save the same cache file at once


def _save_json(path, data, merge=False):
    """Write atomically. merge=True keeps entries another job saved meanwhile (answer cache)."""
    with _FILE_LOCK:
        if merge:
            data = {**_load_json(path, {}), **data}
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        os.replace(tmp, path)


def is_linkable(node, headings: bool = False) -> bool:
    if node.tag_name in HEADING_TAGS and not (headings and node.tag_name in {"h3", "h4", "h5", "h6"}):
        return False
    text = (node.text or "").strip()
    if not text:
        return False
    if CTA_RE.search(text) and len(text.split()) <= 30:
        return False
    return True


def build_sections(nodes) -> List[Dict]:
    sections = [{"heading": "(intro)", "nodes": []}]
    for n in nodes:
        if n.tag_name == "h2":
            sections.append({"heading": n.text, "nodes": [n]})
        else:
            sections[-1]["nodes"].append(n)
    return [s for s in sections if s["nodes"]]
