"""
jev_linker.py - step 4: decide which page each paragraph links to, using Jev.
=============================================================================

WHERE IT SITS
  pipeline.py calls select_targets() once per post. It returns one NodeDecision per
  node: term links (phrase -> page), or a fallback page for MiniMax, or nothing.
  Pages are only ever title + meta description (inventory.py) - no embeddings.

TWO ROUTES
  A  TERM LINKS (first, for every paragraph) - term_linker.py
       find page terms verbatim in the text -> Jev judges which page each term
       should link -> select_links picks the best set for the whole post
       (one link per page, first mention, link budget, placement nudges).
       With TOPIC_PIPELINE=1, topic_engine.topic_order then moves a subtopic's
       first plain mention to its introduction page.
  B  FALLBACK (paragraphs no term covered, and any paragraph with a dead link)
       Stage 1  per SECTION (each H2 starts one; before the first H2 = the intro):
                section text vs the whole inventory, groups of <=250 pages, one
                Choice per group -> a shortlist. Cached per section; on the next
                refresh, pages added or edited since are re-checked (one Noul each)
                and removed pages dropped, so a new better page is never missed.
                Small sites skip Stage 1: the whole inventory is the shortlist.
       Stage 2  per PARAGRAPH: one Choice over the shortlist -> top ~10.
       Stage 3  per PARAGRAPH: one Noul per finalist (yes/no relevance) + one Choice
                over finalists + "none" -> the pick.
       A fallback link needs relevance >= FALLBACK_MIN and may use at most
       FALLBACK_SHARE of the link budget. MiniMax later writes its anchor.

JEV'S THREE ANSWER TYPES (all in JevClient)
  Choice  pick one option, with a probability per option
  Noul    yes/no, as a score 0-1
  Score   a rubric score (used by the topic tools)
  Every answer is cached by exact request (jev_answer_cache.json), so re-running an
  unchanged post costs nothing. Price: ~$0.042 per million input tokens.

MAIN NAMES
  select_targets(parsed, post_id, inv, site_key, ...) -> ({node_id: NodeDecision}, JevStats)
  NodeDecision    target / targets / term_links / source ("term" | "fallback") / requires_review
  JevStats        calls, tokens, cost and timings per stage
  is_linkable(node), build_sections(nodes), section_shortlist(...), assign_targets(...)

Settings (env vars):
  JEV_MODEL                 jev-latest          pin e.g. jev-1.13.0 in prod
  JEV_MOCK                  0                   1 = offline word-overlap stand-in (free)
  JEV_PRICE_PER_M_INPUT     0.042               $ per 1M input tokens (output is free)
  JEV_STAGE1_GROUP_SIZE     250                 pages per Stage 1 Choice (max 254)
  JEV_STAGE1_PER_GROUP      9                   pages kept from each group (at least
                                                JEV_STAGE1_TARGET=20 in total)
  JEV_STAGE1_MIN_PAGES      40                  sites with more pages than this run Stage 1
  JEV_STAGE3_DIRECT         20                  a shortlist this short skips Stage 2 (one request
                                                per paragraph instead of two)
  JEV_STAGE1_GROUPS_PER_CALL 4                  Stage 1 groups per request
  JEV_STAGE2_K              10                  finalists per node
  JEV_MAX_TARGETS           3                   pages per node handed to MiniMax
  JEV_KEEP / JEV_DROP       0.70 / 0.30         Noul thresholds (keep / review / drop)
  JEV_NONE_OVERRIDE         0.60                if Jev's pick is "none" with confidence below
                                                this but a page scored "keep", use it (flagged)
  JEV_LINKS_PER_PAGE        1                   how many paragraphs may link the same page
  JEV_CONCURRENCY           8                   Jev calls in flight at once
  JEV_QUIET                 0                   1 = no progress lines
  JEV_FALLBACK              1                   0 = term links only, no Stage 1-3 / MiniMax fallback
  FALLBACK_MIN              0.85                Stage 3 relevance a fallback page needs
  FALLBACK_SHARE            0.30                at most this share of the link budget from fallback
  JEV_LINK_HEADINGS         0                   1 = H3-H6 headings may get term links too
  CROWD...                  see term_linker.py  crowded spots are skipped by term AND fallback links

  JEV_DELTA_KEEP            0.50                Noul needed to add a new page to a cached shortlist
  JEV_META_IN_STAGE1/2      0 / 0               send metas in Stages 1-2 too (costs more)
"""
from __future__ import annotations

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

from inventory import Inventory, Page
import term_linker
import topic_engine
import page_types

HERE = os.path.dirname(os.path.abspath(__file__))


def _env_f(name, default):
    return float(os.environ.get(name, default))


def _env_i(name, default):
    return int(os.environ.get(name, default))


JEV_MODEL = os.environ.get("JEV_MODEL", "jev-latest")
PRICE_PER_M = _env_f("JEV_PRICE_PER_M_INPUT", "0.042")
GROUP_SIZE = min(_env_i("JEV_STAGE1_GROUP_SIZE", "250"), 254)
PER_GROUP = _env_i("JEV_STAGE1_PER_GROUP", "9")
GROUPS_PER_CALL = _env_i("JEV_STAGE1_GROUPS_PER_CALL", "4")
STAGE2_K = _env_i("JEV_STAGE2_K", "10")
MAX_TARGETS = _env_i("JEV_MAX_TARGETS", "3")
KEEP = _env_f("JEV_KEEP", "0.70")
DROP = _env_f("JEV_DROP", "0.30")
NONE_OVERRIDE = _env_f("JEV_NONE_OVERRIDE", "0.60")
LINKS_PER_PAGE = _env_i("JEV_LINKS_PER_PAGE", "1")
CONCURRENCY = max(1, _env_i("JEV_CONCURRENCY", "8"))
QUIET = os.environ.get("JEV_QUIET", "0") == "1"
FALLBACK = os.environ.get("JEV_FALLBACK", "1") == "1"
FALLBACK_MIN = _env_f("FALLBACK_MIN", "0.85")
FALLBACK_SHARE = _env_f("FALLBACK_SHARE", "0.30")
LINK_HEADINGS = os.environ.get("JEV_LINK_HEADINGS", "0") == "1"
DELTA_KEEP = _env_f("JEV_DELTA_KEEP", "0.50")
# Stage 1 runs for any site above this many pages. Below it, every section's
# shortlist is simply the whole inventory. (It used to be skipped up to 254
# pages, so on a 194-page site every paragraph's Stage 2 read all 194 titles:
# frase's GEO post spent $0.09 on Stage 2 alone.)
STAGE1_MIN_PAGES = _env_i("JEV_STAGE1_MIN_PAGES", "40")
# a section shortlist aims for about this many pages in total, split over the groups
STAGE1_TARGET = _env_i("JEV_STAGE1_TARGET", "20")
# shortlists this short skip Stage 2 and go straight to Stage 3
STAGE3_DIRECT = _env_i("JEV_STAGE3_DIRECT", "20")
META_STAGE1 = os.environ.get("JEV_META_IN_STAGE1", "0") == "1"
META_STAGE2 = os.environ.get("JEV_META_IN_STAGE2", "0") == "1"
NOULS_PER_CALL = 64
MAX_OPTIONS = 254  # Choice allows 255; one is "none"
NONE_KEY = "none"

STAGE1_CACHE_PATH = os.environ.get("JEV_STAGE1_CACHE", os.path.join(HERE, "jev_stage1_cache.json"))
ANSWER_CACHE_PATH = os.environ.get("JEV_ANSWER_CACHE", os.path.join(HERE, "jev_answer_cache.json"))

HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
CTA_RE = re.compile(
    r"\b(sign up|signup|get started|start (your )?free|try \w+( \w+)? (for )?free|"
    r"book a (demo|call)|request a demo|get a demo|contact (sales|us)|talk to sales|"
    r"subscribe( now)?|download (the|our|your)|join (now|free|today)|create (a )?free account)\b",
    re.I,
)

Q_STAGE1 = ("Which ONE of these pages would be the most useful internal link from this section "
            "of the article? Choose none if no page is relevant to the section.")
Q_DELTA = ("Is `candidate_page` relevant enough to this section of the article that it could be "
           "a useful internal link from it?")
Q_STAGE2 = ("Which ONE of these pages would be the most useful internal link from this paragraph? "
            "Choose none if no page is relevant to the paragraph.")
Q_REL = ("Would a reader of this paragraph genuinely benefit from an internal link to "
         "`candidate_page`, because the page covers the specific topic the paragraph is discussing?")
REL_TRUE = "The page directly expands on, defines, or is the main resource for something the paragraph discusses"
REL_FALSE = "The page is only loosely related, shares a keyword but a different topic, or would distract the reader"
Q_PICK = ("Which ONE page is the best internal link to add to this paragraph? "
          "Choose none if no page is a genuinely relevant link.")


# ==========================================================================
# Results
# ==========================================================================
@dataclass
class NodeDecision:
    node_id: str
    target: Optional[Page]
    targets: List[Page]            # target first, then up to MAX_TARGETS-1 other "keep" pages
    confidence: float
    requires_review: bool
    reason: str
    relevance: Dict[int, float] = field(default_factory=dict)
    pick: Optional[int] = None          # Jev's Choice pick (None = it chose "none")
    finalists: List[int] = field(default_factory=list)
    section: int = -1                   # index of the H2 section this paragraph is in
    source: str = "fallback"            # "term" (term-first) or "fallback" (Stages 1-3)
    term_links: list = field(default_factory=list)   # term_linker.TermLink, verbatim anchors


@dataclass
class JevStats:
    tokens: Dict[str, int] = field(default_factory=lambda: {"terms": 0, "stage1": 0, "delta": 0, "stage2": 0, "stage3": 0,
                                                            "topics": 0, "roles": 0, "sort": 0})
    calls: Dict[str, int] = field(default_factory=lambda: {"terms": 0, "stage1": 0, "delta": 0, "stage2": 0, "stage3": 0,
                                                           "topics": 0, "roles": 0, "sort": 0})
    term_links: int = 0
    terms_judged: int = 0
    fallback_links: int = 0
    link_budget: int = 0
    crowd_moved: int = 0                # links moved off a crowded spot to a later mention
    crowd_dropped: int = 0              # pages left out because every mention sat in a crowded spot
    topic_note: str = ""                # TOPIC_PIPELINE: map, cluster, candidates
    topic_moved: int = 0                # first mentions moved to the topic's introduction page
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
        for st in ("terms", "stage1", "delta", "stage2", "stage3", "topics", "roles", "sort"):
            if self.calls[st]:
                out.append(f"{st:<7} {self.calls[st]:>4} calls  {self.tokens[st]:>10,} tokens  "
                           f"${self.tokens[st] / 1e6 * PRICE_PER_M:.4f}")
        out.append(f"total   {sum(self.calls.values()):>4} calls  {self.total_tokens:>10,} tokens  "
                   f"${self.cost:.4f}   ({self.cached_answers} answers from cache, free)")
        out.append(f"links: {self.term_links} term links ({self.terms_judged} terms judged) + "
                   f"{self.fallback_links} fallback picks, budget {self.link_budget}")
        if self.topic_note:
            out.append(f"topics: {self.topic_note}; {self.topic_moved} first mentions moved to the topic's introduction")
        if self.crowd_moved or self.crowd_dropped:
            out.append(f"crowding: {self.crowd_moved} links moved to a less busy mention, "
                       f"{self.crowd_dropped} pages skipped (every mention was in a crowded spot)")
        out.append(f"sections: {self.sections_full} scored fresh, {self.sections_reused} reused "
                   f"(delta: {self.delta_pages_checked} pages re-checked, {self.delta_pages_added} added)")
        out.append(f"nodes: {self.nodes_considered} considered -> {self.nodes_linked} with a pick "
                   f"({self.nodes_review} need review), {self.nodes_none} none   "
                   f"time {self.seconds:.1f}s")
        return out


# ==========================================================================
# Jev client: real / mock, token counting, exact-request answer cache
# ==========================================================================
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
        if q["type"] == "noul":
            t = _words(q["instructions"]["candidate_page"]["title"])
            out[qid] = {"noul": round(min(0.98, 0.05 + len(ctx & t) / max(1, len(t))), 2)}
            continue
        scores = {k: len(ctx & _words(v)) / max(1, len(_words(v)))
                  for k, v in q["criteria"].items() if k != NONE_KEY}
        best = max(scores.values(), default=0)
        scores[NONE_KEY] = 0.6 if best < 0.34 else 0.02
        tot = sum(scores.values()) or 1
        probs = {k: round(v / tot, 3) for k, v in scores.items()}
        top = max(probs, key=probs.get)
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


# ==========================================================================
# Post structure
# ==========================================================================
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


def _section_text(section) -> str:
    return " ".join(n.text for n in section["nodes"])[:6000]


def _context(node, section_nodes) -> str:
    ids = [n.node_id for n in section_nodes]
    i = ids.index(node.node_id) if node.node_id in ids else 0
    return " ".join(n.text for n in section_nodes[max(0, i - 2): i + 3])[:1500]


def _kind(page: Page) -> str:
    """'integration page', 'solution page', ... - empty for blog posts (their requests stay as before)."""
    return page_types.label(getattr(page, "page_type", "blog"))


def _label(page: Page, with_meta: bool) -> str:
    kind = _kind(page)
    text = f"{page.title} — {page.meta[:300]}" if with_meta and page.meta else page.title
    return f"[{kind}] {text}" if kind else text


def _ranked(probs: Dict[str, float], k: int) -> List[int]:
    items = sorted(((key, v) for key, v in probs.items() if key != NONE_KEY and v > 0),
                   key=lambda kv: kv[1], reverse=True)[:k]
    return [int(key[1:]) for key, _ in items]


# ==========================================================================
# Stage 1 (with cache + delta)
# ==========================================================================
def _stage1_full(jev: JevClient, state: Dict, page_ids: List[int], inv: Inventory) -> List[int]:
    # Deterministic shuffle so same-topic pages (often adjacent ids) spread
    # across groups instead of crowding one group and splitting its score.
    ordered = sorted(page_ids, key=lambda pid: hashlib.md5(str(pid).encode()).hexdigest())
    groups = [ordered[i:i + GROUP_SIZE] for i in range(0, len(ordered), GROUP_SIZE)]
    shortlist: List[int] = []

    def run(gidx: List[int]) -> Dict:
        spec = {}
        for gi in gidx:
            crit = {f"p{pid}": _label(inv.get(pid), META_STAGE1) for pid in groups[gi]}
            crit[NONE_KEY] = "None of these pages is relevant to this section"
            spec[f"g{gi}"] = {"type": "choice", "instructions": Q_STAGE1, "criteria": crit}
        try:
            return jev.ask("stage1", state, spec)
        except Exception as exc:  # request too long for the model -> split it
            if "max_tokens" in str(exc).lower() and len(gidx) > 1:
                h = len(gidx) // 2
                return {**run(gidx[:h]), **run(gidx[h:])}
            raise

    # keep PER_GROUP per group, but at least STAGE1_TARGET overall: a one-group
    # site keeps its top 20, a three-group site 9 per group (27)
    per_group = max(PER_GROUP, -(-STAGE1_TARGET // max(1, len(groups))))
    idx = list(range(len(groups)))
    for s in range(0, len(idx), GROUPS_PER_CALL):
        for ans in run(idx[s:s + GROUPS_PER_CALL]).values():
            shortlist.extend(_ranked(ans["probabilities"], per_group))
    return shortlist


def _stage1_delta(jev: JevClient, state: Dict, page_ids: List[int], inv: Inventory) -> List[int]:
    """Absolute yes/no for each new/edited page against the section."""
    keep: List[int] = []
    for s in range(0, len(page_ids), NOULS_PER_CALL):
        chunk = page_ids[s:s + NOULS_PER_CALL]
        spec = {}
        for pid in chunk:
            p = inv.get(pid)
            cp = {"title": p.title, **({"summary": p.meta} if p.meta else {}),
                  **({"page_type": _kind(p)} if _kind(p) else {})}
            spec[f"d{pid}"] = {"type": "noul", "instructions": {"candidate_page": cp, "question": Q_DELTA}}
        ans = jev.ask("delta", state, spec)
        keep.extend(pid for pid in chunk if ans[f"d{pid}"]["noul"] >= DELTA_KEEP)
    return keep


def self_ids(inv: Inventory, post_id: int) -> Set[int]:
    """
    The post itself, plus any other inventory entry that IS the post under
    another URL - an old slug that redirects here shows up in sitemaps with
    the same title. Linking any of these would be a self-link.
    """
    me = inv.get(post_id)
    out = {post_id}
    if me is None:
        return out
    key = re.sub(r"\W+", " ", (me.title or "").lower()).strip()
    url = (me.url or "").split("#")[0].rstrip("/")
    for pid, p in inv.pages.items():
        if (key and re.sub(r"\W+", " ", (p.title or "").lower()).strip() == key) or \
                (url and (p.url or "").split("#")[0].rstrip("/") == url):
            out.add(pid)
    return out


def duplicate_ids(inv: Inventory, exclude: Set[int] = frozenset(),
                  site_anchors: Optional[Dict] = None) -> Set[int]:
    """
    Ids of pages that repeat another page's title - all but one per title.
    The one kept is the URL the site itself links to most (site_anchors), else
    the one whose slug matches the title best, else the newest, else the shortest.
    """
    linked: Dict[str, int] = {}
    for targets in (site_anchors or {}).values():
        for url, n in targets.items():
            k = url.split("#")[0].rstrip("/")
            linked[k] = linked.get(k, 0) + n

    def slug_fit(p: Page) -> float:
        title = set(re.findall(r"[a-z0-9]+", (p.title or "").lower()))
        slug = set(re.findall(r"[a-z0-9]+", (p.url or "").rstrip("/").rsplit("/", 1)[-1].lower()))
        return len(title & slug) / max(1, len(slug))
    groups: Dict[str, List[Page]] = {}
    for pid, p in inv.pages.items():
        if pid in exclude:
            continue
        key = re.sub(r"\W+", " ", (p.title or "").lower()).strip()
        if key:
            groups.setdefault(key, []).append(p)
    out: Set[int] = set()
    for pages in groups.values():
        if len(pages) > 1:
            keep = max(pages, key=lambda p: (linked.get((p.url or "").rstrip("/"), 0), round(slug_fit(p), 2),
                                             p.modified or "", -len(p.url or ""), -p.id))
            out |= {p.id for p in pages if p.id != keep.id}
    return out


def section_shortlist(jev: JevClient, inv: Inventory, site_key: str, post_id: int,
                      post_title: str, section: Dict, cache: Dict,
                      blocked: Optional[Set[int]] = None) -> Tuple[List[int], str]:
    me = self_ids(inv, post_id) | set(blocked or ())
    candidates = [pid for pid in inv.ids() if pid not in me]
    if len(candidates) <= STAGE1_MIN_PAGES:  # tiny site: the whole inventory is the shortlist
        return candidates, "small site, whole inventory"

    text = _section_text(section)
    state = {"article_title": post_title, "section_heading": section["heading"], "section_text": text}
    # model + mock flag in the key so a mock run never feeds a real one
    skey = hashlib.sha1(f"{JEV_MODEL}|{jev.mock}|{site_key}|{post_id}|{section['heading']}|{text}"
                        .encode()).hexdigest()
    hit = cache.get(skey)

    if hit is None:
        jev.count("sections_full")
        how = "scored fresh"
        shortlist = _stage1_full(jev, state, candidates, inv)
    else:
        jev.count("sections_reused")
        how = "reused"
        since = hit["version"]
        gone = set(inv.removed_since(since))
        delta = [pid for pid in inv.changed_since(since) if pid not in me]
        shortlist = [pid for pid in hit["shortlist"]
                     if pid not in gone and pid not in me and inv.get(pid) is not None and pid not in delta]
        if delta:
            jev.count("delta_pages_checked", len(delta))
            added = _stage1_delta(jev, state, delta, inv)
            jev.count("delta_pages_added", len(added))
            shortlist.extend(added)
            how = f"reused, {len(delta)} new/edited pages re-checked, {len(added)} added"

    shortlist = list(dict.fromkeys(shortlist))
    cache[skey] = {"version": inv.version, "shortlist": shortlist, "post_id": post_id,
                   "heading": section["heading"], "updated": time.time()}
    return shortlist, how


# ==========================================================================
# Stages 2-3
# ==========================================================================
def _stage2(jev: JevClient, state: Dict, shortlist: List[int], inv: Inventory) -> List[int]:
    if not shortlist:
        return []
    chunks = [shortlist[i:i + MAX_OPTIONS] for i in range(0, len(shortlist), MAX_OPTIONS)]
    spec = {}
    for ci, chunk in enumerate(chunks):
        crit = {f"p{pid}": _label(inv.get(pid), META_STAGE2) for pid in chunk}
        crit[NONE_KEY] = "None of these pages is relevant to this paragraph"
        spec[f"pick{ci}"] = {"type": "choice", "instructions": Q_STAGE2, "criteria": crit}
    ans = jev.ask("stage2", state, spec)
    merged: Dict[str, float] = {}
    for a in ans.values():
        merged.update(a["probabilities"])
    return _ranked(merged, STAGE2_K)


def _stage3(jev: JevClient, state: Dict, finalists: List[int], inv: Inventory, node_id: str) -> NodeDecision:
    if not finalists:
        return NodeDecision(node_id, None, [], 1.0, False, "no plausible pages for this paragraph")
    spec = {}
    for pid in finalists:
        p = inv.get(pid)
        cp = {"title": p.title, "url_path": re.sub(r"^https?://[^/]+", "", p.url)}
        if p.meta:
            cp["summary"] = p.meta
        if _kind(p):
            cp["page_type"] = _kind(p)
        spec[f"rel_{pid}"] = {"type": "noul", "instructions": {"candidate_page": cp, "question": Q_REL},
                              "criteria": {"true": REL_TRUE, "false": REL_FALSE}}
    crit = {f"p{pid}": _label(inv.get(pid), True) for pid in finalists}
    crit[NONE_KEY] = "None of these pages is a genuinely relevant link for this paragraph"
    spec["pick"] = {"type": "choice", "instructions": Q_PICK, "criteria": crit}
    ans = jev.ask("stage3", state, spec)

    rel = {pid: ans[f"rel_{pid}"]["noul"] for pid in finalists}
    pick_key, conf = ans["pick"]["choice"], ans["pick"]["confidence"]
    pick = None if pick_key == NONE_KEY else int(pick_key[1:])
    # Preliminary target; assign_targets() makes the final call across the post.
    return NodeDecision(node_id, None, [], conf, False, "", rel, pick, list(finalists))


# ==========================================================================
# Cross-node assignment + review rule
# ==========================================================================
def _candidates_for(d: NodeDecision) -> List[Tuple[float, int]]:
    """
    Pages this node may link, scored. The yes/no relevance (Noul) is the
    score; Jev's Choice pick gets a small tie-break bonus. Pages at or below
    DROP are never candidates. If Jev's Choice said "none" with high
    confidence, the node gets nothing.
    """
    if d.pick is None and d.confidence >= NONE_OVERRIDE:
        return []
    out = []
    for pid, r in d.relevance.items():
        if r <= DROP:
            continue
        if d.pick is None and r < KEEP:
            continue  # Choice leaned none: only clear "keep" pages may override it
        out.append((r + (0.05 if pid == d.pick else 0.0), pid))
    return sorted(out, reverse=True)


def assign_targets(decisions: Dict[str, NodeDecision], inv: Inventory,
                   already_used: Optional[Dict[int, int]] = None) -> None:
    """
    Gives each page to the paragraph(s) Jev rated most relevant to it, at most
    LINKS_PER_PAGE paragraphs per page, best match first across the WHOLE
    post. A paragraph whose favourite page went elsewhere falls back to its
    next acceptable page. This replaces "every paragraph picks page X, the
    validator then rejects all but one".

    Review rule: an edit needs a human only when the chosen page's yes/no
    relevance is below KEEP (borderline), or when Jev's Choice said "none"
    and we're overriding it. The spread of the Choice probabilities is NOT
    used - picking 1 of ~10 similar pages naturally gives low confidence.
    """
    pairs = []
    for nid, d in decisions.items():
        for score, pid in _candidates_for(d):
            pairs.append((score, nid, pid))
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))

    used: Dict[int, int] = dict(already_used or {})
    chosen: Dict[str, int] = {}
    for score, nid, pid in pairs:
        if nid in chosen or used.get(pid, 0) >= LINKS_PER_PAGE:
            continue
        chosen[nid] = pid
        used[pid] = used.get(pid, 0) + 1

    for nid, d in decisions.items():
        pid = chosen.get(nid)
        if pid is None:
            had = bool(_candidates_for(d))
            d.target, d.targets, d.requires_review = None, [], False
            d.reason = ("its best pages are linked from more relevant paragraphs" if had
                        else "Jev: no page is a good link here")
            continue
        r = d.relevance[pid]
        d.target = inv.get(pid)
        if d.pick is None:
            d.requires_review, d.reason = True, f"Jev leaned none; relevance {r:.2f} says keep"
        elif r < KEEP:
            d.requires_review, d.reason = True, f"borderline relevance ({r:.2f})"
        else:
            d.requires_review = False
            d.reason = ("Jev pick" if pid == d.pick else "next-best page (pick used elsewhere)") \
                + f", relevance {r:.2f}"

    # Extra options for MiniMax: other clear "keep" pages nobody was assigned,
    # each handed to one paragraph only, so they can't collide either.
    for nid, d in decisions.items():
        if d.target is None:
            continue
        extras = []
        for score, pid in _candidates_for(d):
            if len(extras) >= MAX_TARGETS - 1:
                break
            if pid != d.target.id and d.relevance[pid] >= KEEP and used.get(pid, 0) < LINKS_PER_PAGE:
                extras.append(pid)
                used[pid] = used.get(pid, 0) + 1
        d.targets = [d.target] + [inv.get(pid) for pid in extras]


# ==========================================================================
# Entry point
# ==========================================================================
def select_targets(parsed, post_id: int, inv: Inventory, site_key: str,
                   force_node_ids: Iterable[str] = (), jev: Optional[JevClient] = None,
                   site_anchors: Optional[Dict] = None, settings=None,
                   ) -> Tuple[Dict[str, NodeDecision], JevStats]:
    """
    Returns {node_id: NodeDecision} and the run's Jev usage.

      1. Term-first (term_linker): verbatim terms in each paragraph, Jev
         judges term -> page, best links across the post within a budget.
         These become deterministic INJECTION edits.
      2. Fallback (Stages 1-3): paragraphs no term link covered, only kept
         when Jev is very sure (FALLBACK_MIN) and within FALLBACK_SHARE of
         the budget - these go to MiniMax for an anchor. Paragraphs with a
         dead link (force_node_ids) always go through it, for a repair page.

    Raises if Jev itself fails - pipeline.py then changes nothing.
    """
    t0 = time.perf_counter()
    jev = jev or JevClient()
    stats = jev.stats
    force = set(force_node_ids)
    self_page = inv.get(post_id)
    post_title = self_page.title if self_page else ""

    # pages that may never be targets: the post itself (any URL of it), and
    # page types / URLs the client switched off (site_settings.py)
    import site_settings as _ss
    settings = settings or _ss.SiteSettings()
    blocked = self_ids(inv, post_id) | {pid for pid, p in inv.pages.items() if not settings.allowed(p)}
    # pages sharing a title are one page under several URLs (an old slug that
    # redirects): keep one - the most recently modified, else the shortest URL
    blocked |= duplicate_ids(inv, exclude=blocked, site_anchors=site_anchors)
    # a post only links into its own language version of the site ("/de/", "/pt-br/" ...)
    if self_page is not None:
        lang = page_types.locale(self_page.url)
        blocked |= {pid for pid, p in inv.pages.items() if page_types.locale(p.url) != lang}
    com_max = settings.commercial_max

    sections = build_sections(parsed.nodes)
    sec_of = {n.node_id: si for si, sec in enumerate(sections) for n in sec["nodes"]}
    order = {n.node_id: i for i, n in enumerate(parsed.nodes)}
    linkable = [n for n in parsed.nodes if is_linkable(n, LINK_HEADINGS)]
    budget = term_linker.link_budget([n for n in parsed.nodes if n.tag_name not in HEADING_TAGS])
    stats.link_budget = budget
    plock = threading.Lock()
    done = {"n": 0}

    def say(msg: str) -> None:
        if not QUIET:
            with plock:
                print(f"  [jev] {msg}", flush=True)

    cache = _load_json(STAGE1_CACHE_PATH, {})
    decisions: Dict[str, NodeDecision] = {}
    try:
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            # ---------------- 1. term-first
            index = term_linker.TermIndex(inv, exclude_ids=sorted(blocked), site_anchors=site_anchors)
            say(f"term index: {len(index.terms):,} terms from {len(inv.pages):,} pages; "
                f"{len(linkable)} paragraphs, budget {budget} links, {CONCURRENCY} calls at a time")

            def do_terms(n):
                spans = index.find_spans(n)
                state = {"article_title": post_title, "paragraph": n.text,
                         "surrounding_text": _context(n, sections[sec_of[n.node_id]]["nodes"])}
                trace: List[Dict] = []
                found = term_linker.judge_paragraph(jev, state, spans, inv, trace) if spans else []
                with plock:
                    if trace:
                        stats.term_trace[n.node_id] = trace
                    done["n"] += 1
                    k = done["n"]
                    stats.terms_judged += len(spans)
                if not QUIET and (k % 20 == 0 or k == len(linkable)):
                    say(f"terms  {k}/{len(linkable)} paragraphs")
                return found

            found = [t for ts in pool.map(do_terms, linkable) for t in ts]
            # TOPIC_PIPELINE: the site's topic map (built once per site)
            st = None
            if topic_engine.ON and self_page is not None:
                try:
                    st = topic_engine.load(inv, self_page.url, jev, say=say)
                except Exception as exc:              # no map: the old pipeline, with a note
                    say(f"topic map unavailable ({type(exc).__name__}: {exc}) - using section shortlists")
                if st is not None:
                    stats.topic_moved = topic_engine.topic_order(found, st, order, inv)
                    n_intro = sum(1 for r in st.role.values() if r == "intro")
                    stats.topic_note = (f"map {st.map['host']} ({len(st.broad)} broad topics, {len(st.topics)} subtopics, "
                                        f"{n_intro} introduction pages)")
            crowd = term_linker.Crowding(parsed.nodes)
            opening, intro = term_linker.post_layout([n for n in parsed.nodes if is_linkable(n, LINK_HEADINGS)
                                                      or n.tag_name in HEADING_TAGS])
            chosen = term_linker.select_links(found, order, budget, links_per_page=LINKS_PER_PAGE,
                                              crowd=crowd, commercial_max=com_max, opening=opening, intro=intro,
                                              layout=term_linker.block_layout(parsed.nodes))
            placed = {t.page.id for t in chosen}
            bumped = {pid for _, pid in crowd.skipped}
            stats.crowd_moved = len(bumped & placed)
            stats.crowd_dropped = len(bumped - placed)
            # editor-style anchors: "RPA" -> "RPA tools" when the next word is the head noun
            text_of = {n.node_id: n.text for n in parsed.nodes}
            for t in chosen:
                longer = term_linker.extend_to_head_noun(text_of[t.node_id], t.start, t.anchor)
                end = t.start + len(longer)
                clash = any(o is not t and o.node_id == t.node_id and o.start < end and o.start >= t.start
                            for o in chosen)
                if longer != t.anchor and not clash:
                    t.anchor = longer
            used: Dict[int, int] = {}
            for t in chosen:
                used[t.page.id] = used.get(t.page.id, 0) + 1
                d = decisions.get(t.node_id)
                if d is None:
                    d = decisions[t.node_id] = NodeDecision(
                        t.node_id, t.page, [t.page], t.choice_prob, False,
                        f'term "{t.anchor}" -> {t.page.title} (fit {t.score:.2f})',
                        {t.page.id: t.score}, t.page.id, [t.page.id], sec_of[t.node_id], "term")
                d.term_links.append(t)
            stats.term_links = len(chosen)
            say(f"terms  -> {len(chosen)} links chosen from {len(found)} good term matches")

            # ---------------- 2. fallback (Stages 1-3)
            room = budget - len(chosen)
            meaning = st is not None and topic_engine.MEANING
            fb_share, fb_min = (topic_engine.MEANING_SHARE, topic_engine.MEANING_MIN) if meaning \
                else (FALLBACK_SHARE, FALLBACK_MIN)
            fb_cap = int(budget * fb_share) if FALLBACK else 0
            fb_nodes = [n for n in parsed.nodes if n.node_id in force]
            if FALLBACK and room > 0 and fb_cap > 0:
                fb_nodes += [n for n in linkable if n.node_id not in decisions and n.node_id not in force]
            fb: Dict[str, NodeDecision] = {}
            if fb_nodes and meaning:
                # by meaning: candidates from the topics each paragraph discusses, inside the
                # post's broad cluster - instead of section shortlists over the whole site
                say(f"meaning: rating {len(st.topics) + len(st.broad)} topics against the post, "
                    f"{len(sections)} sections and {len(fb_nodes)} paragraphs")
                prof = topic_engine.profile(jev, st, post_title, parsed.nodes, sections, [n.node_id for n in fb_nodes])
                cluster = topic_engine.post_cluster(st, prof)
                cands = {n.node_id: topic_engine.meaning_candidates(st, prof, n.node_id, sec_of[n.node_id], cluster,
                                                                    blocked) for n in fb_nodes}
                stats.shortlists = {nid: c for nid, c in cands.items()}
                stats.topic_note = (f"map {st.map['host']} ({len(st.broad)} broad topics, {len(st.topics)} subtopics, "
                                    f"{st.coverage:.0%} of pages placed); post cluster: "
                                    + (", ".join(st.broad[b] for b in sorted(cluster)) or "none")
                                    + f"; {sum(1 for c in cands.values() if c)} of {len(cands)} paragraphs have meaning candidates")
                say(stats.topic_note)

                def do_node(n):
                    sec = sections[sec_of[n.node_id]]
                    state = {"article_title": post_title, "paragraph": n.text,
                             "surrounding_text": _context(n, sec["nodes"])}
                    d = _stage3(jev, state, cands[n.node_id], inv, n.node_id)
                    d.section = sec_of[n.node_id]
                    return n.node_id, d
            elif fb_nodes:
                need = sorted({sec_of[n.node_id] for n in fb_nodes})
                say(f"fallback: {len(fb_nodes)} paragraphs, {len(need)} sections")

                def do_section(si):
                    sl, how = section_shortlist(jev, inv, site_key, post_id, post_title, sections[si], cache,
                                                blocked=blocked)
                    say(f"stage 1  {sections[si]['heading'][:45]!r} -> {len(sl)} pages ({how})")
                    return si, sl

                shortlists = dict(pool.map(do_section, need))
                stats.shortlists = shortlists

                def do_node(n):
                    sec = sections[sec_of[n.node_id]]
                    state = {"article_title": post_title, "paragraph": n.text,
                             "surrounding_text": _context(n, sec["nodes"])}
                    sl = shortlists[sec_of[n.node_id]]
                    # a short shortlist goes straight to Stage 3 - one Jev request per
                    # paragraph instead of two (every request carries a fixed overhead)
                    finalists = sl if len(sl) <= STAGE3_DIRECT else _stage2(jev, state, sl, inv)
                    d = _stage3(jev, state, finalists, inv, n.node_id)
                    d.section = sec_of[n.node_id]
                    return n.node_id, d
            if fb_nodes:

                fb = dict(pool.map(do_node, fb_nodes))
                assign_targets(fb, inv, already_used=used)

                # keep: every dead-link paragraph's answer; other paragraphs only
                # when Jev is very sure, best first, within the fallback cap
                keep_ids = [nid for nid in fb if nid in force]
                strong = sorted((d for nid, d in fb.items() if nid not in force and d.target is not None
                                 and not d.requires_review
                                 and d.relevance.get(d.target.id, 0) >= fb_min),
                                key=lambda d: -d.relevance[d.target.id])
                # crowded spot -> skip it and take the next strong paragraph instead
                take = max(0, min(room, fb_cap))
                n_com = sum(1 for t in chosen if t.page.page_type in page_types.COMMERCIAL)
                for d in strong:
                    if take <= 0:
                        break
                    if not crowd.fits(d.node_id):
                        stats.crowd_dropped += 1
                        continue
                    if com_max is not None:            # only when a client set a cap (none by default)
                        if d.target.page_type in page_types.COMMERCIAL:
                            if n_com >= com_max:
                                continue
                            n_com += 1
                        d.targets = [d.target] + [p for p in d.targets[1:]
                                                  if p.page_type not in page_types.COMMERCIAL or n_com < com_max]
                    crowd.add(d.node_id)
                    keep_ids.append(d.node_id)
                    take -= 1
                for nid in keep_ids:
                    d = fb[nid]
                    if nid in decisions:          # dead-link paragraph that also got term links
                        d.term_links = decisions[nid].term_links
                    decisions[nid] = d
                stats.fallback_links = sum(1 for nid in keep_ids if nid not in force and fb[nid].target)
                say(f"fallback -> {stats.fallback_links} extra picks for MiniMax")

        for d in decisions.values():
            stats.nodes_considered += 1
            if d.target is None and not d.term_links:
                stats.nodes_none += 1
            else:
                stats.nodes_linked += 1
                stats.nodes_review += int(d.requires_review)
        stats.nodes_none += sum(1 for n in linkable if n.node_id not in decisions)
        stats.nodes_considered = len(linkable) + len([n for n in force if n not in {x.node_id for x in linkable}])
    finally:
        _save_json(STAGE1_CACHE_PATH, cache)
        jev.flush()
        stats.seconds = time.perf_counter() - t0
    return decisions, stats
