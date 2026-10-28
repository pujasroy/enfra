"""
topic_maps.py - build a topical map of any website (and score a page against it).
==================================================================================

WHERE IT SITS
  map_app/: the map app's logic (server.py serves it; /api/maps routes from make_router).
  The interlinking app uses it too (interlinking_app/topic_engine.py reads the saved maps and
  places new pages; the web app shows the map). Two models split the work:
  MiniMax NAMES the topics (one call per site); Jev SORTS pages into them and SCORES.

  build a map (once per site, a few minutes):
    sitemap -> every page (typed, junk and other languages left out) -> titles + meta
    descriptions -> MiniMax names broad topics and subtopics -> Jev sorts every page
    into a broad topic, then into subtopic(s) of it                  -> maps/<host>/map.json

  score a page (on demand, cached):
    fetch the page -> article only -> its current internal links -> Jev rates every
    topic 0-3 against the whole page, each section and each paragraph
                                                                     -> maps/<host>/posts/<id>.json

Same request shapes as topic_experiment.py, with one saving: the list of topics is sent
once per request (in Jev's state) instead of inside every question, and pages are sorted
into subtopics one broad topic at a time.

Environment:
  MAPS_DIR        where maps are saved (default maps/ in the top folder; see core/data_dir.py)
  MAP_MAX_PAGES   pages sorted per site (default 6000)
  MAP_PARALLEL    map builds running at once (default 3; others wait for a free slot)
  PAGE_PARALLEL   page scores running at once (default 3)
  MAX_PAGES_TO_FETCH  titles + metas fetched per site (default 1500; the rest get a title from the URL)
MAIN NAMES
  start(kind, host, target, fn) -> MapJob   run a build / score in a background thread, with progress
  build_map / build_from_pages  the build itself       name_topics / sort_pages  its steps
  place_pages(host, m, pages, jev)  add pages published after the build (Jev places them; MiniMax
                                names a new subtopic only when nothing fits; older pages may join it)
  score_page(job, host, url, ...)  topic ratings for one page       load_map(host)
  make_router(check, ...)       the FastAPI routes
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import re
import threading
import time
import traceback
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, Iterable, List, Optional
from urllib.parse import urlparse

import _paths  # noqa: F401  (finds core/)
import data_dir
import jev_client as jl
import page_types
import site_pages as mtc        # site reading (core/site_pages.py)
import sitemap_source
from parser import parse_post

HERE = os.path.dirname(os.path.abspath(__file__))
MAPS_DIR = os.environ.get("MAPS_DIR", data_dir.path("maps"))
MAP_MAX_PAGES = int(os.environ.get("MAP_MAX_PAGES", "6000"))
MAX_PAGES_TO_FETCH = int(os.environ.get("MAX_PAGES_TO_FETCH", "1500"))
MAX_SUBTOPICS = 120
NAMING_SAMPLE = 1500          # (the old one-shot naming; the offline demo still uses it)
# Naming in small steps, so no single MiniMax answer is big enough to think itself out of output
# room (M3 thinks before it writes - 1,500 titles in one request ran out at ~124,000 characters):
#   1 broad topics from a sample of NAMING_BROAD_SAMPLE titles
#   2 Jev sorts every page into a broad topic
#   3 each broad topic's subtopics from that topic's own titles (NAMING_SUB_SAMPLE at most),
#     NAMING_PARALLEL at a time; a broad topic MiniMax can't name keeps one subtopic of its own name
NAMING_BROAD_SAMPLE = int(os.environ.get("NAMING_BROAD_SAMPLE", "400"))
NAMING_SUB_SAMPLE = int(os.environ.get("NAMING_SUB_SAMPLE", "250"))
NAMING_PARALLEL = int(os.environ.get("NAMING_PARALLEL", "4"))
NAMING_DEADLINE = float(os.environ.get("NAMING_DEADLINE", "240"))        # seconds per answer, then retry
NAMING_MAX_TOKENS = int(os.environ.get("NAMING_MAX_TOKENS", "60000"))    # room to think AND write
SECOND_BROAD = 0.30      # a page also joins its 2nd broad topic at this Choice probability
SUB_KEEP = 0.25          # ... and each subtopic at this probability (the top one always)
REQUEST_TOKENS = int(os.environ.get("TOPIC_REQUEST_TOKENS", "9000"))
WORKERS = 8
SKIP_TYPES = {"company", "junk"}
MOCK = os.environ.get("JEV_MOCK") == "1"

RUBRIC = ["Absent", "Named in passing only", "Discussed in at least a sentence", "The main subject"]
TEXT = {"post": "the article (`article_title`, `headings`, `intro`)",
        "section": "`section_text`", "paragraph": "`paragraph`"}


# ==========================================================================
# small helpers
# ==========================================================================
def host_of(url: str) -> str:
    u = url if "://" in url else "https://" + url
    return urlparse(u).netloc.lower()


def site_root(url: str) -> str:
    u = (url or "").strip()
    u = u if "://" in u else "https://" + u
    p = urlparse(u)
    return f"{p.scheme or 'https'}://{p.netloc.lower()}"


def _dir(host: str) -> str:
    safe = re.sub(r"[^a-z0-9.\-]", "_", host.lower())
    return os.path.join(MAPS_DIR, safe)


def _load(path, default=None):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _save(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{threading.get_ident()}.tmp"          # unique: several jobs may save at once
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)


def page_id(url: str) -> str:
    return hashlib.sha1(mtc.norm(url).lower().encode()).hexdigest()[:12]


_HOST_LOCKS: Dict[str, threading.RLock] = {}
_HOST_LOCKS_GUARD = threading.Lock()


def host_lock(host: str) -> "threading.RLock":
    """One lock per site: two refreshes of the same site build its map once, and add their new pages
    to it one after the other (each reloads the map first), so neither overwrites the other."""
    with _HOST_LOCKS_GUARD:
        return _HOST_LOCKS.setdefault((host or "").lower(), threading.RLock())


def _page_obj(title, meta, ptype, outline: str = "") -> dict:
    """A page as Jev sees it. `outline` (its headings + opening, sitemap_source.page_outline) only
    where Jev judges one page at a time - never in a long list of pages."""
    kind = page_types.label(ptype)
    return {"title": title, **({"summary": meta[:200]} if meta else {}), **({"page_type": kind} if kind else {}),
            **({"outline": outline} if outline else {})}


def _est(obj) -> int:
    return len(json.dumps(obj, ensure_ascii=False)) // 3


def _chunks(state, spec):
    budget = max(1000, REQUEST_TOKENS - _est(state))
    out, cur, size = [], {}, 0
    for k, q in spec.items():
        n = _est(q)
        if cur and (size + n > budget or len(cur) >= jl.NOULS_PER_CALL):
            out.append(cur)
            cur, size = {}, 0
        cur[k] = q
        size += n
    if cur:
        out.append(cur)
    return out


def _ask(jev, stage, state, chunk):
    """jev.ask, halving the request whenever Jev says it is too long."""
    try:
        return jev.ask(stage, state, chunk)
    except Exception as e:
        if "max_tokens_exceeded" not in str(e) or len(chunk) == 1:
            raise
        keys = list(chunk)
        half = len(keys) // 2
        out = _ask(jev, stage, state, {k: chunk[k] for k in keys[:half]})
        out.update(_ask(jev, stage, state, {k: chunk[k] for k in keys[half:]}))
        return out


def _batched(jev, stage, state, spec, workers=WORKERS):
    out = {}
    with ThreadPoolExecutor(workers) as ex:
        for ans in ex.map(lambda c: _ask(jev, stage, state, c), _chunks(state, spec)):
            out.update(ans)
    return out


def _jev():
    stats = jl.JevStats()
    for s in ("sort", "score"):
        stats.tokens[s] = 0
        stats.calls[s] = 0
    return jl.JevClient(stats=stats)


# ==========================================================================
# jobs (up to MAP_PARALLEL map builds and PAGE_PARALLEL page scores at once; the rest wait)
# ==========================================================================
class MapJob:
    def __init__(self, kind: str, host: str, target: str):
        self.id = uuid.uuid4().hex[:12]
        self.kind, self.host, self.target = kind, host, target
        self.status, self.step, self.stage = "queued", "", "Waiting for a free slot..."
        self.lines: List[str] = []
        self.created = time.time()
        self.error = ""
        self.result: Dict = {}

    def set(self, step: str, stage: str):
        self.status, self.step, self.stage = "running", step, stage
        self.log(stage)

    def log(self, line: str):
        self.lines = (self.lines + [line[:300]])[-40:]

    def view(self) -> Dict:
        return {"id": self.id, "kind": self.kind, "host": self.host, "target": self.target, "status": self.status,
                "step": self.step, "stage": self.stage, "log": self.lines[-10:], "error": self.error, **self.result}


JOBS: Dict[str, MapJob] = {}
# How many jobs of each kind run at the same time. More = less waiting, but more memory on
# the (small, free) server and more parallel Jev / MiniMax requests (rate limits).
PARALLEL = {"map": max(1, int(os.environ.get("MAP_PARALLEL", "3"))),
            "page": max(1, int(os.environ.get("PAGE_PARALLEL", "3")))}
_SLOTS = {kind: threading.BoundedSemaphore(n) for kind, n in PARALLEL.items()}


def start(kind: str, host: str, target: str, fn: Callable[[MapJob], None]) -> MapJob:
    for old in [j for j in JOBS.values() if time.time() - j.created > 6 * 3600]:
        JOBS.pop(old.id, None)
    for j in JOBS.values():   # the same work already queued or running: join it
        if j.kind == kind and j.host == host and j.target == target and j.status in ("queued", "running"):
            return j
    job = MapJob(kind, host, target)
    busy = sum(1 for j in JOBS.values() if j.kind == kind and j.status in ("queued", "running"))
    if busy >= PARALLEL[kind]:
        ahead = busy - PARALLEL[kind]                     # others already waiting before this one
        job.stage = (f"Waiting for a free slot: {PARALLEL[kind]} {'maps' if kind == 'map' else 'pages'} "
                     f"run at once" + (f", {ahead} waiting ahead of yours" if ahead else "")
                     + ". It starts by itself.")
    JOBS[job.id] = job

    def run():
        with _SLOTS[kind]:
            try:
                fn(job)
                job.status = "done"
            except ValueError as exc:
                job.error, job.status = str(exc), "error"
            except Exception as exc:
                traceback.print_exc()
                job.error, job.status = f"{type(exc).__name__}: {exc}", "error"
    threading.Thread(target=run, daemon=True).start()
    return job


# ==========================================================================
# 1. read the site
# ==========================================================================
def read_site(job: MapJob, site: str, sitemaps: List[str]) -> List[Dict]:
    job.set("sitemap", f"Reading {host_of(site)}'s sitemap...")
    typed = mtc.site_inventory(sitemaps, site + "/")
    if not typed:
        raise ValueError("The sitemap lists no pages from this site.")
    typed = typed[:MAP_MAX_PAGES]
    job.log(f"{len(typed):,} pages in the sitemap (junk, tag pages and other languages left out)")
    to_fetch = [u for u, _ in typed][:MAX_PAGES_TO_FETCH]
    job.set("titles", f"Reading page titles and descriptions ({len(to_fetch):,} pages)...")

    def prog(i, n):
        job.stage = f"Reading page titles and descriptions: {i:,} / {n:,} new pages"
    metas = sitemap_source.fetch_metas(to_fetch, host_of(site), workers=12, delay=0.1, progress=prog)
    pages = []
    for u, t in typed:
        m = metas.get(u, {})
        pages.append({"url": u, "title": m.get("title") or sitemap_source.slug_title(u),
                      "meta": m.get("meta", ""), "outline": m.get("outline", ""), "type": t})
    return pages


# ==========================================================================
# 2. name the topics (MiniMax)
# ==========================================================================
NAMING_SYSTEM = """You organise a website's pages into topical clusters for internal linking.
Return JSON only: {"topics": [{"name": "...", "subtopics": [{"name": "...", "about": "...", "not_for": "..."}]}]}
Rules:
- Broad topics are the site's main subject areas (usually 4-15).
- Subtopics are narrower subjects a reader would search for, e.g. "Content refresh",
  "Content briefs", "Keyword clustering" - specific enough that each covers roughly 2-15 pages.
- Name subjects, never page formats: not "Guides", "Templates", "Comparisons", "Tools list".
- "about" is one short line saying what belongs in the subtopic.
- "not_for" is one short line naming what belongs in a neighbouring subtopic instead, to keep
  similar subtopics apart (e.g. Content refresh: "not_for": "writing new posts (Content briefs)").
- Every page about a real subject should fit at least one subtopic. Company, legal, login,
  careers and pricing pages need no topic.
- Use the site's own wording for its subjects."""


BROAD_SYSTEM = """You name a website's main subject areas, for organising its pages into topical clusters.
Return JSON only: {"broad": [{"name": "...", "about": "..."}]}
Rules:
- 4-15 broad topics: the site's main subject areas, covering every page about a real subject.
- Name subjects, never page formats: not "Guides", "Templates", "Comparisons", "Tools list".
- "about" is one short line saying what belongs in it.
- Company, legal, login, careers and pricing pages need no topic.
- Use the site's own wording for its subjects.
Keep your reasoning short: a quick plan, then the JSON."""

SUB_SYSTEM = """You split one subject area of a website into subtopics, for internal linking.
Return JSON only: {"subtopics": [{"name": "...", "about": "...", "not_for": "..."}]}
Rules:
- Subtopics are narrower subjects a reader would search for, e.g. "Content refresh",
  "Content briefs", "Keyword clustering" - specific enough that each covers roughly 2-15 pages.
- Name subjects, never page formats: not "Guides", "Templates", "Comparisons", "Tools list".
- "about" is one short line saying what belongs in the subtopic.
- "not_for" is one short line naming what belongs in a neighbouring subtopic instead, to keep
  similar subtopics apart (e.g. Content refresh: "not_for": "writing new posts (Content briefs)").
- Every page listed should fit at least one subtopic.
- Use the site's own wording for its subjects.
Keep your reasoning short: a quick plan, then the JSON."""


def _title_line(p) -> str:
    kind = page_types.label(p["type"])
    return ((f"[{kind}] " if kind else "") + p["title"] + (f" — {p['meta'][:200]}" if p["meta"] else ""))[:160]


def name_broads(job: MapJob, host: str, pages: List[Dict]) -> List[Dict]:
    """Step 1: the site's broad topics, from a sample of its titles. [{"name", "about"}]"""
    import llm_proposer_minimax as mm
    rows = [p for p in pages if p["type"] not in SKIP_TYPES and p["title"]]
    random.Random(7).shuffle(rows)
    rows = rows[:NAMING_BROAD_SAMPLE]
    job.set("naming", f"Naming the site's broad topics (MiniMax reads {len(rows):,} page titles)...")
    data = _stream_minimax(mm, f"Website: {host}\n\nPage titles (a sample):\n"
                           + "\n".join(f"- {_title_line(p)}" for p in rows),
                           job, system=BROAD_SYSTEM, key="broad", what="naming the broad topics")
    out, seen = [], set()
    for b in data.get("broad", []):
        name = (b.get("name") or "").strip() if isinstance(b, dict) else ""
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append({"name": name, "about": (b.get("about") or "").strip()})
    if not out:
        raise ValueError("MiniMax didn't return any broad topics - try again.")
    return out[:15]


def name_subtopics(job: MapJob, host: str, pages: List[Dict], broads: List[Dict],
                   members: Dict[int, List[int]]) -> List[Dict]:
    """Step 3: each broad topic's subtopics from its own pages' titles, several broad topics at once.
    members: {broad index: page indexes mainly about it}. Returns flat [{"broad", "name", "about", "not_for"}]."""
    import llm_proposer_minimax as mm
    sizes = {bi: len(ix) for bi, ix in members.items() if ix}
    total = sum(sizes.values()) or 1
    budget = max(8, min(MAX_SUBTOPICS, round(total / 6)))
    caps = {bi: max(1, min(25, round(budget * n / total))) for bi, n in sizes.items()}
    job.set("naming", f"Naming the subtopics of {len(sizes)} broad topics, {NAMING_PARALLEL} at a time (MiniMax)...")
    done = {"n": 0}

    def one(bi):
        b = broads[bi]
        rows = [pages[i] for i in members[bi]]
        random.Random(bi).shuffle(rows)
        rows = rows[:NAMING_SUB_SAMPLE]
        prompt = (f"Website: {host}\nSubject area: {b['name']}" + (f" - {b['about']}" if b["about"] else "")
                  + f"\nUse at most {caps[bi]} subtopics (a hard limit).\n\nPage titles in this subject area:\n"
                  + "\n".join(f"- {_title_line(p)}" for p in rows))
        try:
            data = _stream_minimax(mm, prompt, job, attempts=2, system=SUB_SYSTEM, key="subtopics",
                                   what=f"naming the subtopics of {b['name']}", quiet_stage=True)
            subs = [s for s in data.get("subtopics", []) if isinstance(s, dict) and (s.get("name") or "").strip()]
        except ValueError as exc:         # this broad topic only: it keeps one subtopic of its own name
            job.log(f"{b['name']}: no subtopics from MiniMax ({str(exc)[:160]}) - using one subtopic for it")
            subs = []
        if not subs:
            subs = [{"name": b["name"], "about": b["about"], "not_for": ""}]
        done["n"] += 1
        job.stage = f"Naming subtopics: {done['n']} / {len(sizes)} broad topics"
        seen, out = set(), []
        for s_ in subs[:caps[bi]]:
            name = s_["name"].strip()
            if name.lower() not in seen:
                seen.add(name.lower())
                out.append({"broad": b["name"], "name": name, "about": (s_.get("about") or "").strip(),
                            "not_for": (s_.get("not_for") or "").strip()})
        return out

    with ThreadPoolExecutor(max(1, NAMING_PARALLEL)) as ex:
        groups = list(ex.map(one, sorted(sizes)))
    return [t for g in groups for t in g]


def _flat(data):
    return [{"broad": b["name"].strip(), "name": s["name"].strip(), "about": (s.get("about") or "").strip(),
             "not_for": (s.get("not_for") or "").strip()}
            for b in data.get("topics", []) for s in b.get("subtopics", []) if b.get("name") and s.get("name")]


def _mock_topics(pages) -> List[Dict]:
    """Offline demo: topics from the commonest title words (meaningless, free)."""
    words = Counter(w for p in pages for w in jl._words(p["title"]))
    common = [w for w, _ in words.most_common(40)]
    broads = common[:5]
    return [{"broad": broads[i % 5].capitalize(), "name": w.capitalize(), "about": f"Pages about {w}", "not_for": ""}
            for i, w in enumerate(common[5:5 + max(8, min(30, len(pages) // 6))])]


def _json_in(text: str, key: str) -> Optional[Dict]:
    """The JSON object holding `key` in a model's reply (it may sit among other text)."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    starts = [m.start() for m in re.finditer(r"\{\s*\"" + re.escape(key) + r"\"", text)] or \
             [i for i in range(len(text)) if text[i] == "{"][:1]
    for st in reversed(starts):                         # the last full answer wins
        end = text.rfind("}")
        while end > st:
            try:
                data = json.loads(text[st:end + 1])
                if isinstance(data, dict) and key in data:
                    return data
                break
            except ValueError:
                end = text.rfind("}", st, end)
    return None


def _stream_minimax(mm, prompt: str, job: MapJob, attempts: int = 3, system: str = None,
                    key: str = "topics", what: str = "naming the topics", quiet_stage: bool = False) -> Dict:
    """
    One MiniMax answer, streamed, parsed as a JSON object holding `key`. MiniMax thinks before
    it writes, and a long topic list can take minutes: a plain request is cut off after the
    client's timeout, while streaming keeps the connection busy and shows live progress.
    Some MiniMax models put the answer inside their reasoning, or spend the whole output budget
    thinking: the JSON is looked for in both, and a try without an answer is repeated (the
    retry asks for less thinking).
    """
    client = mm._get_client().with_options(timeout=180.0)   # nothing received for 3 minutes = stalled
    problem = ""
    for attempt in range(1, attempts + 1):
        t0, reasoning, out, finish = time.time(), [], [], None
        extra = {"extra_body": {"reasoning_effort": "low"}} if attempt == 2 else {}
        try:
            with getattr(mm, "_SLOT", None) or contextlib.nullcontext():   # the server-wide MiniMax limit
                t0 = time.time()
                stream = client.chat.completions.create(
                    model=mm.MINIMAX_MODEL, temperature=0.1, max_tokens=max(NAMING_MAX_TOKENS, mm._MAX_OUTPUT_TOKENS),
                    stream=True,
                    messages=[{"role": "system", "content": system or NAMING_SYSTEM}, {"role": "user", "content": prompt}],
                    **extra)
                too_long = False
                for chunk in stream:
                    if time.time() - t0 > NAMING_DEADLINE:     # thinking in circles: stop and ask again
                        too_long = True
                        try:
                            stream.close()
                        except Exception:
                            pass
                        break
                    if not chunk.choices:
                        continue
                    c = chunk.choices[0]
                    finish = getattr(c, "finish_reason", None) or finish
                    d = c.delta
                    r = getattr(d, "reasoning_content", None) or ""
                    if r:
                        reasoning.append(r)
                    if d.content:
                        out.append(d.content)
                    written = sum(len(x) for x in out)
                    if not quiet_stage:
                        job.stage = (f"MiniMax is {what}: {round(time.time() - t0)}s, "
                                     + (f"{written:,} characters written" if written > 200 or not reasoning else "thinking"))
        except Exception as exc:          # dropped connection, 5xx, rate limit: start that answer again
            problem = f"{type(exc).__name__}: {str(exc)[:160]}"
            job.log(f"MiniMax answer interrupted ({problem}), retry {attempt}/{attempts}")
            time.sleep(5 * attempt)
            continue
        content, thought = "".join(out), "".join(reasoning)
        data = _json_in(content, key) or _json_in(thought, key)
        if data is not None:
            return data
        problem = (f"its answer had no JSON (finish_reason={finish}, {len(content):,} characters of answer, "
                   f"{len(thought):,} of thinking; it began: {content.strip()[:160]!r})")
        if too_long:
            problem = (f"no answer within {NAMING_DEADLINE:.0f}s ({len(content):,} characters so far, mostly "
                       "thinking)")
        job.log(f"MiniMax answered without the list - {problem}; retry {attempt}/{attempts}")
        time.sleep(3)
    raise ValueError(f"MiniMax ({mm.MINIMAX_MODEL}) didn't return the list while {what}: {problem}. "
                     "Try again in a minute; if it keeps happening, the model may have changed.")


def name_topics(job: MapJob, host: str, pages: List[Dict]) -> List[Dict]:
    rows = [p for p in pages if p["type"] not in SKIP_TYPES and p["title"]]
    n_sub = max(8, min(MAX_SUBTOPICS, round(len(pages) / 6)))
    job.set("naming", f"Naming the site's topics (MiniMax reads {min(len(rows), NAMING_SAMPLE):,} page titles)...")
    if MOCK:
        return _mock_topics(rows)
    import llm_proposer_minimax as mm
    random.Random(7).shuffle(rows)
    rows = rows[:NAMING_SAMPLE]

    def line(p):
        kind = page_types.label(p["type"])
        return ((f"[{kind}] " if kind else "") + p["title"] + (f" — {p['meta'][:200]}" if p["meta"] else ""))[:160]

    def ask(prompt):
        return _stream_minimax(mm, prompt, job)
    data = ask(f"Website: {host}\nUse at most {n_sub} subtopics in total (a hard limit).\n\nPage titles:\n"
               + "\n".join(f"- {line(p)}" for p in rows))
    topics = _flat(data)
    if len(topics) > n_sub * 1.3:
        job.log(f"{len(topics)} subtopics proposed, asking MiniMax to merge them to {n_sub}")
        data = ask(f"Website: {host}\nThis topic list has {len(topics)} subtopics. Merge the closest ones so "
                   f"there are at most {n_sub} subtopics in total, keeping the same JSON format.\n\n"
                   + json.dumps(data, ensure_ascii=False))
        topics = _flat(data)
    if not topics:
        raise ValueError("MiniMax didn't return a topic list - try again.")
    return topics


# ==========================================================================
# 3. sort the pages (Jev)
# ==========================================================================
def sort_pages(job: MapJob, host: str, pages: List[Dict], broads: List[str], topics: List[Dict], jev) -> None:
    """Sets page['b'] (broad indexes) and page['s'] (subtopic indexes) on every page."""
    by_broad = defaultdict(list)
    for i, t in enumerate(topics):
        by_broad[t["broad"]].append(i)
    covers = {b: [topics[t]["name"] for t in by_broad[b]][:8] for b in broads}
    queue = sort_into_broads(job, host, pages, broads, {b: {"covers": covers[b]} for b in broads}, jev)
    sort_into_subtopics(job, host, pages, broads, topics, queue, jev)


def sort_into_broads(job: MapJob, host: str, pages: List[Dict], broads: List[str], extra: Dict[str, Dict], jev):
    """Jev sorts every page into a broad topic (its 2nd best too, if close). Sets page['b'] and
    clears page['s']. Returns {broad index: [(page index, primary?)]}. extra: {broad: what Jev
    is told about it - "covers" (its subtopics) or "about"}."""
    todo = [i for i, p in enumerate(pages) if p["type"] not in SKIP_TYPES and p["title"]]
    for p in pages:
        p["b"], p["s"] = [], []
    job.set("sorting", f"Sorting {len(todo):,} pages into the {len(broads)} broad topics (Jev)...")
    state = {"website": host,
             "subjects": {f"b{i}": {"subject": b, **{k: v for k, v in (extra.get(b) or {}).items() if v}}
                          for i, b in enumerate(broads)}}
    crit = {f"b{i}": b for i, b in enumerate(broads)}
    crit["none"] = "None of these (company, legal, login or pricing page, or another subject)"
    spec = {f"p{i}": {"type": "choice", "criteria": crit,
                      "instructions": {"page": _page_obj(pages[i]["title"], pages[i]["meta"], pages[i]["type"],
                                                         pages[i].get("outline", "")),
                                       "question": "Which subject in `subjects` is `page` mainly about?"}}
            for i in todo}
    a1 = _batched(jev, "sort", state, spec)
    queue = defaultdict(list)     # broad index -> [(page index, primary?)]
    for i in todo:
        ans = a1.get(f"p{i}", {})
        if not ans or ans.get("choice") == "none":
            continue
        ranked = sorted(((v, c) for c, v in ans.get("probabilities", {}).items() if c != "none"), reverse=True)
        for rank, (v, c) in enumerate(ranked[:2]):
            if rank == 0 or v >= SECOND_BROAD:
                bi = int(c[1:])
                pages[i]["b"].append(bi)
                queue[bi].append((i, rank == 0))
    return queue


def sort_into_subtopics(job: MapJob, host: str, pages: List[Dict], broads: List[str], topics: List[Dict],
                        queue, jev) -> None:
    """Jev sorts each broad topic's pages into its subtopics. Sets page['s']."""
    by_broad = defaultdict(list)
    for i, t in enumerate(topics):
        by_broad[t["broad"]].append(i)
    job.set("sorting", f"Sorting pages into subtopics, one broad topic at a time ({len(topics)} subtopics)...")
    for n, (bi, items) in enumerate(sorted(queue.items())):
        subs = by_broad[broads[bi]]
        if not subs:
            continue
        state = {"website": host, "subject": broads[bi],
                 "subtopics": {f"s{t}": {"subtopic": topics[t]["name"], "what": topics[t]["about"],
                                         "not_for": topics[t]["not_for"]} for t in subs}}
        crit = {f"s{t}": topics[t]["name"] for t in subs}
        crit["none"] = "None of these subtopics"
        spec = {f"p{i}": {"type": "choice", "criteria": crit,
                          "instructions": {"page": _page_obj(pages[i]["title"], pages[i]["meta"], pages[i]["type"],
                                                             pages[i].get("outline", "")),
                                           "question": "Which subtopic in `subtopics` is `page` mainly about?"}}
                for i, _ in items}
        ans = _batched(jev, "sort", state, spec)
        for i, primary in items:
            a = ans.get(f"p{i}")
            if not a or a.get("choice") == "none":
                continue
            probs = a.get("probabilities", {})
            if primary:
                picked = [int(c[1:]) for c, v in probs.items() if c != "none" and (v >= SUB_KEEP or c == a["choice"])]
            else:
                picked = [int(a["choice"][1:])] if a.get("confidence", 0) >= 0.5 else []
            pages[i]["s"] = sorted(set(pages[i]["s"]) | set(picked))
        job.stage = f"Sorting pages into subtopics: {n + 1} / {len(queue)} broad topics"


def build_map(job: MapJob, site: str, sitemap_url: str, find_sitemaps: Callable) -> None:
    t0 = time.time()
    host = host_of(site)
    sitemaps = find_sitemaps(site, sitemap_url)
    pages = read_site(job, site, sitemaps)
    build_from_pages(job, host, site, pages, sitemaps, t0)


def build_from_pages(job: MapJob, host: str, site: str, pages: List[Dict], sitemaps: List[str], t0=None) -> Dict:
    t0 = t0 or time.time()
    jev = _jev()
    try:
        if MOCK:                                   # offline demo: made-up topics in one go
            topics = name_topics(job, host, pages)
            broads = list(dict.fromkeys(t["broad"] for t in topics))
            sort_pages(job, host, pages, broads, topics, jev)
        else:                                      # small steps: no MiniMax answer too big to finish
            named = name_broads(job, host, pages)
            broads = [b["name"] for b in named]
            queue = sort_into_broads(job, host, pages, broads, {b["name"]: {"about": b["about"]} for b in named}, jev)
            members = {bi: [i for i, primary in items if primary] for bi, items in queue.items()}
            topics = name_subtopics(job, host, pages, named, members)
            used = list(dict.fromkeys(t["broad"] for t in topics))
            if len(used) < len(broads):            # a broad topic no page went to: drop it, renumber
                keep = {broads.index(b): k for k, b in enumerate(used)}
                queue = {keep[bi]: items for bi, items in queue.items() if bi in keep}
                for p in pages:
                    p["b"] = [keep[b] for b in p["b"] if b in keep]
                broads = used
            sort_into_subtopics(job, host, pages, broads, topics, queue, jev)
    finally:
        jev.close()
    bidx = {b: i for i, b in enumerate(broads)}
    for p in pages:      # "Guide to X - " / "X | Brand" leftovers from the site's title format
        p["title"] = re.sub(r"\s+[-|–—]\s*$", "", p["title"]).strip() or p["title"]
    data = {
        "host": host, "site": site, "sitemaps": sitemaps,
        "created": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0),
        "broad": broads,
        "topics": [{"name": t["name"], "broad": bidx[t["broad"]], "about": t["about"], "not_for": t["not_for"]}
                   for t in topics],
        "pages": [[p["title"], p["url"], page_types.label(p["type"]) or "", p["b"], p["s"]] for p in pages],
        "cost": {"jev": round(jev.stats.cost, 4), "jev_tokens": jev.stats.total_tokens, "mock": MOCK},
    }
    _save(os.path.join(_dir(host), "map.json"), data)
    job.result.update({"host": host, "pages": len(pages), "topics": len(topics)})
    job.set("done", f"Map ready: {len(broads)} broad topics, {len(topics)} subtopics, {len(pages):,} pages "
                    f"in {round(time.time() - t0)}s (Jev ${jev.stats.cost:.3f}).")
    return data


# ==========================================================================
# 3a. page roles: what part each page plays in its subtopic (Jev, once per site)
# ==========================================================================
ROLES = {
    "intro": "Introduces or defines the subject: what it is, why it matters (a beginner's overview)",
    "howto": "A how-to guide or walkthrough for doing it, step by step",
    "list": "A checklist, template, set of examples, or list of tools or tips",
    "compare": "A comparison: X vs Y, alternatives, or a review of options",
    "product": "The site's own product, feature, integration, use-case or pricing page",
    "news": "News, an announcement, a case study or a report",
    "other": "None of these",
}


COMMERCIAL_TYPES = {"product / feature page", "solution page", "use-case page", "integration page", "home page"}


def assign_roles(m: Dict, jev=None, only: Optional[Iterable[int]] = None,
                 outlines: Optional[Dict[str, str]] = None) -> List[str]:
    """
    One Jev Choice per page with a subtopic: which role it plays. Product-type pages need no
    question. Returns one role per page - or, with only=[row indexes], one per listed row.
    `outlines` ({url: outline}; default: the site's page cache) - the intro page becomes the
    cluster's hub, so Jev reads what the page covers, not just its title.
    """
    jev = jev or jl.JevClient()
    if outlines is None:
        outlines = sitemap_source.cached_outlines(m.get("host", "")) if sitemap_source.OUTLINES else {}
    rows = list(only) if only is not None else list(range(len(m["pages"])))
    out = [""] * len(m["pages"])
    spec = {}
    for i in rows:
        title, url, label, broads, subs = m["pages"][i]
        if not subs:
            continue
        if label in COMMERCIAL_TYPES:
            out[i] = "product"
            continue
        o = outlines.get(url, "")
        spec[f"p{i}"] = {"type": "choice", "criteria": dict(ROLES), "instructions": {
            "page": {"title": title, **({"page_type": label} if label else {}), **({"outline": o} if o else {})},
            "question": ("What kind of page is `page`, judging by its title and outline?" if o else
                         "What kind of page is `page`, judging by its title?")}}
    if spec:
        ans = _batched(jev, "roles" if "roles" in jev.stats.tokens else "stage3", {"task": "page roles"}, spec)
        for k, a in ans.items():
            if a.get("choice") in ROLES:
                out[int(k[1:])] = a["choice"]
    return [out[i] for i in rows] if only is not None else out


# ==========================================================================
# 3b. keep a map current: place pages published after the map was built
# ==========================================================================
NEW_SUBTOPIC_SYSTEM = """You maintain a website's topical map for internal linking.
Some new pages fit none of the existing subtopics. Propose the fewest new subtopics that
cover them. Return JSON only:
{"new": [{"broad": "...", "name": "...", "about": "...", "not_for": "...", "pages": [0, 2]}]}
Rules:
- "broad" must be one of the existing broad topics, copied exactly, unless none fits at all.
- Never repeat or rename an existing subtopic; a new one must be a different subject.
- Name subjects, never page formats ("Content refresh", not "Checklists").
- "about": one short line on what belongs; "not_for": the nearest existing subtopic it must
  not swallow. "pages": the numbers of the new pages it covers.
- A page that is about no real subject (company, legal, pricing) goes in no subtopic."""
NEW_SUB_FIT = 0.70       # an existing page joins a new subtopic from this Jev yes/no score


def place_pages(host: str, m: Dict, new_pages: List[Dict], jev, job: Optional["MapJob"] = None) -> Dict:
    """
    Add pages the map doesn't know yet (published after it was built) - without a rebuild.
      1  Jev sorts them exactly like the build did: broad topic, then subtopic ("none" allowed)
      2  only pages that fit no subtopic go to MiniMax, which proposes new subtopic(s)
      3  Jev re-checks the existing pages of that broad topic against each new subtopic,
         so older pages on the same subject join it too
    new_pages: [{"url", "title", "meta", "type"}]. Changes m in place and saves it.
    Returns {"placed": n, "new_subtopics": [names], "joined": n, "unplaced": n}.
    """
    job = job or MapJob("map", host, "")
    report = {"placed": 0, "new_subtopics": [], "joined": 0, "unplaced": 0}
    pages = [dict(p) for p in new_pages if p.get("title") and p.get("type") not in SKIP_TYPES]
    if not pages:
        return report
    broads = m["broad"]
    topics = [{"broad": broads[t["broad"]], "name": t["name"], "about": t.get("about", ""),
               "not_for": t.get("not_for", "")} for t in m["topics"]]
    # 1. Jev places them (same questions as the build)
    sort_pages(job, host, pages, broads, topics, jev)
    orphans = [i for i, p in enumerate(pages) if not p["s"]]
    report["placed"] = len(pages) - len(orphans)
    # 2. MiniMax names a subtopic for pages nothing fits
    if orphans:
        proposals = _propose_subtopics(job, host, m, [pages[i] for i in orphans])
        for prop in proposals:
            if prop["broad"] not in broads:
                broads.append(prop["broad"])
            bi = broads.index(prop["broad"])
            m["topics"].append({"name": prop["name"], "broad": bi, "about": prop["about"],
                                "not_for": prop["not_for"], "added": time.strftime("%Y-%m-%d")})
            si = len(m["topics"]) - 1
            report["new_subtopics"].append(prop["name"])
            for k in prop["pages"]:
                if 0 <= k < len(orphans):
                    p = pages[orphans[k]]
                    p["s"] = sorted(set(p["s"]) | {si})
                    p["b"] = sorted(set(p["b"]) | {bi})
            # 3. older pages of that broad topic that are really about the new subtopic join it
            report["joined"] += _join_new_subtopic(jev, host, m, si)
    report["unplaced"] = sum(1 for p in pages if not p["s"])
    roles = m.get("roles")
    for p in pages:
        m["pages"].append([p["title"], p["url"], page_types.label(p["type"]) or "", p["b"], p["s"]])
        if roles is not None:
            roles.append("")
    if roles is not None:          # roles for the new rows only (one cheap Jev question each)
        new_rows = range(len(m["pages"]) - len(pages), len(m["pages"]))
        for i, r in zip(new_rows, assign_roles(m, jev, only=new_rows, outlines={
                **(sitemap_source.cached_outlines(host) if sitemap_source.OUTLINES else {}),
                **{p["url"]: p["outline"] for p in pages if p.get("outline")}})):
            roles[i] = r
    m.setdefault("updates", []).append({"date": time.strftime("%Y-%m-%d %H:%M"), **report,
                                        "pages": [p["url"] for p in pages]})
    _save(os.path.join(_dir(host), "map.json"), m)
    return report


def _propose_subtopics(job, host: str, m: Dict, pages: List[Dict]) -> List[Dict]:
    if MOCK:     # offline: one subtopic per page, named after its title (meaningless, free)
        return [{"broad": m["broad"][0], "name": p["title"][:60], "about": f"Pages about {p['title'][:60]}",
                 "not_for": "", "pages": [k]} for k, p in enumerate(pages[:20])]
    import llm_proposer_minimax as mm
    lines = ["Existing broad topics and their subtopics:"]
    for bi, b in enumerate(m["broad"]):
        subs = [t["name"] for t in m["topics"] if t["broad"] == bi]
        lines.append(f"- {b}: " + "; ".join(subs))
    lines.append("\nNew pages that fit no existing subtopic:")
    for k, p in enumerate(pages[:60]):
        lines.append(f"{k}. {p['title']}" + (f" — {p['meta'][:160]}" if p.get("meta") else ""))
    try:
        data = _stream_minimax(mm, f"Website: {host}\n" + "\n".join(lines), job, system=NEW_SUBTOPIC_SYSTEM,
                               key="new", what="naming a new subtopic")
    except ValueError as exc:          # no answer: the pages stay without a subtopic this time
        job.log(str(exc))
        return []
    known = {t["name"].lower() for t in m["topics"]}
    out = []
    for n in data.get("new", []):
        name = (n.get("name") or "").strip()
        if not name or name.lower() in known or not (n.get("broad") or "").strip():
            continue
        known.add(name.lower())
        out.append({"broad": n["broad"].strip(), "name": name, "about": (n.get("about") or "").strip(),
                    "not_for": (n.get("not_for") or "").strip(),
                    "pages": [int(k) for k in n.get("pages", []) if str(k).isdigit()]})
    return out


def _join_new_subtopic(jev, host: str, m: Dict, si: int) -> int:
    """Jev yes/no: is each existing page of this broad topic mainly about the new subtopic?"""
    t = m["topics"][si]
    rows = [i for i, row in enumerate(m["pages"]) if t["broad"] in row[3]]
    if not rows:
        return 0
    state = {"website": host, "subtopic": {"name": t["name"], "what": t["about"], "not_for": t["not_for"]}}
    outlines = sitemap_source.cached_outlines(host) if sitemap_source.OUTLINES else {}
    spec = {f"p{i}": {"type": "noul", "criteria": {"true": "The page is mainly about the subtopic",
                                                   "false": "The page is about something else, or only mentions it"},
                      "instructions": {"page": _page_obj(m["pages"][i][0], "", "", outlines.get(m["pages"][i][1], "")),
                                       "question": "Is `page` mainly about `subtopic`?"}}
            for i in rows}
    ans = _batched(jev, "sort", state, spec)
    joined = 0
    for i in rows:
        if ans.get(f"p{i}", {}).get("noul", 0.0) >= NEW_SUB_FIT:
            m["pages"][i][4] = sorted(set(m["pages"][i][4]) | {si})
            joined += 1
    return joined


# ==========================================================================
# 4. score one page against the map (Jev)
# ==========================================================================
def _topic_spec(broads, topics, unit):
    spec = {}
    for i, b in enumerate(broads):
        spec[f"B{i}"] = {"subject": b, "covers": [t["name"] for t in topics if t["broad"] == i][:8]}
    for i, t in enumerate(topics):
        spec[f"S{i}"] = {"subtopic": t["name"], "what": t.get("about", ""), "part_of": broads[t["broad"]]}
    return {qid: {"type": "score", "criteria": RUBRIC,
                  "instructions": {"topic": obj, "question": f"How much does {TEXT[unit]} discuss `topic`?"}}
            for qid, obj in spec.items()}


def _keep(ans, floor=0.5):
    out = {"s": {}, "b": {}}
    for q, a in ans.items():
        v = a.get("score", 0.0)
        if v >= floor:
            out["s" if q.startswith("S") else "b"][int(q[1:])] = round(v, 2)
    return out


def score_page(job: MapJob, host: str, url: str, detect_page: Callable, fetch: Callable = None) -> Dict:
    t0 = time.time()
    m = load_map(host)
    if not m:
        raise ValueError("Build this site's map first.")
    job.set("fetch", "Fetching the page and finding the article...")
    try:
        html = (fetch or sitemap_source.fetch)(url)
    except Exception as exc:
        raise ValueError(f"Couldn't fetch that page ({type(exc).__name__}). The site may block automated "
                         f"visits, or the page may be gone.") from exc
    page = detect_page(html, url)
    linkable = {mtc.norm(p[1]): p[1] for p in m["pages"]}
    stripped, original = mtc.strip_internal_links(page["body_html"], page["url"], linkable)
    nodes = parse_post(stripped).nodes
    if not any(jl.is_linkable(n) for n in nodes):
        raise ValueError("Couldn't find any article text on that page.")
    sections = jl.build_sections(nodes)
    title = page["title"]
    heads = [n.text for n in nodes if n.tag_name in ("h2", "h3")]
    intro = " ".join(n.text for n in sections[0]["nodes"])[:1500] if sections else ""
    units = [("post", "post", {"article_title": title, "headings": " | ".join(heads)[:2500], "intro": intro})]
    node_sec = {}
    for si, s in enumerate(sections):
        units.append(("section", f"s{si}", {"article_title": title, "section_heading": s["heading"],
                                            "section_text": " ".join(n.text for n in s["nodes"])[:3000]}))
    for si, s in enumerate(sections):
        for n in s["nodes"]:
            node_sec[n.node_id] = si
            if jl.is_linkable(n):
                units.append(("paragraph", n.node_id, {"article_title": title, "section_heading": s["heading"],
                                                       "paragraph": n.text[:2000]}))
    specs = {u: _topic_spec(m["broad"], m["topics"], u) for u in TEXT}
    job.set("scoring", f"Jev is rating {len(m['topics']) + len(m['broad'])} topics against the whole page, "
                       f"{len(sections)} sections and {len(units) - 1 - len(sections)} paragraphs...")
    jev = _jev()
    res = {"post": {}, "section": {}, "paragraph": {}}
    done = [0]

    def run(u):
        level, uid, state = u
        out = {}
        for c in _chunks(state, specs[level]):
            out.update(_ask(jev, "score", state, c))
        done[0] += 1
        job.stage = f"Jev is rating the topics: {done[0]:,} / {len(units):,} parts of the page"
        return level, uid, _keep(out)
    try:
        with ThreadPoolExecutor(WORKERS) as ex:
            for level, uid, sc in ex.map(run, units):
                res[level][uid] = sc
    finally:
        jev.close()

    # where the page's current internal links sit (same locator as the scorer)
    pool, index = {}, {}
    for i, p in enumerate(m["pages"]):
        k = mtc.link_key(p[1], m["site"])
        pool[k] = {"id": i, "title": p[0], "url": p[1]}
        index[k] = i
    mtc.alias_same_titles(pool)
    gold, _ = mtc.locate_links(nodes, original, pool, m["site"])
    paras, para_of = [], {}
    for si, s in enumerate(sections):
        for n in s["nodes"]:
            if n.node_id in res["paragraph"]:
                para_of[n.node_id] = len(paras)
                paras.append({"id": n.node_id, "sec": si, "tag": n.tag_name, "text": n.text[:320],
                              **res["paragraph"][n.node_id]})
    links = []
    for nid, anchor, ck in gold:
        pi = index.get(ck)
        if pi is None:
            pi = next((index[k] for k, p in pool.items() if p.get("canon") == ck and k in index), None)
        links.append({"anchor": anchor, "page": pi, "node": nid, "para": para_of.get(nid), "sec": node_sec.get(nid)})
    out = {"id": page_id(url), "url": page["url"], "title": title,
           "post": res["post"]["post"], "sections": [{"h": s["heading"], **res["section"][f"s{si}"]}
                                                    for si, s in enumerate(sections)],
           "paras": paras, "links": links, "links_found": len(original),
           "scored": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0),
           "cost": {"jev": round(jev.stats.cost, 4), "mock": MOCK}}
    _save(os.path.join(_dir(host), "posts", f"{out['id']}.json"), out)
    job.result.update({"page_id": out["id"]})
    job.set("done", f"Scored in {out['seconds']}s (Jev ${jev.stats.cost:.3f}).")
    return out


# ==========================================================================
# storage
# ==========================================================================
def load_map(host: str) -> Optional[Dict]:
    return _load(os.path.join(_dir(host), "map.json"))


def load_page(host: str, pid: str) -> Optional[Dict]:
    if not re.fullmatch(r"[0-9a-f]{12}", pid or ""):
        return None
    return _load(os.path.join(_dir(host), "posts", f"{pid}.json"))


def scored_pages(host: str) -> List[str]:
    d = os.path.join(_dir(host), "posts")
    return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json")) if os.path.isdir(d) else []


def list_maps() -> List[Dict]:
    out = []
    if not os.path.isdir(MAPS_DIR):
        return out
    for name in sorted(os.listdir(MAPS_DIR)):
        m = _load(os.path.join(MAPS_DIR, name, "map.json"))
        if m:
            out.append({"host": m["host"], "pages": len(m["pages"]), "broad": len(m["broad"]),
                        "topics": len(m["topics"]), "created": m["created"], "scored": len(scored_pages(m["host"]))})
    return out


# ==========================================================================
# API
# ==========================================================================
try:   # request bodies (module level: the app resolves annotations by name)
    from pydantic import BaseModel

    class MapIn(BaseModel):
        site: str
        sitemap_url: str = ""
        rebuild: bool = False

    class PageIn(BaseModel):
        url: str
        rescore: bool = False
except ImportError:     # offline scripts don't need the API
    pass


def make_router(check: Callable, find_sitemaps: Callable, detect_page: Callable):
    from fastapi import APIRouter, Header, HTTPException

    r = APIRouter(prefix="/api/maps")

    @r.get("")
    def maps(x_app_password: Optional[str] = Header(None)):
        check(x_app_password)
        return {"maps": list_maps(), "mock": MOCK}

    @r.post("")
    def new_map(body: MapIn, x_app_password: Optional[str] = Header(None)):
        check(x_app_password)
        if not body.site.strip():
            raise HTTPException(400, "Enter a website address.")
        site = site_root(body.site)
        host = host_of(site)
        if not host or "." not in host:
            raise HTTPException(400, "That doesn't look like a website address.")
        if load_map(host) and not body.rebuild:
            return {"host": host, "ready": True}
        job = start("map", host, "", lambda j: build_map(j, site, body.sitemap_url.strip(), find_sitemaps))
        return {"host": host, "job": job.id}

    @r.get("/jobs/{job_id}")
    def job_status(job_id: str, x_app_password: Optional[str] = Header(None)):
        check(x_app_password)
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, "That job isn't on the server any more - it restarted (the free server "
                                     "restarts when it's been idle or updated). Start it again.")
        return job.view()

    @r.get("/{host}")
    def get_map(host: str, x_app_password: Optional[str] = Header(None)):
        check(x_app_password)
        m = load_map(host)
        if not m:
            raise HTTPException(404, "No map for that site yet.")
        return {**m, "ids": [page_id(p[1]) for p in m["pages"]], "scored": scored_pages(host)}

    @r.get("/{host}/pages/{pid}")
    def get_page(host: str, pid: str, x_app_password: Optional[str] = Header(None)):
        check(x_app_password)
        p = load_page(host, pid)
        if not p:
            raise HTTPException(404, "That page hasn't been scored yet.")
        return p

    @r.post("/{host}/pages")
    def score(host: str, body: PageIn, x_app_password: Optional[str] = Header(None)):
        check(x_app_password)
        m = load_map(host)
        if not m:
            raise HTTPException(404, "No map for that site yet.")
        if host_of(body.url) != host:
            raise HTTPException(400, "That page isn't on this site.")
        pid = page_id(body.url)
        if load_page(host, pid) and not body.rescore:
            return {"page_id": pid, "ready": True}
        job = start("page", host, pid, lambda j: score_page(j, host, body.url, detect_page))
        return {"page_id": pid, "job": job.id}

    return r
