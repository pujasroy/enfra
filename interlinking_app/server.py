"""
interlinking_app/server.py - the topical map + interlinking app (FastAPI).
=========================================================================

WHAT IT DOES
  Paste a post's HTML + the site's domain ->
    1  find the article body (no nav / sidebar / footer / CTAs), strip its internal links (BEFORE)
    2  read the site's pages from its sitemap (titles + meta descriptions)
    3  the site's topical map: loaded, or built once (topic_maps.py) -> "current map"
    4  run pipeline.py with topics on (TOPIC_PIPELINE=1): the post is placed into the map
       -> "map with your post", then linked to its own cluster (hub + spokes,
       cluster_linker.py) and, per paragraph, to any other page it mentions -> AFTER
  The screen shows the two maps and the cluster first, then before / after with every link
  coloured by route: cluster link vs paragraph match.

Run locally (from the repo root):
    pip install -r requirements.txt                   # once, from the top folder
    cd interlinking_app && uvicorn server:app --reload --port 8000   # then open http://localhost:8000

ENVIRONMENT (on the server - never in the browser)
  TYPESAFE_API_KEY    Jev (required)
  MINIMAX_API_KEY     MiniMax (required)
  APP_PASSWORD        optional; testers send it as the X-App-Password header
  MAX_PAGES_TO_FETCH  titles + metas fetched per site (default 1500)
  DEMO_MOCK=1         offline demo: fake Jev, no MiniMax (free, meaningless picks)

Everything learned about a site (inventory, titles, Jev answers, shortlists) is cached
on disk, so a second run on the same site is faster and cheaper.

MAIN NAMES
  create_job / get_job   POST /api/jobs, GET /api/jobs/{id} (runs in a background thread)
  PastedSite             the wp_client stand-in for a pasted page
"""
from __future__ import annotations

import io
import os
import re
import sys
import threading
import contextvars
import concurrent.futures as _futures
import time
import traceback
import uuid
from typing import Dict, List, Optional
from urllib.parse import urljoin, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _paths  # noqa: E402,F401  (finds core/ and map_app/)
import data_dir  # noqa: E402

ROOT = data_dir.DATA
data_dir.load_env()
if os.environ.get("DEMO_MOCK") == "1":
    os.environ["JEV_MOCK"] = "1"
os.environ.setdefault("JEV_QUIET", "0")          # progress lines feed the "please wait" panel
os.environ.setdefault("TOPIC_PIPELINE", "1")     # the web app always shows the topic map + cluster links

from bs4 import BeautifulSoup                     # noqa: E402
from fastapi import FastAPI, Header, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles      # noqa: E402
from pydantic import BaseModel                   # noqa: E402

if os.environ.get("DEMO_MOCK") == "1":            # no MiniMax calls in the offline demo
    import llm_proposer_minimax as _mm
    _mm.propose_edits_for_nodes_batch = lambda nc, all_nodes_in_order=None, return_debug=False, **k: \
        ([], None, None) if return_debug else []

import copy                                       # noqa: E402

import make_test_case as mtc                      # noqa: E402
from site_pages import detect_page, find_sitemaps, site_root  # noqa: E402,F401  (core/site_pages.py)
import topic_engine                               # noqa: E402
import topic_maps as tm                           # noqa: E402

topic_engine.ON = os.environ.get("TOPIC_PIPELINE", "1") == "1"   # whatever imported topic_engine first
import page_types                                 # noqa: E402
import pipeline                                   # noqa: E402
import inbound                                    # noqa: E402
import jev_linker                                 # noqa: E402
import sitemap_source                             # noqa: E402
from render_report import _ADDED_STYLE, _anchor_set, _highlight  # noqa: E402

MAX_HTML_BYTES = 3_000_000
MAX_PAGES_TO_FETCH = int(os.environ.get("MAX_PAGES_TO_FETCH", "1500"))
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
# every run is saved here as a complete test case (run_case.py / score_against_gold.py read it)
RUNS_DIR = os.environ.get("RUNS_DIR", data_dir.path("runs"))

app = FastAPI(title="Enfra internal-link refresh")


# --------------------------------------------------------------------------
# Progress: everything the engine prints while a job runs goes to THAT job's log - even from the
# worker threads it starts (Jev / MiniMax requests in parallel). The job travels in a context
# variable, and every thread pool copies the context into its threads (below), so two runs going
# at once each see only their own lines.
# --------------------------------------------------------------------------
CURRENT_JOB: contextvars.ContextVar = contextvars.ContextVar("current_job", default=None)

_orig_submit = _futures.ThreadPoolExecutor.submit


def _submit_with_context(self, fn, *args, **kwargs):
    return _orig_submit(self, contextvars.copy_context().run, fn, *args, **kwargs)


_futures.ThreadPoolExecutor.submit = _submit_with_context     # .map() goes through submit too


class _Tee(io.TextIOBase):
    def __init__(self, real):
        self.real = real
        self._bufs: Dict[tuple, str] = {}       # per (run, thread): print() writes text and "\n" separately
        self._lock = threading.Lock()

    def write(self, s):
        self.real.write(s)
        job = CURRENT_JOB.get()
        if job is not None:
            key = (job.id, threading.get_ident())
            with self._lock:
                buf = self._bufs.get(key, "") + s
                lines = buf.split("\n")
                self._bufs[key] = lines.pop()
            for line in lines:
                if line.strip():
                    job.log(line.strip())
        return len(s)

    def flush(self):
        self.real.flush()

    def done(self, job):
        with self._lock:
            for key in [k for k in self._bufs if k[0] == job.id]:
                self._bufs.pop(key, None)


TEE = _Tee(sys.stdout)
sys.stdout = TEE

# How many refreshes run at once; the rest wait their turn (and see their place in the queue).
# The Starter server (512 MB) is comfortable with 2.
MAX_RUNS = max(1, int(os.environ.get("MAX_RUNS", "2")))
_SLOTS = threading.BoundedSemaphore(MAX_RUNS)
_QUEUE: List["Job"] = []
_QUEUE_LOCK = threading.Lock()


def _show_queue():
    with _QUEUE_LOCK:
        for i, j in enumerate(_QUEUE):
            j.stage = (f"Waiting for a free slot - {MAX_RUNS} refreshes are already running"
                       + (f", and {i} more waiting ahead of you" if i else "") + "...")


class Job:
    def __init__(self, html: str, page_url: str, sitemap_url: str, domain: str = ""):
        self.id = uuid.uuid4().hex[:12]
        self.html, self.page_url, self.sitemap_url, self.domain = html, page_url, sitemap_url, domain
        # queued -> preparing -> before_ready -> mapping -> map_ready -> linking -> done | error
        self.status = "queued"
        self.stage = "Starting..."
        self.lines: List[str] = []
        self.created = time.time()
        self.result: Dict = {}
        self.error = ""
        self.saved: Dict = {}            # what save_run() needs, filled in as the run goes
        self.client_id = ""

    def log(self, line: str):
        self.lines.append(line[:300])
        self.lines = self.lines[-60:]

    def set(self, status: str, stage: str):
        self.status, self.stage = status, stage
        self.log(stage)

    def view(self) -> Dict:
        return {"id": self.id, "status": self.status, "stage": self.stage, "log": self.lines[-12:],
                "error": self.error, **self.result}


JOBS: Dict[str, Job] = {}


# --------------------------------------------------------------------------
# Page -> article body -> BEFORE
# --------------------------------------------------------------------------










# --------------------------------------------------------------------------
# A pasted page + its site's inventory, behaving like WordPressClient
# --------------------------------------------------------------------------
class PastedSite:
    def __init__(self, post: Dict, pages: List[Dict]):
        host = urlparse(post["url"]).netloc
        self.base_url = f"https://{host}"
        self.post_id = sitemap_source.stable_id(post["url"])
        self.posts = {self.post_id: {**post, "id": self.post_id}}
        for p in pages:
            pid = sitemap_source.stable_id(p["url"])
            if pid != self.post_id:
                self.posts[pid] = {**p, "id": pid}

    def fetch_post_html(self, post_id):
        return self.posts[post_id].get("content", "")

    def resolve_permalink(self, post_id):
        return self.posts[post_id]["url"]

    def post_is_valid_target(self, post_id):
        return post_id in self.posts

    def push_post_html(self, post_id, html):
        raise RuntimeError("the web demo never writes to a site")

    # the editor's links are kept as published: never repaired, repointed or removed
    @property
    def repair_links(self) -> bool:
        return not KEEP_EDITOR_LINKS

    def list_inventory(self):
        return [{"id": pid, "link": p["url"], "title": {"rendered": p["title"]}, "excerpt": {"rendered": ""},
                 "status": "publish", "modified": "", "meta_description": p.get("meta", ""),
                 "_outline": p.get("outline", ""),
                 "_page_type": p.get("page_type") or ("blog" if pid == self.post_id else None)}
                for pid, p in self.posts.items()]

    def live_permalinks(self):
        return {p["url"] for p in self.posts.values()}

    def list_candidate_pages(self):
        return [{"id": pid, "url": p["url"], "content": ""} for pid, p in self.posts.items()]


# --------------------------------------------------------------------------
# The job
# --------------------------------------------------------------------------
def run_job(job: Job):
    with _QUEUE_LOCK:
        _QUEUE.append(job)
    _show_queue()
    _SLOTS.acquire()
    with _QUEUE_LOCK:
        _QUEUE.remove(job)
    _show_queue()
    try:
        CURRENT_JOB.set(job)
        try:
            _run(job)
        except ValueError as exc:
            job.error, job.status = str(exc), "error"
        except Exception as exc:
            traceback.print_exc()
            job.error, job.status = f"{type(exc).__name__}: {exc}", "error"
        finally:
            try:
                save_run(job)
            except Exception:
                traceback.print_exc()          # saving must never break a run
    finally:
        TEE.done(job)
        _SLOTS.release()                       # the next refresh in the queue starts now


def _slug(s: str, n: int = 50) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (s or "").lower()).strip("-")[:n] or "page"


def save_run(job: Job):
    """
    runs/<time>_<site>_<post>/ (in the top folder) - a complete test case:
      input.html          what was pasted
      case.json           post, site, answer-key size, status / error
      seed.json           the post (as published, or links removed with KEEP_EDITOR_LINKS=0) + every page of the site
      gold.json           the post's original internal links = the answer key
      report_web.json     the engine's full output (edits, Jev scores per term, cost)
      report_web.html     before / after side by side, every edit with its reason
      log.txt             the progress lines shown while it ran
      inbound.json        part 3: each older post - Jev's score, paragraph and words, how it was linked or why not
    Score it later:  python3 run_case.py ../runs/<folder> --compare web
    """
    s = job.saved
    host = urlparse((s.get("page") or {}).get("url", "")).netloc or "unknown-site"
    name = f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(job.created))}_{_slug(host, 30)}_" \
           f"{_slug(urlparse((s.get('page') or {}).get('url', '')).path, 40)}_{job.id[:6]}"   # two runs never share a folder
    d = os.path.join(RUNS_DIR, name)
    os.makedirs(d, exist_ok=True)
    import json as _json
    with open(os.path.join(d, "input.html"), "w", encoding="utf-8") as fh:
        fh.write(job.html)
    with open(os.path.join(d, "log.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(job.lines))
    case = {"name": name, "status": job.status, "error": job.error,
            "created": time.strftime("%Y-%m-%d %H:%M", time.localtime(job.created)),
            "source": {"type": "web", "page_url": job.page_url, "sitemap_url": job.sitemap_url}}
    wp, page = s.get("wp"), s.get("page")
    if wp is not None and page is not None:
        post = wp.posts[wp.post_id]
        seed = [{"id": pid, "title": p["title"], "url": p["url"], "status": "publish",
                 "content_raw": p.get("content", "") if pid == wp.post_id else "",
                 "meta_description": p.get("meta", ""), "outline": p.get("outline", ""),
                 "page_type": p.get("page_type") or "blog"}
                for pid, p in wp.posts.items()]
        case.update({"post_id": wp.post_id, "title": post["title"], "post_url": post["url"],
                     "site_url": wp.base_url, "pages": len(seed), "gold_links": len(s.get("original", []))})
        with open(os.path.join(d, "seed.json"), "w", encoding="utf-8") as fh:
            _json.dump(seed, fh)
        with open(os.path.join(d, "gold.json"), "w", encoding="utf-8") as fh:
            _json.dump({"original_links": s.get("original", [])}, fh, indent=1)
    res = s.get("res")
    if res is not None:
        with open(os.path.join(d, "report_web.json"), "w", encoding="utf-8") as fh:
            _json.dump({**res.to_json(), "jev_stats": res.jev_stats.lines() if res.jev_stats else [],
                        "summary": job.result.get("summary", {})}, fh, indent=1)
        from render_report import render_html_report
        render_html_report(res, case.get("title", ""), f"WEB RUN {name}", os.path.join(d, "report_web.html"))
    ib = (job.result or {}).get("inbound")
    if isinstance(ib, dict) and ib.get("sources") is not None:
        # every older post: its score, the paragraph and words Jev picked, how it was linked or why not
        drop = {"before_html", "after_html", "after_html_clean"}
        with open(os.path.join(d, "inbound.json"), "w", encoding="utf-8") as fh:
            _json.dump({**{k: v for k, v in ib.items() if k != "sources"},
                        "sources": [{k: v for k, v in src.items() if k not in drop} for src in ib["sources"]]},
                       fh, indent=1)
    with open(os.path.join(d, "case.json"), "w", encoding="utf-8") as fh:
        _json.dump(case, fh, indent=1)
    job.result["saved_to"] = os.path.relpath(d, ROOT) if os.path.abspath(d).startswith(ROOT) else d


CLUSTER_STYLE = ("background:#E4E9FB;color:#1F45AF;padding:1px 4px;border-radius:3px;"
                 "font-weight:600;text-decoration:none;box-shadow:inset 0 -2px 0 #2D5BD8;")
EDITOR_STYLE = ("color:#1C2B45;text-decoration:underline;text-decoration-color:#8793A6;"
                "text-decoration-thickness:2px;text-underline-offset:3px;")
EDITOR_TITLE = "Editor's link - kept exactly as published"
REPOINT_STYLE = ("background:#FDF0D5;color:#7A4B00;padding:1px 4px;border-radius:3px;font-weight:600;"
                 "text-decoration:none;box-shadow:inset 0 -2px 0 #C98A12;")
REPOINT_TITLE = "Editor's link repointed: Jev found a clearly better page for these words"
# the editor's internal links stay in the post (before AND after); KEEP_EDITOR_LINKS=0 = the old
# test mode, where they are removed first and the engine is scored on finding them again
KEEP_EDITOR_LINKS = os.environ.get("KEEP_EDITOR_LINKS", "1") == "1"


class _MapProgress(tm.MapJob):
    """A topic-map build reports into the refresh job's progress panel."""

    def __init__(self, job: "Job"):
        super().__init__("map", "", "")
        self.__dict__["_job"] = job

    def __setattr__(self, k, v):
        super().__setattr__(k, v)
        if k == "stage" and "_job" in self.__dict__:
            self._job.stage = v

    def log(self, line: str):
        super().log(line)
        self._job.log(line)


def map_view(m: Dict, before: Optional[Dict] = None, post_url: str = "", stats=None) -> Dict:
    """What the map screen draws: topics with page counts, and (after) where the post sits."""
    n_sub = [0] * len(m["topics"])
    broad_only = [0] * len(m["broad"])
    for row in m["pages"]:
        for s in row[4]:
            if s < len(n_sub):
                n_sub[s] += 1
        if not row[4]:
            for b in row[3]:
                broad_only[b] += 1
    out = {"broad": m["broad"], "pages": len(m["pages"]), "broad_only": broad_only,
           "topics": [{"name": t["name"], "broad": t["broad"], "about": t.get("about", ""), "n": n_sub[i]}
                      for i, t in enumerate(m["topics"])]}
    if before is None:
        return out
    known = {mtc.norm(r[1]) for r in before["pages"]}
    row = next((r for r in m["pages"] if mtc.norm(r[1]) == mtc.norm(post_url)), None)
    new_topics = list(range(len(before["topics"]), len(m["topics"])))
    for i in new_topics:
        out["topics"][i]["new"] = True
    out["post"] = {"in_map": row is not None, "was_in_map": mtc.norm(post_url) in known,
                   "broads": list(row[3]) if row else [], "subs": list(row[4]) if row else [],
                   "role": getattr(stats, "cluster_role", "") or "",
                   "new_subtopics": [m["topics"][i]["name"] for i in new_topics]}
    return out


def _why_not_linked(res, stats, r: Dict, st: str) -> str:
    """The real reason a cluster page that got a place has no link: the check that refused it,
    MiniMax not answering for that paragraph, or MiniMax leaving the page out."""
    pid = sitemap_source.stable_id(r["url"])
    node = next((t.get("node") for t in stats.cluster_targets if mtc.norm(t["url"]) == mtc.norm(r["url"])), "")
    for p, why in (res.rejected if res is not None else []):
        if p.target_post_id == pid:
            words = p.generated_text or p.new_anchor_text or ""
            return f'"{words}" was refused: {why}'
    if st == "minimax":
        if node and node in (getattr(stats, "minimax_failed", None) or []):
            return "MiniMax gave no answer for that paragraph (it timed out or answered garbled) - try again"
        return "MiniMax found no words in the chosen paragraph it could link or reword for this page"
    return "the phrase link was replaced by a stronger one in the same spot"


def cluster_view(stats, edits: List[Dict], res=None) -> Dict:
    """Every page of the post's cluster: linked how, or why not."""
    if stats is None:
        return {"note": "", "pages": []}
    by_url = {}
    for e in edits:
        if e["route"] == "cluster" and e["url"]:
            by_url.setdefault(mtc.norm(e["url"]), e)
    status = {mtc.norm(t["url"]): t["status"] for t in stats.cluster_targets}
    pages = []
    for r in stats.cluster_rated:
        k = mtc.norm(r["url"])
        e = by_url.get(k)
        st = status.get(k)
        if e is not None:
            state, detail = "linked", f'"{e["anchor"]}" - {e["how"]}'
        elif st == "repointed":
            state, detail = "linked", "an editor's link, repointed here by Jev (a clearly better fit)"
        elif st == "already linked":
            state, detail = "linked", ("the editor's link - kept as published" if KEEP_EDITOR_LINKS
                                       else "linked by the phrase match")
        elif st in ("term", "minimax"):
            state, detail = "missed", _why_not_linked(res, stats, r, st)
        elif st == "no place found":
            state, detail = "missed", "no paragraph talks about what the page covers"
        else:
            state, detail = "skipped", r["why"]
        pages.append({**r, "state": state, "detail": detail})
    return {"note": stats.cluster_note, "role": stats.cluster_role, "pages": pages}


def _editor_keys(html: str, base: str, linkable: Dict[str, str]) -> set:
    """(text, href) of every link in the post that points at a page of the site (not the post itself)."""
    from urllib.parse import urljoin
    out = set()
    for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        target = linkable.get(mtc.norm(urljoin(base, a["href"].strip())))
        if target and mtc.norm(target) != mtc.norm(base):
            out.add((a.get_text(strip=True), a.get("href")))
    return out


def _run(job: Job):
    t0 = time.time()
    job.set("preparing", "Finding the article content (ignoring navigation, sidebars, footers, CTAs)...")
    page = detect_page(job.html, job.page_url, job.domain)
    site = f"{urlparse(page['url']).scheme or 'https'}://{urlparse(page['url']).netloc}"

    job.set("preparing", f"Reading {urlparse(site).netloc}'s sitemap...")
    sitemaps = find_sitemaps(site, job.sitemap_url)
    typed = mtc.site_inventory(sitemaps, page["url"])          # whole site, typed, junk + other languages out
    if not typed:
        raise ValueError("The sitemap lists no pages from this site.")
    linkable = {mtc.norm(u): u for u, _ in typed}
    stripped, original = mtc.strip_internal_links(page["body_html"], page["url"], linkable,
                                                  unwrap=not KEEP_EDITOR_LINKS)
    editor_keys = _editor_keys(stripped, page["url"], linkable) if KEEP_EDITOR_LINKS else set()
    job.saved.update({"page": page, "original": original})
    job.result.update({
        "post": {"url": page["url"], "title": page["title"]},
        "before_html": _highlight(stripped, editor_keys, EDITOR_STYLE, EDITOR_TITLE),
        "editor_links_kept": KEEP_EDITOR_LINKS,
        "original_links": [{"anchor": g["anchor_text"], "url": g["resolved_url"]} for g in original],
        "inventory_size": len(typed),
    })
    job.set("before_ready", (f"Kept the editor's {len(original)} internal links" if KEEP_EDITOR_LINKS else
                             f"Removed {len(original)} internal links") + f". Site inventory: {len(typed):,} pages.")

    # titles + meta descriptions, fetched once per URL (cached on disk per site)
    site_key = urlparse(site).netloc
    to_fetch = [u for u, _ in typed][:MAX_PAGES_TO_FETCH]
    job.set("linking", f"Reading page titles and descriptions ({len(to_fetch):,} pages, cached after the first run)...")

    def prog(i, n):
        job.stage = f"Reading page titles and descriptions: {i:,} / {n:,} new pages"

    metas = sitemap_source.fetch_metas(to_fetch, site_key, workers=8, delay=0.1, progress=prog)
    pages = []
    for u, t in typed:
        m = metas.get(u, {})
        pages.append({"url": u, "title": m.get("title") or sitemap_source.slug_title(u),
                      "meta": m.get("meta", ""), "outline": m.get("outline", ""), "page_type": t})
    # the post's own outline: where it fits in the map is judged from what it covers, not just its title
    post_outline = sitemap_source.page_outline(job.html) if sitemap_source.OUTLINES else ""
    post = {"url": page["url"], "title": page["title"], "meta": page["meta"], "content": stripped,
            "outline": post_outline,
            "page_type": "blog"}
    wp = PastedSite(post, pages)
    job.saved["wp"] = wp

    # the site's topical map: loaded, or built once (the post is placed into it during linking)
    host = urlparse(page["url"]).netloc.lower()
    lock = tm.host_lock(host)
    if not lock.acquire(blocking=False):  # another refresh of this site is building / updating its map
        job.set("mapping", f"Another refresh is working on {host}'s topical map - using it as soon as it's ready...")
        lock.acquire()
    try:
        m = tm.load_map(host)
        if m is None:
            job.set("mapping", f"Building {host}'s topical map (once per site, a few minutes)...")
            fwd = _MapProgress(job)
            m = tm.build_from_pages(fwd, host, site, [{"url": p["url"], "title": p["title"], "meta": p["meta"],
                                                       "type": p["page_type"]} for p in pages], sitemaps)
    finally:
        lock.release()
    before_map = copy.deepcopy(m)
    job.result["map_before"] = map_view(before_map)
    job.set("map_ready", f"Topical map: {len(m['broad'])} broad topics, {len(m['topics'])} subtopics, "
                         f"{len(m['pages']):,} pages.")

    job.set("linking", "Placing your post in the map, then linking it to its cluster and, per paragraph, "
                       "to any other page it mentions...")
    res = pipeline.refresh_internal_links(wp.post_id, wp, dry_run=True)
    job.saved["res"] = res
    if res.notes and not res.applied_edits:
        raise RuntimeError(" ".join(res.notes))
    stats = res.jev_stats
    after_map = tm.load_map(host) or before_map
    job.result["map_after"] = map_view(after_map, before_map, page["url"], stats)

    # every link, by route: the post's own cluster first, then paragraph matches
    by_url = {p["url"].rstrip("/"): p for p in wp.posts.values()}
    cluster_status = {mtc.norm(t["url"]): t["status"] for t in (stats.cluster_targets if stats else [])}
    edits = []
    for e in res.applied_edits:
        target = by_url.get((e.new_href or "").rstrip("/"), {})
        op = e.operation.value
        if op == "URL_REPLACE":              # an editor link Jev moved to a clearly better page
            old = by_url.get(urljoin(page["url"], e.match_href or "").rstrip("/"), {})
            edits.append({"operation": op, "anchor": e.new_anchor_text, "url": e.new_href, "route": "repointed",
                          "how": f'the editor linked these words to "{old.get("title") or e.match_href}"; '
                                 "Jev rates this page a clearly better fit",
                          "node": e.node_id, "page_title": target.get("title", ""),
                          "page_type": target.get("page_type", ""), "was": None, "was_url": e.match_href,
                          "needs_review": True, "reason": e.reason})
            continue
        d = res.jev_decisions.get(e.node_id)
        phrase = d is not None and any(t.anchor == e.new_anchor_text and t.page.url.rstrip("/") == (e.new_href or "").rstrip("/")
                                       for t in d.term_links)
        if mtc.norm(e.new_href or "") in cluster_status:
            route = "cluster"
            how = ("added as a \"Related:\" line after the paragraph - no words in the post could carry this link"
                   if op == "RELATED_LINE" else
                   "MiniMax reworded a few words into the link" if op == "GENERATED_INJECTION" else
                   "exact phrase already in the post" if phrase else "MiniMax linked words already in the post")
        else:
            route = "paragraph"
            how = ("MiniMax reworded a few words into the link" if op == "GENERATED_INJECTION" else
                   "keyword match: the exact phrase names the page" if phrase else
                   "intent match: the paragraph is about the page (MiniMax chose the words)")
        edits.append({"operation": op, "anchor": e.new_anchor_text, "url": e.new_href, "route": route, "how": how,
                      "node": e.node_id,
                      "page_title": target.get("title", ""), "page_type": target.get("page_type", ""),
                      "was": e.match_anchor_text if op == "GENERATED_INJECTION" else None,
                      "needs_review": bool(e.requires_review), "reason": e.reason})
    edits.sort(key=lambda x: {"cluster": 0, "repointed": 1}.get(x["route"], 2))
    added = _anchor_set(BeautifulSoup(res.new_html, "html.parser")) - _anchor_set(BeautifulSoup(stripped, "html.parser"))
    repointed = {(e["anchor"].strip(), e["url"]) for e in edits if e["route"] == "repointed"}
    added = {k for k in added if (k[0], k[1]) not in repointed}
    in_cluster = {k for k in added if mtc.norm(k[1] or "") in cluster_status}
    after = _highlight(res.new_html, in_cluster, CLUSTER_STYLE, "Cluster link (the post's own topic cluster)")
    after = _highlight(after, added - in_cluster, _ADDED_STYLE, "Paragraph match (keyword or intent)")
    after = _highlight(after, editor_keys, EDITOR_STYLE, EDITOR_TITLE)
    after = _highlight(after, repointed, REPOINT_STYLE, REPOINT_TITLE)
    job.result["cluster"] = cluster_view(stats, edits, res)
    orig_pages = {mtc.norm(g["resolved_url"]) for g in original}
    our_pages = {mtc.norm(e["url"]) for e in edits if e["url"]}
    job.result.update({
        "after_html": after,
        "after_html_clean": res.new_html,
        "edits": edits,
        "notes": res.notes,
        "safety_passed": res.safety_check_passed,
        "needs_review": res.requires_review,
        "summary": {
            "links_added": sum(1 for e in edits if e["route"] != "repointed"),
            "editor_repointed": sum(1 for e in edits if e["route"] == "repointed"),
            "cluster_links": sum(1 for e in edits if e["route"] == "cluster"),
            "paragraph_links": sum(1 for e in edits if e["route"] == "paragraph"),
            "original_links": len(original),
            "original_pages": len(orig_pages),
            "same_pages_relinked": len(orig_pages & our_pages),
            "new_pages": len(our_pages - orig_pages),
            "jev_cost": round(stats.cost, 4) if stats else 0,
            "jev_tokens": stats.total_tokens if stats else 0,
            "seconds": round(time.time() - t0),
            "mock": os.environ.get("DEMO_MOCK") == "1",
        },
    })
    if inbound.ON:                        # so the page keeps checking for part 3 after "done"
        job.result["inbound"] = {"status": "running", "note": "Finding older posts that should link to this one..."}
    job.set("done", f"Done: {len(edits)} links added in {round(time.time() - t0)}s.")

    # Part 3: links INTO the new post from the site's older posts (inbound.py)
    if inbound.ON:
        _inbound(job, page, linkable, pages, post, stripped, site)


INBOUND_STYLE = ("background:#EFE7FB;color:#5B2BA8;padding:1px 4px;border-radius:3px;font-weight:600;"
                 "text-decoration:none;box-shadow:inset 0 -2px 0 #7C4DCC;")


def _inbound(job: "Job", page: Dict, linkable: Dict[str, str], pages: List[Dict], post: Dict, stripped: str,
             site: str) -> None:
    """Which older posts should link to this one, and exactly where - shown below the before / after."""
    t0 = time.time()
    if page.get("url_from") == "made up" and mtc.norm(page["url"]) not in linkable:
        job.result["inbound"] = {"status": "needs_url", "note": (
            "This post isn't on the site yet, so older posts have nothing to link to. Enter the URL it will "
            "have (Post URL, under \"Post URL and sitemap\") and run it again.")}
        return
    job.result["inbound"] = {"status": "running", "note": "Finding older posts that should link to this one..."}
    try:
        from inventory import Inventory
        _ib = inbound
        inv = Inventory.for_site(site)
        host = urlparse(page["url"]).netloc.lower()
        m = tm.load_map(host)
        st = topic_engine.SiteTopics(m, inv) if m else None
        new_id = sitemap_source.stable_id(page["url"])
        nodes = pipeline.parse_post(stripped).nodes
        heads = [n.text for n in nodes if n.tag_name in ("h2", "h3")]
        body = [n.text for n in nodes if n.tag_name not in ("h1", "h2", "h3", "h4", "h5", "h6")]
        new_state = {"article": {"title": page["title"], "headings": " | ".join(heads)[:2000],
                                 "intro": " ".join(body[:3])[:1200]}}
        new_dict = {k: v for k, v in post.items() if k != "content"}

        def make_site(old: Dict):
            old_post = {"url": old["url"], "title": old["title"], "meta": old.get("meta", ""),
                        "content": old["body_html"], "page_type": "blog"}
            wp = PastedSite(old_post, [p for p in pages if mtc.norm(p["url"]) != mtc.norm(old["url"])] + [new_dict])
            wp.target_id = new_id
            return wp

        def highlight(html: str, href: str) -> str:
            soup = BeautifulSoup(html, "html.parser")
            for a in soup.find_all("a", href=href):
                a["style"] = INBOUND_STYLE
                a["title"] = "The new post's link"
            return str(soup)

        res = _ib.run(jev_linker.JevClient(), inv, st, new_id, new_state, page["url"], page["title"], site,
                      make_site, detect_page, highlight, sitemap_source.fetch, say=lambda m: job.log(m))
        res["seconds"] = round(time.time() - t0)
        job.result["inbound"] = res
        linked = sum(1 for r in res["sources"] if r.get("status") == "linked")
        job.log(f"Inbound: {linked} of {len(res['sources'])} older posts now link to this one ({res['seconds']}s).")
    except Exception as exc:              # the outbound result above is already complete
        traceback.print_exc()
        job.result["inbound"] = {"status": "error", "note": f"Couldn't work out inbound links ({type(exc).__name__}: "
                                                           f"{str(exc)[:200]})"}


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
class JobIn(BaseModel):
    html: str
    domain: str = ""
    page_url: str = ""
    sitemap_url: str = ""
    client_id: str = ""          # the browser's id for this request: a retried request gets the same job


def _check(pw: Optional[str]):
    if APP_PASSWORD and pw != APP_PASSWORD:
        raise HTTPException(401, "Wrong or missing password.")


@app.get("/api/config")
def config():
    return {"needs_password": bool(APP_PASSWORD), "mock": os.environ.get("DEMO_MOCK") == "1"}


@app.post("/api/jobs")
def create_job(body: JobIn, x_app_password: Optional[str] = Header(None)):
    _check(x_app_password)
    if not body.html.strip():
        raise HTTPException(400, "Paste the page's HTML first.")
    if len(body.html.encode("utf-8")) > MAX_HTML_BYTES:
        raise HTTPException(413, "That HTML is over 3 MB - paste just the page, not a whole site export.")
    for old in [j for j in JOBS.values() if time.time() - j.created > 6 * 3600]:
        JOBS.pop(old.id, None)
    if body.domain.strip():
        try:
            site_root(body.domain)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
    cid = (body.client_id or "")[:64]
    if cid:
        same = next((j for j in JOBS.values() if j.client_id == cid), None)
        if same is not None:          # the browser retried after a dropped connection
            return {"id": same.id}
    job = Job(body.html, body.page_url.strip(), body.sitemap_url.strip(), body.domain.strip())
    job.client_id = cid
    JOBS[job.id] = job
    threading.Thread(target=run_job, args=(job,), daemon=True).start()
    return {"id": job.id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, x_app_password: Optional[str] = Header(None)):
    _check(x_app_password)
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "That refresh isn't on the server any more - it restarted (the free server "
                                 "restarts when it's been idle or updated). Start it again.")
    return JSONResponse(job.view())




@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC), name="static")
