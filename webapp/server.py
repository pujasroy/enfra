"""
webapp/server.py - the full interlinking engine as a small web app (FastAPI).
==============================================================================

WHAT IT DOES
  Paste any page's HTML -> find the article body (no nav / sidebar / footer / CTAs)
  -> strip its internal links (BEFORE) -> run pipeline.py with an inventory built from
  the site's sitemap -> AFTER, with the report. Also serves the topic-map endpoints
  (/api/maps, from topic_maps.py).

Run locally (from the repo root):
    pip install -r webapp/requirements.txt
    uvicorn webapp.server:app --reload --port 8000     # then open http://localhost:8000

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
import time
import traceback
import uuid
from typing import Dict, List, Optional
from urllib.parse import urljoin, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _load_dotenv(path):
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(os.path.join(ROOT, ".env"))
if os.environ.get("DEMO_MOCK") == "1":
    os.environ["JEV_MOCK"] = "1"
os.environ.setdefault("JEV_QUIET", "0")          # progress lines feed the "please wait" panel

from bs4 import BeautifulSoup                     # noqa: E402
from fastapi import FastAPI, Header, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles      # noqa: E402
from pydantic import BaseModel                   # noqa: E402

if os.environ.get("DEMO_MOCK") == "1":            # no MiniMax calls in the offline demo
    import llm_proposer_minimax as _mm
    _mm.propose_edits_for_nodes_batch = lambda nc, all_nodes_in_order=None, return_debug=False: \
        ([], None, None) if return_debug else []

import make_test_case as mtc                      # noqa: E402
import page_types                                 # noqa: E402
import pipeline                                   # noqa: E402
import sitemap_source                             # noqa: E402
from render_report import _ADDED_STYLE, _anchor_set, _highlight  # noqa: E402

MAX_HTML_BYTES = 3_000_000
MAX_PAGES_TO_FETCH = int(os.environ.get("MAX_PAGES_TO_FETCH", "1500"))
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
# every run is saved here as a complete test case (run_case.py / score_against_gold.py read it)
RUNS_DIR = os.environ.get("RUNS_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs"))

app = FastAPI(title="Enfra internal-link refresh")


# --------------------------------------------------------------------------
# Progress: everything the engine prints while a job runs goes to that job.
# One job runs at a time (others wait), so a single "current job" is enough.
# --------------------------------------------------------------------------
class _Tee(io.TextIOBase):
    def __init__(self, real):
        self.real = real
        self.job: Optional["Job"] = None
        self._buf = ""

    def write(self, s):
        self.real.write(s)
        if self.job is not None:
            self._buf += s
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                if line.strip():
                    self.job.log(line.strip())
        return len(s)

    def flush(self):
        self.real.flush()


TEE = _Tee(sys.stdout)
sys.stdout = TEE
RUN_LOCK = threading.Lock()


class Job:
    def __init__(self, html: str, page_url: str, sitemap_url: str):
        self.id = uuid.uuid4().hex[:12]
        self.html, self.page_url, self.sitemap_url = html, page_url, sitemap_url
        self.status = "queued"          # queued -> preparing -> before_ready -> linking -> done | error
        self.stage = "Waiting for the previous refresh to finish..."
        self.lines: List[str] = []
        self.created = time.time()
        self.result: Dict = {}
        self.error = ""
        self.saved: Dict = {}            # what save_run() needs, filled in as the run goes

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
def _meta(soup, **attrs) -> str:
    t = soup.find("meta", attrs=attrs)
    return (t.get("content") or "").strip() if t else ""


def detect_page(html: str, page_url: str = "") -> Dict:
    soup = BeautifulSoup(html, "html.parser")
    canon = soup.find("link", rel=lambda v: v and "canonical" in (v if isinstance(v, list) else [v]))
    url = (page_url or (canon.get("href") if canon else "") or _meta(soup, property="og:url")).strip()
    if not url or not urlparse(url).netloc:
        raise ValueError("Couldn't tell which site this page is from. Paste the page's URL in the "
                         "'Page URL' box (the HTML has no canonical link or og:url).")
    title = (_meta(soup, property="og:title") or
             (soup.find("h1").get_text(" ", strip=True) if soup.find("h1") else "") or
             (soup.title.get_text(strip=True) if soup.title else url))
    title = re.split(r"\s+[|–—-]\s+[^|–—-]+$", title)[0].strip()
    body = mtc.article_body(soup)
    if body is None or len(body.get_text(" ", strip=True)) < 200:
        # a bare content fragment (no <article>/<main>): use all of it, minus page furniture
        body = BeautifulSoup(html, "html.parser")
        for t in body.find_all(["nav", "aside", "footer", "header", "form", "script", "style", "noscript",
                                "iframe", "button"]):
            t.decompose()
    return {"url": url, "title": title, "meta": _meta(soup, name="description"),
            "body_html": body.decode_contents() if hasattr(body, "decode_contents") else str(body)}


def find_sitemaps(site: str, given: str = "") -> List[str]:
    if given:
        return [given]
    out = []
    try:
        for line in sitemap_source.fetch(urljoin(site, "/robots.txt"), timeout=10).splitlines():
            if line.lower().startswith("sitemap:"):
                out.append(line.split(":", 1)[1].strip())
    except Exception:
        pass
    if out:
        return list(dict.fromkeys(out))
    for path in ("/sitemap_index.xml", "/sitemap.xml", "/wp-sitemap.xml", "/post-sitemap.xml"):
        try:
            if "<loc>" in sitemap_source.fetch(urljoin(site, path), timeout=10):
                return [urljoin(site, path)]
        except Exception:
            continue
    raise ValueError("Couldn't find this site's sitemap. Paste its URL in the 'Sitemap URL' box "
                     "(usually https://<site>/sitemap.xml or /sitemap_index.xml).")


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

    def list_inventory(self):
        return [{"id": pid, "link": p["url"], "title": {"rendered": p["title"]}, "excerpt": {"rendered": ""},
                 "status": "publish", "modified": "", "meta_description": p.get("meta", ""),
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
    with RUN_LOCK:
        TEE.job = job
        try:
            _run(job)
        except ValueError as exc:
            job.error, job.status = str(exc), "error"
        except Exception as exc:
            traceback.print_exc()
            job.error, job.status = f"{type(exc).__name__}: {exc}", "error"
        finally:
            TEE.job = None
            try:
                save_run(job)
            except Exception:
                traceback.print_exc()          # saving must never break a run


def _slug(s: str, n: int = 50) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (s or "").lower()).strip("-")[:n] or "page"


def save_run(job: Job):
    """
    webapp/runs/<time>_<site>_<post>/ - a complete test case:
      input.html          what was pasted
      case.json           post, site, answer-key size, status / error
      seed.json           the post (links removed) + every page of the site (title, meta, type)
      gold.json           the post's original internal links = the answer key
      report_web.json     the engine's full output (edits, Jev scores per term, cost)
      report_web.html     before / after side by side, every edit with its reason
      log.txt             the progress lines shown while it ran
    Score it later:  python3 run_case.py webapp/runs/<folder> --compare web
    """
    s = job.saved
    host = urlparse((s.get("page") or {}).get("url", "")).netloc or "unknown-site"
    name = f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(job.created))}_{_slug(host, 30)}_" \
           f"{_slug(urlparse((s.get('page') or {}).get('url', '')).path, 40)}"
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
                 "meta_description": p.get("meta", ""), "page_type": p.get("page_type") or "blog"}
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
    with open(os.path.join(d, "case.json"), "w", encoding="utf-8") as fh:
        _json.dump(case, fh, indent=1)
    job.result["saved_to"] = os.path.relpath(d, ROOT) if os.path.abspath(d).startswith(ROOT) else d


def _run(job: Job):
    t0 = time.time()
    job.set("preparing", "Finding the article content (ignoring navigation, sidebars, footers, CTAs)...")
    page = detect_page(job.html, job.page_url)
    site = f"{urlparse(page['url']).scheme or 'https'}://{urlparse(page['url']).netloc}"

    job.set("preparing", f"Reading {urlparse(site).netloc}'s sitemap...")
    sitemaps = find_sitemaps(site, job.sitemap_url)
    typed = mtc.site_inventory(sitemaps, page["url"])          # whole site, typed, junk + other languages out
    if not typed:
        raise ValueError("The sitemap lists no pages from this site.")
    linkable = {mtc.norm(u): u for u, _ in typed}
    stripped, original = mtc.strip_internal_links(page["body_html"], page["url"], linkable)
    job.saved.update({"page": page, "original": original})
    job.result.update({
        "post": {"url": page["url"], "title": page["title"]},
        "before_html": stripped,
        "original_links": [{"anchor": g["anchor_text"], "url": g["resolved_url"]} for g in original],
        "inventory_size": len(typed),
    })
    job.set("before_ready", f"Removed {len(original)} internal links. Site inventory: {len(typed):,} pages.")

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
                      "meta": m.get("meta", ""), "page_type": t})
    post = {"url": page["url"], "title": page["title"], "meta": page["meta"], "content": stripped,
            "page_type": "blog"}
    wp = PastedSite(post, pages)
    job.saved["wp"] = wp

    job.set("linking", "Choosing links with Jev (term matching, then the fallback for the rest)...")
    res = pipeline.refresh_internal_links(wp.post_id, wp, dry_run=True)
    job.saved["res"] = res
    if res.notes and not res.applied_edits:
        raise RuntimeError(" ".join(res.notes))

    added = _anchor_set(BeautifulSoup(res.new_html, "html.parser")) - _anchor_set(BeautifulSoup(stripped, "html.parser"))
    after = _highlight(res.new_html, added, _ADDED_STYLE, "Added by the refresh")
    by_url = {p["url"].rstrip("/"): p for p in wp.posts.values()}
    edits = []
    for e in res.applied_edits:
        target = by_url.get((e.new_href or "").rstrip("/"), {})
        edits.append({"operation": e.operation.value, "anchor": e.new_anchor_text, "url": e.new_href,
                      "page_title": target.get("title", ""), "page_type": target.get("page_type", ""),
                      "was": e.match_anchor_text if e.operation.value == "GENERATED_INJECTION" else None,
                      "needs_review": bool(e.requires_review), "reason": e.reason})
    orig_pages = {mtc.norm(g["resolved_url"]) for g in original}
    our_pages = {mtc.norm(e["url"]) for e in edits if e["url"]}
    stats = res.jev_stats
    job.result.update({
        "after_html": after,
        "after_html_clean": res.new_html,
        "edits": edits,
        "safety_passed": res.safety_check_passed,
        "needs_review": res.requires_review,
        "summary": {
            "links_added": len(edits),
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
    job.set("done", f"Done: {len(edits)} links added in {round(time.time() - t0)}s.")


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
class JobIn(BaseModel):
    html: str
    page_url: str = ""
    sitemap_url: str = ""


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
    job = Job(body.html, body.page_url.strip(), body.sitemap_url.strip())
    JOBS[job.id] = job
    threading.Thread(target=run_job, args=(job,), daemon=True).start()
    return {"id": job.id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, x_app_password: Optional[str] = Header(None)):
    _check(x_app_password)
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "That refresh isn't on this server any more - start a new one.")
    return JSONResponse(job.view())


# topical maps of any site (topic_maps.py); the map page is map_web/ (Netlify, or /map/ here)
import topic_maps                                  # noqa: E402

app.include_router(topic_maps.make_router(_check, find_sitemaps, detect_page))


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC), name="static")
MAP_WEB = os.path.join(ROOT, "map_web")
if os.path.isdir(MAP_WEB):
    app.mount("/map", StaticFiles(directory=MAP_WEB, html=True), name="map")
