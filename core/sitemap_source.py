"""
sitemap_source.py - inventory pages that don't come from WordPress.
====================================================================

WHERE IT SITS
  wp_client.list_inventory() (extra_sitemaps), the web app and topic_maps.py use it
  to list a site's pages from its sitemap - every CMS has one (Webflow, HubSpot, ...).

MAIN FUNCTIONS
  sitemap_entries(sitemap)   every (url, sitemap it was listed in), following sitemap indexes
  fetch_metas(urls, site)    title, meta description and outline per URL, fetched once and
                             cached in inventory/<site>_page_meta.json
  page_outline(html)         what the page covers, for Jev: its headings + its opening lines
  cached_outlines(site)      {url: outline} from that cache
  stable_id(url)             a fixed numeric id for a non-WordPress page (far above WP ids)
  inventory_rows(...)        pages ready for the inventory

Kept per page: title, meta description and a short OUTLINE (PAGE_OUTLINES=1, the default):
"Sections: <H2s> | Opens: <first ~60 words>". The page HTML is downloaded anyway for the title,
so the outline costs no extra request. Jev reads it where it judges one page at a time (does
this phrase / paragraph / article fit `page`?) - titles and metas are often vague ("IOP") or
written for clicks. Pages cached before outlines existed are re-read once.
"""
from __future__ import annotations

import data_dir
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, Iterable, List, Optional, Tuple

INVENTORY_DIR = os.environ.get("INVENTORY_DIR", data_dir.path("inventory"))
UA = "Mozilla/5.0 (compatible; EnfraInterlinker/1.0; +https://enfra.ai)"
ID_BASE = 10 ** 12          # WordPress ids are far below this
_SAVE_LOCK = threading.Lock()
OUTLINES = os.environ.get("PAGE_OUTLINES", "1") == "1"
OUTLINE_HEADINGS = 10       # at most this many section headings
OUTLINE_LEAD_WORDS = 60     # words of the page's opening
OUTLINE_MAX = 700           # characters, all in
_SKIP_HEADING = re.compile(r"(?i)^(table of contents|contents|in this (article|post|guide)|related|share|"
                           r"leave a (reply|comment)|comments?|about the author|subscribe|newsletter|"
                           r"recent posts|categories|tags|you (may|might) also like|sources|references)\b")
_SKIP_LEAD = re.compile(r"(?i)^(clinically |medically |fact[- ]checked|reviewed by|written by|by |updated|"
                        r"last updated|published|posted|reading time|\d+ min read|table of contents|home\b)")


def fetch(url: str, timeout: int = 20) -> str:
    import requests
    r = requests.get(url, headers={"User-Agent": UA}, timeout=timeout)
    r.raise_for_status()
    return r.text


_SITEMAP_CACHE: Dict[str, str] = {}      # one download per sitemap per run

# Child sitemaps of taxonomy / archive / media listings (Yoast, Rank Math, core
# wp-sitemap): category, tag, author, "<x>_topic", "<x>_type", series, ... These
# are archive pages, not content - the WordPress fetch never lists them either.
_TAXONOMY_SITEMAP = re.compile(
    r"(category|categories|post_tag|tag|tags|author|users|topic|_type|series|industry|archive|"
    r"taxonomies|video|image|news|locations?|format)[-_]?(sitemap)?\d*\.xml", re.I)


def sitemap_entries(sitemap: str, depth: int = 0, fetcher: Callable[[str], str] = None,
                    quiet: bool = False) -> List[Tuple[str, str]]:
    """[(page_url, sitemap_url)] - follows sitemap indexes two levels deep."""
    fetcher = fetcher or fetch
    if sitemap not in _SITEMAP_CACHE:
        t0 = time.time()
        if not quiet:
            print(f"  reading sitemap {sitemap} ...", flush=True)
        _SITEMAP_CACHE[sitemap] = (open(sitemap, encoding="utf-8").read() if os.path.exists(sitemap)
                                   else fetcher(sitemap))
        if not quiet:
            n = _SITEMAP_CACHE[sitemap].count("<loc>")
            print(f"    {n:,} entries, {len(_SITEMAP_CACHE[sitemap]) / 1e6:.1f} MB, {time.time() - t0:.0f}s", flush=True)
    xml = _SITEMAP_CACHE[sitemap]
    locs = [l.replace("&amp;", "&") for l in re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", xml)]
    if "<sitemapindex" in xml:
        out: List[Tuple[str, str]] = []
        if depth < 2:
            skipped = [l for l in locs if _TAXONOMY_SITEMAP.search(l.rsplit("/", 1)[-1])]
            if skipped and not quiet:
                print(f"    skipping {len(skipped)} archive / taxonomy sitemaps: "
                      + ", ".join(l.rsplit('/', 1)[-1] for l in skipped))
            for loc in (l for l in locs if l not in skipped):
                try:
                    out += sitemap_entries(loc, depth + 1, fetcher, quiet)
                except Exception as exc:          # one broken child sitemap shouldn't sink the rest
                    print(f"  [sitemap] skipped {loc}: {exc}")
        return out
    return [(u, sitemap) for u in locs]


def stable_id(url: str) -> int:
    key = re.sub(r"^https?://(www\.)?", "", url.split("#")[0]).rstrip("/").lower()
    return ID_BASE + int(hashlib.sha1(key.encode()).hexdigest()[:12], 16)


def page_meta(html: str) -> Tuple[str, str]:
    """(title, meta description) from a page's <head>."""
    t, m, _ = page_info(html, outline=False)
    return t, m


def page_info(html: str, outline: bool = True) -> Tuple[str, str, str]:
    """(title, meta description, outline) - one parse of the page."""
    from bs4 import BeautifulSoup
    s = BeautifulSoup(html, "html.parser")
    t = (s.find("meta", property="og:title") or {}).get("content") or (s.title.get_text(strip=True) if s.title else "")
    t = re.split(r"\s+[|–—-]\s+[^|–—-]+$", t.strip())[0] if t else ""
    m = ((s.find("meta", attrs={"name": "description"}) or {}).get("content")
         or (s.find("meta", property="og:description") or {}).get("content") or "")
    return t.strip(), m.strip(), (_outline(s, t.strip()) if outline else "")


def page_outline(html: str) -> str:
    return page_info(html)[2]


def _outline(soup, title: str = "") -> str:
    """'Sections: A · B · C | Opens: first words of the article' (empty when nothing readable)."""
    import site_pages
    try:
        body = site_pages.article_body(soup)
    except Exception:
        body = None
    if body is None:
        return ""
    clean = lambda x: re.sub(r"\s+", " ", x.get_text(" ", strip=True)).strip()
    heads = [clean(h) for h in body.find_all("h2")]
    if len(heads) < 3:
        heads = [clean(h) for h in body.find_all(["h2", "h3"])]
    tl = title.lower()
    seen, keep = set(), []
    for h in heads:
        k = h.lower().rstrip(":?.")
        if 3 <= len(h) <= 90 and k not in seen and k != tl and not _SKIP_HEADING.match(h):
            seen.add(k)
            keep.append(h)
    lead: List[str] = []
    for p in body.find_all("p"):
        txt = clean(p)
        if len(txt.split()) < 8 or _SKIP_LEAD.match(txt):
            continue
        lead.extend(txt.split())
        if len(lead) >= OUTLINE_LEAD_WORDS:
            break
    parts = []
    if keep:
        parts.append("Sections: " + " · ".join(keep[:OUTLINE_HEADINGS]))
    if lead:
        words = lead[:OUTLINE_LEAD_WORDS]
        parts.append("Opens: " + " ".join(words) + ("…" if len(lead) > len(words) else ""))
    out = " | ".join(parts)
    return out if len(out) <= OUTLINE_MAX else out[:OUTLINE_MAX - 1].rsplit(" ", 1)[0] + "…"


def _cache_path(site_key: str) -> str:
    safe = re.sub(r"[^a-z0-9]+", "_", site_key.lower()).strip("_") or "site"
    return os.path.join(INVENTORY_DIR, f"{safe}_page_meta.json")


def fetch_metas(urls: Iterable[str], site_key: str, workers: int = 6, delay: float = 0.2,
                fetcher: Callable[[str], str] = None,
                progress: Optional[Callable[[int, int], None]] = None) -> Dict[str, Dict[str, str]]:
    """{url: {"title", "meta"}} - only URLs never fetched before cost a request."""
    fetcher = fetcher or fetch
    path = _cache_path(site_key)
    cache: Dict[str, Dict[str, str]] = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    # pages read before outlines existed are read once more
    todo = [u for u in dict.fromkeys(urls) if u not in cache or "error" in cache[u]
            or (OUTLINES and "outline" not in cache[u])]

    def get(u):
        try:
            t, m, o = page_info(fetcher(u), outline=OUTLINES)
            return u, ({"title": t, "meta": m, "outline": o} if OUTLINES else {"title": t, "meta": m})
        except Exception as exc:
            return u, {"error": str(exc)[:120]}
        finally:
            time.sleep(delay)

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, (u, v) in enumerate(pool.map(get, todo), start=1):
                cache[u] = v
                if progress and (i % 10 == 0 or i == len(todo)):
                    progress(i, len(todo))
        os.makedirs(INVENTORY_DIR, exist_ok=True)
        with _SAVE_LOCK:                 # two refreshes of one site may save at once: keep both
            if os.path.exists(path):
                try:
                    with open(path, encoding="utf-8") as fh:
                        cache = {**json.load(fh), **cache}
                except (OSError, ValueError):
                    pass
            tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(cache, fh)
            os.replace(tmp, path)
    return cache


def cached_outlines(site_key: str) -> Dict[str, str]:
    """{url: outline} from fetch_metas' cache (empty if the site was never read)."""
    path = _cache_path(site_key)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return {}
    return {u: v.get("outline", "") for u, v in data.items() if isinstance(v, dict) and v.get("outline")}


def slug_title(url: str) -> str:
    slug = [s for s in url.rstrip("/").split("/") if s][-1] if url.rstrip("/").count("/") > 2 else "home"
    return re.sub(r"[-_]+", " ", slug).strip().capitalize()


def inventory_rows(sitemaps: Iterable[str], site_key: str, skip_urls: Iterable[str] = (),
                   fetcher: Callable[[str], str] = None, workers: int = 6) -> List[Dict]:
    """
    WordPress-REST-shaped rows (what inventory.page_from_wp reads) for every
    page in `sitemaps` that isn't junk and isn't already in `skip_urls`.
    """
    import page_types
    norm = lambda u: re.sub(r"^https?://(www\.)?", "", u.split("#")[0]).rstrip("/").lower()
    skip = {norm(u) for u in skip_urls}
    entries: Dict[str, str] = {}
    for sm in sitemaps:
        for url, src in sitemap_entries(sm, fetcher=fetcher):
            if norm(url) not in skip and not page_types.is_junk(url):
                entries.setdefault(url, src)
    metas = fetch_metas(entries, site_key, workers=workers, fetcher=fetcher)
    rows = []
    for url, src in entries.items():
        m = metas.get(url, {})
        title = m.get("title") or slug_title(url)
        rows.append({"id": stable_id(url), "link": url, "title": {"rendered": title},
                     "meta_description": m.get("meta", ""), "_outline": m.get("outline", ""),
                     "status": "publish", "modified": "",
                     "_sitemap": src, "_source": "sitemap"})
    return rows
