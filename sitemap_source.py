"""
sitemap_source.py
=================
Inventory pages that don't come from the WordPress REST API: a client's
marketing site on another CMS, a help centre, or a whole site on Webflow /
HubSpot / Framer. Every CMS publishes a sitemap, so that's the one source
that works for every client.

  sitemap_entries(sitemap)   every (url, sitemap it was listed in), following
                             sitemap indexes
  fetch_metas(urls, site)    title + meta description per URL - fetched ONCE
                             per URL and cached (inventory/<site>_page_meta.json);
                             a refresh only fetches URLs it hasn't seen
  stable_id(url)             a fixed numeric id for a non-WordPress page, far
                             above WordPress's own ids so the two never collide

Only titles and meta descriptions are kept - never page content.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, Iterable, List, Optional, Tuple

INVENTORY_DIR = os.environ.get("INVENTORY_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "inventory"))
UA = "Mozilla/5.0 (compatible; EnfraInterlinker/1.0; +https://enfra.ai)"
ID_BASE = 10 ** 12          # WordPress ids are far below this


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
    from bs4 import BeautifulSoup
    s = BeautifulSoup(html, "html.parser")
    t = (s.find("meta", property="og:title") or {}).get("content") or (s.title.get_text(strip=True) if s.title else "")
    t = re.split(r"\s+[|–—-]\s+[^|–—-]+$", t.strip())[0] if t else ""
    m = ((s.find("meta", attrs={"name": "description"}) or {}).get("content")
         or (s.find("meta", property="og:description") or {}).get("content") or "")
    return t.strip(), m.strip()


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
    todo = [u for u in dict.fromkeys(urls) if u not in cache or "error" in cache[u]]

    def get(u):
        try:
            t, m = page_meta(fetcher(u))
            return u, {"title": t, "meta": m}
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
        with open(path + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(cache, fh)
        os.replace(path + ".tmp", path)
    return cache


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
                     "meta_description": m.get("meta", ""), "status": "publish", "modified": "",
                     "_sitemap": src, "_source": "sitemap"})
    return rows
