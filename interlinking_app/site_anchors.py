"""
site_anchors.py - how the site's own editors already link (anchor text -> page).
=================================================================================

WHERE IT SITS
  term_linker.py treats these as the strongest terms there are. pipeline.py loads
  them per refresh, leaving out links FROM the post being refreshed (so it can't copy
  its own links, and a test case can't leak its answer key).

HOW IT WORKS
  Built once per site: read every post, keep only its internal links as
  (source post id, anchor text, target URL). Content itself is never stored.

    python3 site_anchors.py --wp http://127.0.0.1:8000      # a WordPress site
    python3 site_anchors.py --seed tests/<case>/seed.json   # a test case

MAIN FUNCTIONS
  build_from_wp / build_from_seed   build and save      load(site_key, exclude_source)
  extract(posts, known_urls)        the links themselves
"""
from __future__ import annotations

import _paths  # noqa: F401  (finds the shared core/ folder)
import data_dir
import argparse
import json
import os
import re
import threading
import time
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import urljoin, urldefrag, urlparse

from bs4 import BeautifulSoup

INVENTORY_DIR = os.environ.get("INVENTORY_DIR", data_dir.path("inventory"))

# anchors that say nothing about the target page
JUNK = {"here", "click here", "this", "this post", "this article", "read more", "learn more", "more",
        "link", "this guide", "our guide", "this page", "source", "website", "see more", "continue reading"}


def _safe(site_key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", site_key.lower()).strip("_") or "site"


def path_for(site_key: str) -> str:
    return os.path.join(INVENTORY_DIR, f"{_safe(site_key)}_anchors.json")


def _norm_url(u: str) -> str:
    return urldefrag(u)[0].rstrip("/")


def extract(posts: Iterable[Tuple[int, str, str]], known_urls: Iterable[str]) -> List[Tuple[int, str, str]]:
    """posts: (post_id, post_url, html). Returns (source_id, anchor, target_url) for internal post links."""
    known = {_norm_url(u): u for u in known_urls}
    out = []
    for pid, url, html in posts:
        if not html:
            continue
        for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
            href = urljoin(url or "", a["href"].strip())
            target = known.get(_norm_url(href))
            anchor = re.sub(r"\s+", " ", a.get_text(" ", strip=True)).strip(" .,:;")
            if not target or _norm_url(target) == _norm_url(url or ""):
                continue
            if not anchor or anchor.lower() in JUNK or len(anchor.split()) > 6:
                continue
            out.append((int(pid), anchor, target))
    return out


def save(site_key: str, links: List[Tuple[int, str, str]]) -> str:
    os.makedirs(INVENTORY_DIR, exist_ok=True)
    p = path_for(site_key)
    tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"     # two runs may save at once
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"built_at": time.time(), "links": links}, fh)
    os.replace(tmp, p)
    return p


def load(site_key: str, exclude_source: Optional[int] = None) -> Dict[str, Dict[str, int]]:
    """{anchor: {target_url: count}}, ignoring links that come from `exclude_source`."""
    p = path_for(site_key)
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as fh:
        data = json.load(fh)
    out: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for src, anchor, target in data.get("links", []):
        if exclude_source is not None and int(src) == int(exclude_source):
            continue
        out[anchor][target] += 1
    return {a: dict(t) for a, t in out.items()}


def build_from_wp(base_url: str, site_key: Optional[str] = None) -> str:
    from wp_client import WordPressClient
    wp = WordPressClient(base_url)
    pages = wp.list_candidate_pages()          # includes rendered content, one pass
    links = extract(((p["id"], p["url"], p.get("content", "")) for p in pages), (p["url"] for p in pages))
    return save(site_key or urlparse(base_url).netloc, links), len(pages), len(links)


def build_from_seed(seed_path: str, site_key: str) -> str:
    with open(seed_path, encoding="utf-8") as fh:
        seed = json.load(fh)
    links = extract(((p["id"], p["url"], p.get("content_raw", "")) for p in seed), (p["url"] for p in seed))
    return save(site_key, links), len(seed), len(links)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wp", help="WordPress base URL, e.g. http://127.0.0.1:8000")
    ap.add_argument("--seed", help="a test case seed.json")
    ap.add_argument("--site-key", help="defaults to the WordPress host (what the pipeline uses)")
    a = ap.parse_args()
    if a.wp:
        path, n_posts, n_links = build_from_wp(a.wp, a.site_key)
    elif a.seed:
        path, n_posts, n_links = build_from_seed(a.seed, a.site_key or "127.0.0.1:8000")
    else:
        ap.error("give --wp or --seed")
    print(f"{n_links} internal links from {n_posts} posts -> {path}")
