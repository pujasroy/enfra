"""
make_test_case.py - turn any real post into a test case (with its editor's links as the answer key).
=====================================================================================================

WHAT A TEST CASE IS
    A folder under tests/ with:
      case.json   which post, the site, where it came from
      seed.json   every page of the site: the test post with its internal links STRIPPED,
                  and every other page (title, URL, meta description, page type)
      gold.json   the links that were stripped, each with the paragraph it sat in - the
                  editor's choices, which run_case.py / score_against_gold.py score against
    No WordPress or server needed: run_case.py serves seed.json in memory.

HOW THE ARTICLE IS FOUND
    article_body() picks the most specific CMS container holding most of the text, then
    _strip_furniture() removes what isn't the editor's writing: related-post cards, tables
    of contents, author/share/subscribe boxes, CTA boxes. Only in-text links count as
    answers (_editorial: not buttons, not CTA arrows, not heading links).

COMMANDS
    from-url      a live article + its site's sitemap (the whole site is the inventory):
                    python3 make_test_case.py from-url --url https://zapier.com/blog/ai-orchestration/ \\
                        --sitemap https://zapier.com/sitemap.xml --name zapier-ai-orchestration
    from-seed     a WordPress-style seed file:  --seed site.json --post 12 --name site-12
    discover      sample a site's posts and keep the ones with the most internal links
                  (discover-all: every site in tests/sites.json)
    add-sitemap   widen a case's inventory with more sitemaps (only new pages are fetched)
    enrich        fetch real titles + meta descriptions for every page (polite, cached)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

import _paths  # noqa: F401  (finds core/)
# reading a site and a post lives in core/site_pages.py (both apps use it); re-exported here
from site_pages import (ACRONYMS, LINK_STYLE_TAGS, UA, _BLOCKS, _editorial, _fetch, _host,  # noqa: F401
                        _sitemap_urls, _strip_furniture, article_body, filter_urls, norm, site_inventory,
                        slug_title, strip_internal_links)

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(HERE, "tests")












def write_case(name: str, seed: List[Dict], post_id: int, gold: List[Dict], site_url: str, source: Dict) -> str:
    d = os.path.join(TESTS, name)
    os.makedirs(d, exist_ok=True)
    post = next(p for p in seed if int(p["id"]) == int(post_id))
    case = {"name": name, "post_id": int(post_id), "title": post["title"], "post_url": post["url"],
            "site_url": site_url, "pages": len(seed), "gold_links": len(gold), "source": source,
            "created": time.strftime("%Y-%m-%d %H:%M")}
    for fname, data in (("case.json", case), ("seed.json", seed), ("gold.json", {"original_links": gold})):
        with open(os.path.join(d, fname), "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1 if fname != "seed.json" else None)
    print(f"test case written: {d}")
    print(f"  post {post_id}: {post['title']!r}   pages: {len(seed)}   real internal links (answer key): {len(gold)}")
    return d


# --------------------------------------------------------------------------
def cmd_from_seed(a):
    seed = json.load(open(a.seed, encoding="utf-8"))
    for p in seed:
        p["id"] = int(p["id"])
    post = next((p for p in seed if p["id"] == a.post), None)
    if post is None:
        sys.exit(f"post {a.post} not in {a.seed}")
    linkable = {norm(p["url"]): p["url"] for p in seed}
    stripped, gold = strip_internal_links(post.get("content_raw", ""), post["url"], linkable)
    out = []
    for p in seed:
        q = {k: v for k, v in p.items() if k != "revisions"}
        if p["id"] == a.post:
            q["content_raw"] = stripped
        out.append(q)
    site = f"{urlparse(post['url']).scheme}://{urlparse(post['url']).netloc}"
    write_case(a.name, out, a.post, gold, site, {"type": "seed", "seed": a.seed})
























def build_url_case(url: str, html: str, urls, name: str, selector: Optional[str] = None,
                   source: Optional[Dict] = None) -> Optional[str]:
    """urls: [(url, page_type)] from site_inventory(), or plain URLs (typed by URL)."""
    import page_types
    typed = [(u, page_types.classify(u)) if isinstance(u, str) else tuple(u) for u in urls]
    urls = [u for u, _ in typed]
    type_of = dict(typed)
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.find("h1").get_text(" ", strip=True) if soup.find("h1")
             else (soup.title.get_text(strip=True) if soup.title else url))
    body = article_body(soup, selector)
    if body is None:
        print(f"  skip {url}: no article body found (pass --selector)")
        return None
    linkable = {norm(u): u for u in urls}
    stripped, gold = strip_internal_links(body.decode_contents(), url, linkable)
    seed = [{"id": 1, "title": title, "url": url, "status": "publish", "content_raw": stripped}]
    for i, u in enumerate((u for u in urls if norm(u) != norm(url)), start=2):
        seed.append({"id": i, "title": slug_title(u), "url": u, "status": "publish", "content_raw": "",
                     "title_source": "slug", "page_type": type_of.get(u, "page")})
    site = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
    from collections import Counter
    mix = Counter(type_of.get(u, "page") for u in urls)
    print(f"  inventory: {len(urls)} pages - " + ", ".join(f"{n} {t}" for t, n in mix.most_common()))
    return write_case(name, seed, 1, gold, site, source or {"type": "url", "url": url})


def _sitemaps(arg) -> List[str]:
    if isinstance(arg, list):
        out = []
        for x in arg:
            out += _sitemap_urls(x)
        return out
    return _sitemap_urls(arg)


def cmd_from_url_v2(a):
    urls = site_inventory(a.sitemap, a.url, a.path_prefix, a.exclude, blog_only=a.blog_only,
                          also_hosts=a.also_host or ())
    html = open(a.html, encoding="utf-8").read() if a.html else _fetch(a.url)
    d = build_url_case(a.url, html, urls, a.name, a.selector,
                       {"type": "url", "url": a.url, "sitemap": a.sitemap})
    if d:
        print(f"  titles are guessed from URL slugs - run `python3 make_test_case.py enrich {d}` for real titles + metas")


def discover(sitemap, name_prefix: str, path_prefix=None, exclude=None, sample=30, pick=2,
             min_links=6, selector=None, enrich=False, workers=6, seed=7, blog_only=False,
             also_hosts=()) -> List[str]:
    """
    Sample posts from a sitemap, keep the `pick` with the most internal links as
    test cases. path_prefix picks which pages may be TEST POSTS (e.g. /blog/);
    the inventory they link into is the whole site (unless blog_only).
    """
    import random
    all_urls = filter_urls(_sitemaps(sitemap), None, exclude)
    if not all_urls:
        print(f"[{name_prefix}] no URLs in the sitemap - check it / exclude")
        return []
    typed = site_inventory(sitemap, all_urls[0], path_prefix, exclude, blog_only=blog_only, also_hosts=also_hosts)
    urls = [u for u, _ in typed]
    home = _host(all_urls[0])                     # test posts come from the first sitemap's host (the blog)
    in_scope = [(u, t) for u, t in typed if _host(u) == home
                and (not path_prefix or urlparse(u).path.startswith(path_prefix))]
    posts = [u for u, t in in_scope if t == "blog"] or [u for u, t in in_scope if t in ("resource", "page")]
    if not posts:
        print(f"[{name_prefix}] no posts under {path_prefix!r}")
        return []
    rnd = random.Random(seed)
    sampled = rnd.sample(posts, min(sample, len(posts)))
    linkable = {norm(u): u for u in urls}
    print(f"[{name_prefix}] {len(urls)} linkable pages ({len(posts)} posts); "
          f"checking {len(sampled)} sampled posts for internal links...")

    def probe(u):
        try:
            html = _fetch(u)
            body = article_body(BeautifulSoup(html, "html.parser"), selector)
            if body is None:
                return u, html, 0
            n = sum(1 for x in body.find_all("a", href=True)
                    if norm(urljoin(u, x["href"])) in linkable and norm(urljoin(u, x["href"])) != norm(u))
            return u, html, n
        except Exception as exc:
            print(f"  ! {u}: {str(exc)[:80]}")
            return u, "", 0
        finally:
            time.sleep(0.2)

    done = {"n": 0}

    def probe_logged(u):
        r = probe(u)
        done["n"] += 1
        if done["n"] % 5 == 0 or done["n"] == len(sampled):
            print(f"  checked {done['n']}/{len(sampled)} posts", flush=True)
        return r

    with ThreadPoolExecutor(max_workers=workers) as pool:
        probed = sorted(pool.map(probe_logged, sampled), key=lambda r: -r[2])
    for u, _, n in probed[:min(8, len(probed))]:
        print(f"  {n:>3} internal links  {u}")
    made = []
    for u, html, n in probed:
        if len(made) >= pick or n < min_links:
            break
        slug = re.sub(r"[^a-z0-9]+", "-", urlparse(u).path.lower()).strip("-")[-40:]
        d = build_url_case(u, html, typed, f"{name_prefix}-{slug}", selector,
                           {"type": "discover", "url": u, "sitemap": sitemap, "links_found": n})
        if d:
            made.append(d)
    if enrich and made:
        enrich_case(made[0])                       # one fetch fills the shared cache...
        for d in made[1:]:
            enrich_case(d)                         # ...the rest reuse it
    if len(made) < pick:
        print(f"[{name_prefix}] only {len(made)} posts had >= {min_links} internal links in the sample "
              f"- raise --sample or lower --min-links")
    return made


def cmd_discover(a):
    discover(a.sitemap, a.name_prefix, a.path_prefix, a.exclude, a.sample, a.pick, a.min_links,
             a.selector, a.enrich, a.workers, blog_only=a.blog_only, also_hosts=a.also_host or ())


def cmd_discover_all(a):
    sites = json.load(open(a.config, encoding="utf-8"))
    made = []
    for site in sites:
        if a.only and site["name"] not in a.only.split(","):
            continue
        made += discover(site["sitemap"], site["name"], site.get("path_prefix"), site.get("exclude"),
                         site.get("sample", a.sample), site.get("pick", a.pick), site.get("min_links", a.min_links),
                         site.get("selector"), site.get("enrich", False) and not a.no_enrich, a.workers,
                         blog_only=site.get("blog_only", False), also_hosts=site.get("also_hosts", ()))
    print(f"\n{len(made)} test cases ready:")
    for d in made:
        print(f"  {d}")
    print("run them all:  python3 run_case.py --all tests --label <name>")




def add_sitemap(case_dir: str, sitemaps, exclude: Optional[str] = None, also_hosts=()) -> Dict:
    """
    Widen an existing case's inventory with more of the site (e.g. the root
    sitemap's product / use-case pages) WITHOUT re-downloading anything already
    there. The post's links to the newly added pages move into the answer key -
    but only where the engine is allowed to link (not CTA buttons, headings or
    one-line button blocks), so the score stays fair. Everything else is untouched.
    """
    import page_types
    d = case_dir.rstrip("/")
    case = json.load(open(os.path.join(d, "case.json"), encoding="utf-8"))
    seed = json.load(open(os.path.join(d, "seed.json"), encoding="utf-8"))
    gold_doc = json.load(open(os.path.join(d, "gold.json"), encoding="utf-8"))
    post = next(p for p in seed if int(p["id"]) == int(case["post_id"]))
    have = {norm(p["url"]) for p in seed}
    new = [(u, t) for u, t in site_inventory(sitemaps, post["url"], exclude=exclude, also_hosts=also_hosts)
           if norm(u) not in have]
    nid = max(int(p["id"]) for p in seed) + 1
    for u, t in new:
        seed.append({"id": nid, "title": slug_title(u) if urlparse(u).path.strip("/") else "Home", "url": u,
                     "status": "publish", "content_raw": "", "title_source": "slug", "page_type": t})
        nid += 1
    for p in seed:                                   # type the pages that were already there
        if int(p["id"]) != int(case["post_id"]) and not p.get("page_type"):
            p["page_type"] = page_types.classify(p["url"])

    added = {norm(u): u for u, _ in new}
    soup = BeautifulSoup(post["content_raw"], "html.parser")
    moved, kept_cta = [], 0
    for a in soup.find_all("a", href=True):
        target = added.get(norm(urljoin(post["url"], a["href"].strip())))
        if target is None:
            continue
        anchor = a.get_text(" ", strip=True)
        if not _editorial(a):
            kept_cta += 1                            # a CTA / button / heading link stays as it is
            continue
        moved.append({"anchor_text": anchor, "href": a["href"], "resolved_url": target})
        for inner in a.find_all(LINK_STYLE_TAGS):
            inner.unwrap()
        a.unwrap()
    post["content_raw"] = str(soup)
    gold_doc["original_links"] = gold_doc.get("original_links", []) + moved
    case["pages"] = len(seed)
    case["gold_links"] = len(gold_doc["original_links"])
    case.setdefault("sitemaps_added", []).extend(sitemaps if isinstance(sitemaps, list) else [sitemaps])
    for fname, data in (("case.json", case), ("seed.json", seed), ("gold.json", gold_doc)):
        with open(os.path.join(d, fname), "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1 if fname != "seed.json" else None)
    from collections import Counter
    print(f"[add-sitemap {case['name']}] +{len(new)} pages: "
          + ", ".join(f"{n} {t}" for t, n in Counter(t for _, t in new).most_common()))
    print(f"  {len(moved)} of the post's links now point into the inventory -> answer key "
          f"({case['gold_links']} real links total); {kept_cta} CTA/button links left as they were")
    for g in moved:
        print(f"    {g['anchor_text']!r} -> {g['resolved_url']}")
    print(f"  run `python3 make_test_case.py enrich {d}` for the new pages' real titles + metas "
          f"(only the {len(new)} new ones are fetched)")
    return {"added": len(new), "moved": len(moved)}


def cmd_add_sitemap(a):
    add_sitemap(a.case, a.sitemap, a.exclude, a.also_host or ())


def cmd_enrich(a):
    enrich_case(a.case, a.workers, a.delay, a.limit)


def enrich_case(case_dir: str, workers: int = 6, delay: float = 0.2, limit: int = 0):
    d = case_dir.rstrip("/")
    case = json.load(open(os.path.join(d, "case.json"), encoding="utf-8"))
    seed_path = os.path.join(d, "seed.json")
    seed = json.load(open(seed_path, encoding="utf-8"))
    cache_path = os.path.join(TESTS, "_page_meta_cache.json")
    cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    todo = [p for p in seed if int(p["id"]) != case["post_id"] and p["url"] not in cache]
    if limit:
        todo = todo[:limit]
    print(f"[enrich {case['name']}] {len(seed) - 1} pages, {len(seed) - 1 - len(todo)} already cached, "
          f"fetching {len(todo)} with {workers} workers (Ctrl+C is safe - progress is saved)")

    def get(p):
        try:
            s = BeautifulSoup(_fetch(p["url"], timeout=15), "html.parser")
            t = (s.find("meta", property="og:title") or {}).get("content") or (s.title.get_text(strip=True) if s.title else "")
            t = re.split(r"\s+[|–—-]\s+[^|–—-]+$", t.strip())[0] if t else ""
            m = ((s.find("meta", attrs={"name": "description"}) or {}).get("content")
                 or (s.find("meta", property="og:description") or {}).get("content") or "")
            return p["url"], {"title": t.strip(), "meta": m.strip()}
        except Exception as exc:
            return p["url"], {"error": str(exc)[:120]}
        finally:
            time.sleep(delay)

    done = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for url, info in pool.map(get, todo):
                cache[url] = info
                done += 1
                if done % 100 == 0:
                    json.dump(cache, open(cache_path, "w", encoding="utf-8"))
                    print(f"  {done}/{len(todo)}")
    finally:
        json.dump(cache, open(cache_path, "w", encoding="utf-8"))
    updated = errors = 0
    for p in seed:
        info = cache.get(p["url"])
        if not info or int(p["id"]) == case["post_id"]:
            continue
        if "error" in info:
            errors += 1
            continue
        if info.get("title"):
            p["title"] = info["title"]
            p["title_source"] = "fetched"
        if info.get("meta"):
            p["meta_description"] = info["meta"]
        updated += 1
    json.dump(seed, open(seed_path, "w", encoding="utf-8"))
    print(f"updated {updated} pages with real titles/metas ({errors} failed - kept slug titles). "
          f"Delete inventory/{case['name']}.json so the next run re-reads them.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("from-seed"); s.add_argument("--seed", required=True); s.add_argument("--post", type=int, required=True)
    s.add_argument("--name", required=True); s.set_defaults(fn=cmd_from_seed)
    s = sub.add_parser("from-url"); s.add_argument("--url", required=True); s.add_argument("--sitemap", required=True)
    s.add_argument("--name", required=True); s.add_argument("--selector"); s.add_argument("--path-prefix")
    s.add_argument("--exclude", help="regex on URL path to leave out of the inventory")
    s.add_argument("--html", help="use this saved HTML file for the post instead of downloading it")
    s.add_argument("--blog-only", action="store_true", help="only URLs under --path-prefix are linkable (old behaviour)")
    s.add_argument("--also-host", action="append", help="another host of the same site, e.g. www.hubspot.com")
    s.set_defaults(fn=cmd_from_url_v2)
    s = sub.add_parser("discover"); s.add_argument("--sitemap", required=True, action="append")
    s.add_argument("--name-prefix", required=True)
    s.add_argument("--path-prefix"); s.add_argument("--exclude"); s.add_argument("--selector")
    s.add_argument("--sample", type=int, default=30); s.add_argument("--pick", type=int, default=2)
    s.add_argument("--min-links", type=int, default=6); s.add_argument("--enrich", action="store_true")
    s.add_argument("--blog-only", action="store_true")
    s.add_argument("--also-host", action="append", help="another host of the same site")
    s.add_argument("--workers", type=int, default=6); s.set_defaults(fn=cmd_discover)
    s = sub.add_parser("discover-all"); s.add_argument("config", nargs="?", default="tests/sites.json")
    s.add_argument("--only", help="comma-separated site names"); s.add_argument("--no-enrich", action="store_true")
    s.add_argument("--sample", type=int, default=30); s.add_argument("--pick", type=int, default=2)
    s.add_argument("--min-links", type=int, default=6); s.add_argument("--workers", type=int, default=6)
    s.set_defaults(fn=cmd_discover_all)
    s = sub.add_parser("add-sitemap", help="widen an existing case's inventory with more sitemaps")
    s.add_argument("case"); s.add_argument("--sitemap", required=True, action="append")
    s.add_argument("--exclude", help="regex on URL path to leave out")
    s.add_argument("--also-host", action="append", help="another host of the same site, e.g. www.hubspot.com")
    s.set_defaults(fn=cmd_add_sitemap)
    s = sub.add_parser("enrich"); s.add_argument("case"); s.add_argument("--workers", type=int, default=6)
    s.add_argument("--delay", type=float, default=0.2); s.add_argument("--limit", type=int, default=0)
    s.set_defaults(fn=cmd_enrich)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
