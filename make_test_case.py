"""
make_test_case.py - turn ANY post into a test page.

A test case is a folder under tests/ with:
  case.json   which post to refresh, the site URL, where it came from
  seed.json   every page of the site (the test post with its internal links
              STRIPPED, plus all other pages: title, URL, meta description)
  gold.json   the internal links that were stripped - the answer key

Then `python3 run_case.py tests/<name>` refreshes the post and scores the
result against gold.json. No local server needed.

Ways to make one
----------------
1. From a WordPress-style seed file (e.g. Enfra's wp_seed_data.json):
     python3 make_test_case.py from-seed --seed wp_seed_data.json --post 12 --name enfra-12

2. From any live article + its sitemap (needs internet; run on your laptop):
     python3 make_test_case.py from-url --url https://zapier.com/blog/ai-orchestration/ \\
         --sitemap https://zapier.com/blog/sitemap.xml --name zapier-ai-orchestration
   Options: --selector "article" (CSS selector for the article body),
            --path-prefix /blog/ (only these URLs count as linkable pages)

3. The existing Zapier test, as a case:
     python3 make_test_case.py legacy-zapier

4. Find good test posts on a site automatically (samples posts from the
   sitemap, keeps the ones with the most internal links) - or for every site
   in tests/sites.json at once:
     python3 make_test_case.py discover --sitemap https://backlinko.com/post-sitemap.xml --name-prefix backlinko
     python3 make_test_case.py discover-all tests/sites.json

5. Fetch REAL titles + meta descriptions for every page in a case (slug-guessed
   titles otherwise). Slow for big sites - polite, cached, resumable:
     python3 make_test_case.py enrich tests/zapier-ai-orchestration --workers 6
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
from urllib.parse import urljoin, urldefrag, urlparse

from bs4 import BeautifulSoup

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(HERE, "tests")
UA = {"User-Agent": "Mozilla/5.0 (compatible; EnfraTestCaseBuilder/1.0)"}
ACRONYMS = {"ai": "AI", "crm": "CRM", "api": "API", "apis": "APIs", "seo": "SEO", "llm": "LLM", "llms": "LLMs",
            "saas": "SaaS", "ipaas": "iPaaS", "rpa": "RPA", "bpm": "BPM", "mcp": "MCP", "gtm": "GTM", "roi": "ROI",
            "kpi": "KPI", "kpis": "KPIs", "ui": "UI", "ux": "UX", "sql": "SQL", "html": "HTML", "css": "CSS",
            "it": "IT", "hr": "HR", "b2b": "B2B", "b2c": "B2C", "faq": "FAQ", "pdf": "PDF", "aiops": "AIOps",
            "revops": "RevOps", "devops": "DevOps", "chatgpt": "ChatGPT", "openai": "OpenAI", "hubspot": "HubSpot"}


def norm(url: str) -> str:
    return urldefrag(url or "")[0].rstrip("/")


def slug_title(url: str) -> str:
    slug = urlparse(url).path.rstrip("/").rsplit("/", 1)[-1]
    words = [w for w in slug.split("-") if w]
    return " ".join(ACRONYMS.get(w.lower(), w.capitalize() if i == 0 else w.lower()) for i, w in enumerate(words))


def strip_internal_links(html: str, base_url: str, linkable: Dict[str, str]) -> Tuple[str, List[Dict]]:
    """Unwrap every <a> pointing at a linkable page; return (stripped html, gold links in order)."""
    soup = BeautifulSoup(html, "html.parser")
    gold = []
    for a in soup.find_all("a", href=True):
        resolved = urljoin(base_url, a["href"].strip())
        target = linkable.get(norm(resolved))
        if target is None or norm(target) == norm(base_url):
            continue
        gold.append({"anchor_text": a.get_text(" ", strip=True), "href": a["href"], "resolved_url": target})
        a.unwrap()
    return str(soup), gold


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


def _fetch(url: str, timeout=20) -> str:
    import requests
    r = requests.get(url, headers=UA, timeout=timeout)
    r.raise_for_status()
    return r.text


def _sitemap_urls(sitemap: str, depth=0) -> List[str]:
    xml = open(sitemap, encoding="utf-8").read() if os.path.exists(sitemap) else _fetch(sitemap)
    locs = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", xml)
    if "<sitemapindex" in xml and depth < 2:  # index of sitemaps
        out = []
        for loc in locs:
            out += _sitemap_urls(loc, depth + 1)
        return out
    return locs


# Parts of an article page that are not the editor's writing: their links are
# site furniture (nav, related-post widgets, share bars), not editorial choices.
_NOISE = re.compile(r"related|share|social|newsletter|subscribe|author|comment|breadcrumb|"
                    r"table-of-contents|\btoc\b|sidebar|promo|signup|sign-up|footer|cookie", re.I)


def article_body(soup: BeautifulSoup, selector: Optional[str] = None):
    body = soup.select_one(selector) if selector else (soup.find("article") or soup.find("main") or soup.body)
    if body is None:
        return None
    for t in body.find_all(["nav", "aside", "footer", "form", "script", "style", "noscript", "iframe", "button"]):
        t.decompose()
    for t in list(body.find_all(True)):
        if getattr(t, "decomposed", False) or t.attrs is None:
            continue
        attrs = " ".join(t.get("class", []) or []) + " " + (t.get("id") or "")
        if attrs.strip() and _NOISE.search(attrs) and t.name not in ("p", "li", "span", "a", "strong", "em", "body"):
            t.decompose()
    return body


def filter_urls(urls: List[str], path_prefix: Optional[str] = None, exclude: Optional[str] = None) -> List[str]:
    out = []
    for u in urls:
        path = urlparse(u).path
        if path in ("", "/"):
            continue
        if path_prefix and not path.startswith(path_prefix):
            continue
        if exclude and re.search(exclude, path):
            continue
        out.append(u)
    return list(dict.fromkeys(out))


def build_url_case(url: str, html: str, urls: List[str], name: str, selector: Optional[str] = None,
                   source: Optional[Dict] = None) -> Optional[str]:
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
                     "title_source": "slug"})
    site = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
    return write_case(name, seed, 1, gold, site, source or {"type": "url", "url": url})


def _sitemaps(arg) -> List[str]:
    if isinstance(arg, list):
        out = []
        for x in arg:
            out += _sitemap_urls(x)
        return out
    return _sitemap_urls(arg)


def cmd_from_url_v2(a):
    urls = filter_urls(_sitemaps(a.sitemap), a.path_prefix, a.exclude)
    d = build_url_case(a.url, _fetch(a.url), urls, a.name, a.selector,
                       {"type": "url", "url": a.url, "sitemap": a.sitemap})
    if d:
        print(f"  titles are guessed from URL slugs - run `python3 make_test_case.py enrich {d}` for real titles + metas")


def discover(sitemap, name_prefix: str, path_prefix=None, exclude=None, sample=30, pick=2,
             min_links=6, selector=None, enrich=False, workers=6, seed=7) -> List[str]:
    """Sample posts from a sitemap, keep the `pick` with the most internal links as test cases."""
    import random
    urls = filter_urls(_sitemaps(sitemap), path_prefix, exclude)
    if not urls:
        print(f"[{name_prefix}] no URLs after filtering - check path_prefix / exclude")
        return []
    rnd = random.Random(seed)
    sampled = rnd.sample(urls, min(sample, len(urls)))
    linkable = {norm(u): u for u in urls}
    print(f"[{name_prefix}] {len(urls)} linkable pages; checking {len(sampled)} sampled posts for internal links...")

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

    with ThreadPoolExecutor(max_workers=workers) as pool:
        probed = sorted(pool.map(probe, sampled), key=lambda r: -r[2])
    for u, _, n in probed[:min(8, len(probed))]:
        print(f"  {n:>3} internal links  {u}")
    made = []
    for u, html, n in probed:
        if len(made) >= pick or n < min_links:
            break
        slug = re.sub(r"[^a-z0-9]+", "-", urlparse(u).path.lower()).strip("-")[-40:]
        d = build_url_case(u, html, urls, f"{name_prefix}-{slug}", selector,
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
             a.selector, a.enrich, a.workers)


def cmd_discover_all(a):
    sites = json.load(open(a.config, encoding="utf-8"))
    made = []
    for site in sites:
        if a.only and site["name"] not in a.only.split(","):
            continue
        made += discover(site["sitemap"], site["name"], site.get("path_prefix"), site.get("exclude"),
                         site.get("sample", a.sample), site.get("pick", a.pick), site.get("min_links", a.min_links),
                         site.get("selector"), site.get("enrich", False) and not a.no_enrich, a.workers)
    print(f"\n{len(made)} test cases ready:")
    for d in made:
        print(f"  {d}")
    print("run them all:  python3 run_case.py --all tests --label <name>")


def cmd_from_url(a):
    html = _fetch(a.url)
    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one(a.selector) if a.selector else (soup.find("article") or soup.find("main") or soup.body)
    if body is None:
        sys.exit("couldn't find the article body - pass --selector")
    title = (soup.find("h1").get_text(" ", strip=True) if soup.find("h1")
             else (soup.title.get_text(strip=True) if soup.title else a.url))
    urls = [u for u in _sitemap_urls(a.sitemap) if not a.path_prefix or urlparse(u).path.startswith(a.path_prefix)]
    urls = list(dict.fromkeys(urls))
    linkable = {norm(u): u for u in urls}
    stripped, gold = strip_internal_links(body.decode_contents(), a.url, linkable)
    seed = [{"id": 1, "title": title, "url": a.url, "status": "publish", "content_raw": stripped}]
    for i, u in enumerate((u for u in urls if norm(u) != norm(a.url)), start=2):
        seed.append({"id": i, "title": slug_title(u), "url": u, "status": "publish", "content_raw": "",
                     "title_source": "slug"})
    site = f"{urlparse(a.url).scheme}://{urlparse(a.url).netloc}"
    d = write_case(a.name, seed, 1, gold, site, {"type": "url", "url": a.url, "sitemap": a.sitemap})
    print(f"  titles are guessed from URL slugs - run `python3 make_test_case.py enrich {d}` for real titles + metas")


def cmd_legacy_zapier(a):
    seed = json.load(open(os.path.join(HERE, "zapier_seed_data.json"), encoding="utf-8"))
    gold = json.load(open(os.path.join(HERE, "zapier_ground_truth_links.json"), encoding="utf-8"))["original_links"]
    for p in seed:
        p["id"] = int(p["id"])
        if p.get("excerpt") == p.get("title"):
            p.pop("excerpt")  # slug-derived placeholder, not a real description
    write_case(a.name, seed, 1, gold, "https://zapier.com",
               {"type": "legacy", "files": ["zapier_seed_data.json", "zapier_ground_truth_links.json"]})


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
    s.set_defaults(fn=cmd_from_url_v2)
    s = sub.add_parser("discover"); s.add_argument("--sitemap", required=True); s.add_argument("--name-prefix", required=True)
    s.add_argument("--path-prefix"); s.add_argument("--exclude"); s.add_argument("--selector")
    s.add_argument("--sample", type=int, default=30); s.add_argument("--pick", type=int, default=2)
    s.add_argument("--min-links", type=int, default=6); s.add_argument("--enrich", action="store_true")
    s.add_argument("--workers", type=int, default=6); s.set_defaults(fn=cmd_discover)
    s = sub.add_parser("discover-all"); s.add_argument("config", nargs="?", default="tests/sites.json")
    s.add_argument("--only", help="comma-separated site names"); s.add_argument("--no-enrich", action="store_true")
    s.add_argument("--sample", type=int, default=30); s.add_argument("--pick", type=int, default=2)
    s.add_argument("--min-links", type=int, default=6); s.add_argument("--workers", type=int, default=6)
    s.set_defaults(fn=cmd_discover_all)
    s = sub.add_parser("legacy-zapier"); s.add_argument("--name", default="zapier-ai-orchestration")
    s.set_defaults(fn=cmd_legacy_zapier)
    s = sub.add_parser("enrich"); s.add_argument("case"); s.add_argument("--workers", type=int, default=6)
    s.add_argument("--delay", type=float, default=0.2); s.add_argument("--limit", type=int, default=0)
    s.set_defaults(fn=cmd_enrich)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
