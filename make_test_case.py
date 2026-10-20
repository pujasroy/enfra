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

2. From any live article + its sitemap (needs internet; run on your laptop).
   --sitemap may be a URL or a saved .xml file; --html uses a saved copy of the post:
     python3 make_test_case.py from-url --url https://zapier.com/blog/ai-orchestration/ \\
         --sitemap https://zapier.com/blog/sitemap.xml --name zapier-ai-orchestration
   Give the site's ROOT sitemap (or sitemap index): the inventory is every page
   on the site - blog posts, solution / use-case / integration / product pages,
   docs - typed by page_types.py, with junk (login, legal, archives) left out.
   That's how Enfra's clients' sites look to the engine.
   Options: --selector "article" (CSS selector for the article body),
            --blog-only --path-prefix /blog/ (old behaviour: only these URLs are linkable)

3. The existing Zapier test, as a case:
     python3 make_test_case.py legacy-zapier

4. Find good test posts on a site automatically (samples posts from the
   sitemap, keeps the ones with the most internal links) - or for every site
   in tests/sites.json at once:
     python3 make_test_case.py discover --sitemap https://backlinko.com/post-sitemap.xml --name-prefix backlinko
     python3 make_test_case.py discover-all tests/sites.json

5. Widen an existing case to the whole site (only the new pages are fetched):
     python3 make_test_case.py add-sitemap tests/zapier-ai-orchestration --sitemap https://zapier.com/sitemap.xml

6. Fetch REAL titles + meta descriptions for every page in a case (slug-guessed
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


# Link styling some sites put INSIDE the <a> (Zapier wraps link text in <u>).
# Left behind after unwrapping, it makes plain text still look like a link.
LINK_STYLE_TAGS = ("u",)


def _editorial(a) -> bool:
    """
    Is this <a> an editor's in-text link (vs a CTA button, a heading link or a
    one-line button block)? Only those go in the answer key - the engine never
    links CTAs or headings, so counting them would be an unfair miss. The rest
    stay in the post exactly as they were.
    """
    import types as _t
    from jev_linker import is_linkable
    from jev_linker import CTA_RE
    block = a.find_parent(_BLOCKS)
    text = re.sub(r"\s+", " ", block.get_text(" ", strip=True)) if block else ""
    anchor = a.get_text(" ", strip=True)
    node = _t.SimpleNamespace(tag_name=block.name if block else "p", text=text)
    button_like = len(text.split()) <= 6 and anchor.strip().lower() == text.strip().lower()
    # a button inside a bigger promo box: "Start your free trial →", "Book Demo ->"
    cta_anchor = bool(CTA_RE.search(anchor)) or bool(re.search(r"(→|->|»|›)\s*$", anchor)) or \
        bool(re.search(r"\b(free trial|book (a )?demo|see (\w+ )?pricing|try \w+ free)\b", anchor, re.I))
    return is_linkable(node) and not button_like and not cta_anchor


def strip_internal_links(html: str, base_url: str, linkable: Dict[str, str]) -> Tuple[str, List[Dict]]:
    """Unwrap every <a> pointing at a linkable page; return (stripped html, gold links in order)."""
    soup = BeautifulSoup(html, "html.parser")
    # scripts never belong in a test page; the site's own <style> blocks stay -
    # they draw the post's CTA boxes and callouts (reports render each post in
    # an isolated frame, so that CSS can't leak)
    for t in soup.find_all("script"):
        t.decompose()
    gold = []
    for a in soup.find_all("a", href=True):
        resolved = urljoin(base_url, a["href"].strip())
        target = linkable.get(norm(resolved))
        if target is None or norm(target) == norm(base_url):
            continue
        if not _editorial(a):
            continue                     # a CTA button / heading link: the engine never links there
        block = a.find_parent(_BLOCKS)
        gold.append({"anchor_text": a.get_text(" ", strip=True), "href": a["href"], "resolved_url": target,
                     # the paragraph the link sat in - so scoring knows WHERE it was, not just its words
                     "context": re.sub(r"\s+", " ", block.get_text(" ", strip=True))[:400] if block else ""})
        for inner in a.find_all(LINK_STYLE_TAGS):
            inner.unwrap()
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
    # same reader (and per-run download cache) as the inventory, so each sitemap downloads once
    import sitemap_source
    return [u for u, _ in sitemap_source.sitemap_entries(sitemap, fetcher=_fetch)]


# Parts of an article page that are not the editor's writing: their links are
# site furniture (nav, related-post widgets, share bars), not editorial choices.
_NOISE = re.compile(r"related|share|social|newsletter|subscribe|author|comment|breadcrumb|"
                    r"table-of-contents|\btoc\b|sidebar|promo|signup|sign-up|footer|cookie", re.I)


# where CMSs put the post body: WordPress, Webflow (.w-richtext), Ghost, HubSpot, schema.org
_BODY_CANDIDATES = ("article, main, [itemprop=articleBody], .entry-content, .post-content, .article-content, "
                    ".w-richtext, .rich-text, .blog-content, .post-body, .gh-content, .hs_cos_wrapper_type_rich_text")


def _p_text(t) -> int:
    return sum(len(p.get_text(" ", strip=True)) for p in t.find_all(["p", "li"]))


# Headings that start page furniture, not the editor's writing. Many sites use
# utility CSS (Tailwind: "mx-auto rounded-2xl") so class names say nothing -
# the wording and structure do.
_FURNITURE_HEADING = re.compile(
    r"^\s*(related( articles| posts| reading| content| resources| guides)?|recent( articles| posts)?|"
    r"popular( articles| posts)?|latest( articles| posts)?|more (from|articles|posts|on|like this)\b.*|"
    r"you (may|might) also (like|enjoy)|read next|keep reading|recommended( for you| reading| articles)?|"
    r"categories|tags|topics|on this page|table of contents|contents|in this (article|post|guide)|"
    r"jump to|about the author|about (the )?authors?|share( this( post| article)?)?|"
    r"subscribe\b.*|newsletter|join (our|the) newsletter\b.*|comments?|leave a (reply|comment)|"
    r"discussion|similar (articles|posts))\s*[:.]?\s*$", re.I)
_CTA_TEXT = re.compile(r"\b(sign up|start (your )?free|free trial|get started|book (a )?demo|request a demo|"
                       r"try \w+( \w+)? free|see (\w+ )?pricing|talk to sales|contact sales|create (a )?free account)\b|"
                       r"(→|->|»)\s*$", re.I)


def _strip_furniture(body) -> None:
    """Remove related-post cards, TOCs, author boxes, share/subscribe blocks and CTA boxes."""
    total = len(body.get_text(" ", strip=True)) or 1
    # 1. sections introduced by a furniture heading: the heading + the block it heads
    for h in list(body.find_all(["h2", "h3", "h4", "h5", "h6", "p", "div", "span", "strong"])):
        if getattr(h, "decomposed", False) or h.attrs is None:
            continue
        text = h.get_text(" ", strip=True)
        if not text or len(text) > 60 or not _FURNITURE_HEADING.match(text):
            continue
        if h.name in ("p", "div", "span", "strong"):
            if h.find(["p", "div", "li", "img"]):
                continue                               # a container, not a label
            parent_text = h.parent.get_text(" ", strip=True) if h.parent is not None else text
            if parent_text != text and h.name in ("span", "strong"):
                continue                               # a word inside a sentence, not a standalone label
        box = h
        while box.parent is not None and box.parent is not body:
            up = box.parent
            heads = up.find_all(["h1", "h2"])
            if len(up.get_text(" ", strip=True)) > 0.35 * total or len(heads) > 1:
                break
            box = up
        box.decompose()
    # 2. post cards: a link wrapping a heading is never an editor's in-text link
    for a in list(body.find_all("a")):
        if getattr(a, "decomposed", False) or a.attrs is None:
            continue
        if a.find(["h1", "h2", "h3", "h4", "h5", "h6"]):
            a.decompose()
    # 3. CTA boxes: a short block with a heading and a sign-up / trial / demo button
    for box in list(body.find_all(["div", "section", "aside"])):
        if getattr(box, "decomposed", False) or box.attrs is None:
            continue
        words = len(box.get_text(" ", strip=True).split())
        if words == 0 or words > 80 or not box.find(["h2", "h3", "h4"]):
            continue
        if any(_CTA_TEXT.search(x.get_text(" ", strip=True)) for x in box.find_all(["a", "button"])):
            box.decompose()


def article_body(soup: BeautifulSoup, selector: Optional[str] = None):
    """
    The post body. With no selector: among the usual CMS containers, the most
    SPECIFIC one that still holds most of the article's text - so <main> that
    also wraps related posts and a CTA loses to the rich-text block inside it.
    """
    if selector:
        body = soup.select_one(selector)
    else:
        cands = [t for t in soup.select(_BODY_CANDIDATES) if _p_text(t) > 200]
        if cands:
            top = max(_p_text(t) for t in cands)
            body = min((t for t in cands if _p_text(t) >= 0.8 * top), key=lambda t: len(t.get_text()))
        else:
            body = soup.find("article") or soup.find("main") or soup.body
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
    _strip_furniture(body)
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


def _host(u: str) -> str:
    return re.sub(r"^www\.", "", urlparse(u).netloc.lower())


def site_inventory(sitemaps, post_url: str, path_prefix: Optional[str] = None, exclude: Optional[str] = None,
                   blog_only: bool = False, also_hosts=()) -> List[Tuple[str, str]]:
    """
    [(url, page_type)] - every page on the post's site listed in `sitemaps`,
    typed, junk left out. Pages on other hosts (an app subdomain, an
    externals-sitemap) aren't the site's content and are skipped - unless the
    host is in also_hosts (a site spread over hosts: blog.hubspot.com links
    into www.hubspot.com). Pages in another language version ("/de/",
    "/pt-br/") than the post are skipped too.
    blog_only: the old behaviour - only URLs under path_prefix.
    """
    import page_types
    import sitemap_source
    sms = sitemaps if isinstance(sitemaps, list) else [sitemaps]
    hosts = {_host(post_url)} | {re.sub(r"^www\.", "", h.lower()) for h in also_hosts or ()}
    lang = page_types.locale(post_url)
    out: Dict[str, str] = {}
    seen = set()
    for sm in sms:
        for u, src in sitemap_source.sitemap_entries(sm, fetcher=_fetch):
            path = urlparse(u).path
            if _host(u) not in hosts or page_types.locale(u) != lang:
                continue
            if blog_only and path_prefix and not path.startswith(path_prefix):
                continue
            if exclude and re.search(exclude, path):
                continue
            t = page_types.classify(u, sitemap=src)
            if t != "junk" and norm(u) not in seen:       # "/experts" and "/experts/" are one page
                seen.add(norm(u))
                out.setdefault(u, t)
    return list(out.items())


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
        if p["id"] == 1:
            # the stored post was stripped before LINK_STYLE_TAGS cleanup existed:
            # drop the leftover <u> wrappers now (keep the site's <style> blocks)
            soup = BeautifulSoup(p["content_raw"], "html.parser")
            for t in soup.find_all("script"):
                t.decompose()
            for u in soup.find_all("u"):
                u.unwrap()
            p["content_raw"] = str(soup)
        if p.get("excerpt") == p.get("title"):
            p.pop("excerpt")  # slug-derived placeholder, not a real description
    write_case(a.name, seed, 1, gold, "https://zapier.com",
               {"type": "legacy", "files": ["zapier_seed_data.json", "zapier_ground_truth_links.json"]})


_BLOCKS = ["p", "li", "td", "th", "blockquote", "figcaption", "h1", "h2", "h3", "h4", "h5", "h6", "div", "section"]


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
    s = sub.add_parser("legacy-zapier"); s.add_argument("--name", default="zapier-ai-orchestration")
    s.set_defaults(fn=cmd_legacy_zapier)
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
