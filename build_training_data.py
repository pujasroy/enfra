"""
build_training_data.py
=======================
Builds a fine-tuning dataset for the candidate-matching embedding model,
using PUBLIC blog posts instead of Enfra's private client data -
sidesteps the "I don't have access to client data" problem entirely, and
is a cleaner resume story too.

SELECTION CRITERION FOR SEED_DOMAINS, STATED EXPLICITLY (this changed
from an earlier version of this file, which picked only SEO/marketing
blogs): a domain belongs in this list if it does HEAVY, DELIBERATE
INTERNAL LINKING - full stop, regardless of what industry/niche it's in.
A real run proved why the niche itself matters: a model fine-tuned on
three SEO/marketing blogs (Enfra, Backlinko, Moz) generalized noticeably
worse to a completely different niche (Zapier's workflow-automation blog)
than the un-fine-tuned base model did on the same test - not because the
training set was too small or too single-source (it had 3 real domains,
1,116 rows), but because all three sources shared one narrow topic
cluster. Enfra's own clients span many industries, so the fix is
DIVERSITY OF NICHE in the training set, not just more volume from
similar sources. Each new domain added here should be deliberately
UNLIKE the others already in the list - a second SaaS/productivity blog
doesn't help as much as a finance, health, or e-commerce blog would.

THE KEY INSIGHT: a real blog post's EXISTING internal links are free,
pre-labeled training data. If a Backlinko post already links the phrase
"keyword research" to their "Keyword Research Guide" page, that IS a
positive example of "this text and this page title are related" - no
manual labeling needed. This script just harvests that signal at scale.

Pipeline:
  1. For each domain, fetch its sitemap.xml, filter to blog post URLs.
  2. For each post, fetch the HTML and reuse parser.py (the exact same
     code from the main pipeline) to extract LinkableNodes and their
     existing links.
  3. For every existing internal link found, fetch the TARGET page's
     <title> (a second, tiny fetch) so we have (paragraph_text,
     linked_page_title) as a positive pair.
  4. Generate negative pairs by shuffling: pair a paragraph with a
     random OTHER page's title from the same run (almost certainly
     unrelated).
  5. Write everything to training_data.jsonl for finetune_candidates_model.py.

IMPORTANT - before running this against any real site:
  - This script checks robots.txt automatically (see `_is_allowed`) and
    SKIPS any URL that disallows fetching. Don't bypass that check.
  - It fetches at a deliberately slow pace (REQUEST_DELAY_SECONDS) to be
    a polite, low-load visitor, not a crawler hammering the site.
  - This is for extracting STRUCTURAL SIGNAL (which paragraph links to
    which page) to train a similarity model - not for republishing their
    content. Only short paragraph excerpts end up in the training file,
    used for research/internal model training, never displayed publicly.
  - Only point this at a handful of blogs you've sanity-checked allow
    this (most major SEO/marketing blogs' robots.txt permit normal
    fetching - check each one, don't assume).

Run (on your own machine - this needs open internet access, won't work
in a network-restricted sandbox):
    pip3 install requests beautifulsoup4
    python3 build_training_data.py
"""

from __future__ import annotations
import hashlib
import json
import os
import random
import re
import time
import urllib.robotparser
from typing import List, Dict, Optional, Tuple
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

# Reuse the EXACT same parsing logic the real pipeline uses - if it's
# good enough to trust for production posts, it's good enough here.
from parser import parse_post, TEXT_TAGS

# --- Configuration ----------------------------------------------------------

# Enfra's own blog comes FIRST and deliberately - its existing internal
# links are the closest thing to "ground truth for our own content" this
# script can harvest without any manual labeling: real editorial judgment
# about which of ENFRA'S OWN pages a given paragraph should point to,
# which is exactly the judgment the fine-tuned model needs to get good at.
#
# Everything after it is picked for NICHE DIVERSITY, not topic similarity
# to Enfra or to each other - see the module docstring's "SELECTION
# CRITERION" note for why. The three originally here (Backlinko, Moz)
# were both SEO/marketing blogs, which is what caused the real
# generalization gap this list is now being broadened to fix. The
# additions below are STARTING CANDIDATES across different industries,
# each chosen because it's publicly known for heavy internal linking
# (long-form guide content, "related reading" sections, glossary-style
# cross-linking) - NOT pre-cleared. VERIFY each domain's robots.txt and
# terms of use yourself before running this against it at any real scale
# - the existing _is_allowed() robots.txt check in this script is a
# floor, not a substitute for actually reading a site's terms.
SEED_DOMAINS = [
    "https://enfra.ai",
    "https://backlinko.com",
    "https://moz.com/blog",
    # --- candidates below: different niches, not yet verified/run -----
    # SaaS / workflow automation (the exact niche the Zapier test
    # exposed as missing):
    "https://zapier.com/blog",
    # Compliance / security automation (B2B SaaS):
    "https://sprinto.com/blog",
    # Developer tools / API platforms:
    "https://stripe.com/blog",
    # Fintech infra / identity verification (B2B SaaS):
    "https://hyperverge.co/blog",
    # ahrefs.com/blog removed - its sitemap doesn't expose a "blog"-named
    # sub-sitemap, so harvesting it pulled in /academy/ course pages
    # instead of actual blog posts (confirmed in a real run: 2682 of
    # 14524 rows came from /academy/, none from an actual blog post).
]

# Some domains' sitemaps mix real blog articles in with other page types
# (landing pages, the homepage, a bare section index) under the SAME
# sub-sitemap - e.g. enfra.ai's post-sitemap.xml returned the homepage
# and several /use-cases/ pages, not just /blog/<slug> articles. For any
# domain listed here, a resolved URL is kept only if its path starts with
# this prefix (and isn't just the bare index page or a sitemap artifact
# page like "/blog/sitemap.html"). Domains not listed here (backlinko.com,
# moz.com/blog) already resolved to real post URLs without this, so they
# are left unrestricted.
#
# zapier.com/blog added after a real run confirmed its sitemap.xml mixes
# real posts in with listing/index pages (/blog/all-articles/, and the
# bare /blog/ homepage itself) under the exact same leaf sitemap - same
# failure shape as enfra.ai's, just different junk URLs. See also
# _NON_POST_PATH_PATTERNS below, which catches category/tag/author pages
# on ANY domain (not just ones listed here), since those are a near-
# universal blog-sitemap pattern, not specific to one site.
REQUIRED_PATH_PREFIX = {
    "https://enfra.ai": "/blog/",
    "https://zapier.com/blog": "/blog/",
    "https://sprinto.com/blog": "/blog/",
    "https://stripe.com/blog": "/blog/",
    "https://hyperverge.co/blog": "/blog/",
}

# Path SEGMENTS (not prefixes - these can appear anywhere in the path)
# that mean "this is a listing/index/taxonomy page, not an actual
# article" - applied to EVERY domain, regardless of whether it also has
# a REQUIRED_PATH_PREFIX entry, since this pattern (a real post sitting
# right next to its own category/tag/author index in the same sitemap)
# turned up on zapier.com/blog without being specific to that one site.
# Confirmed directly against zapier.com/blog/sitemap.xml's real content:
# "/blog/all-articles/", "/blog/categories/<name>/" entries sit in the
# SAME leaf sitemap as real posts like "/blog/ai-orchestration/".
_NON_POST_PATH_PATTERNS = (
    "/categories/", "/category/", "/tag/", "/tags/",
    "/author/", "/authors/", "/all-articles/",
    # shopify.com/blog's real topic-nav hubs use this segment (e.g.
    # "/blog/topics/marketing", "/blog/topics/dropshipping") - confirmed
    # via a live fetch of shopify.com/blog listing 13 such links.
    "/topics/",
    # "/api/..." under a blog path is a snippet/component endpoint meant
    # for the page's own JS to call, not a human-readable article - e.g.
    # shopify.com/blog/api/guide-cta. Not blog-content at all, on any site.
    "/api/",
)


def _looks_like_non_post_listing(url: str) -> bool:
    path = urlparse(url).path.lower()
    return any(pattern in path for pattern in _NON_POST_PATH_PATTERNS)


# A handful of sites publish bare hub/feed pages directly under the
# blog's own path prefix - NOT under /topics/, /category/, etc, so
# _NON_POST_PATH_PATTERNS above doesn't catch them - that are
# functionally a listing, not an individual post. These can't be caught
# by a generic pattern because a real post can have an equally generic-
# looking single-segment slug, so each entry here is a specific URL
# confirmed by hand (e.g. via a live fetch showing article cards +
# pagination instead of a real article body), keyed by domain. Empty for
# now - shopify.com/blog (whose "/blog/latest", "/blog/markets",
# "/blog/email-marketing" needed this) was dropped from SEED_DOMAINS in
# favor of sprinto.com/blog; re-add an entry here if a future domain
# turns out to have the same kind of bare hub page.
_EXTRA_NON_POST_URLS: Dict[str, set] = {}

# Real-world safety valve, NOT the same thing as MIN_NODE_CHARS_TO_LABEL
# in label_eval_cases.py. parser.py's "leaf <div>" pass (see its own
# module docstring) assumes a <div> with no NESTED BLOCK-LEVEL tag inside
# it is a single paragraph substitute - true for most WordPress themes,
# but some real sites (confirmed on Moz's blog theme) put an entire
# article body PLUS trailing modules (a "Read Next" sidebar, an author
# bio block, a newsletter signup prompt) all as loose text/inline tags
# inside ONE wrapping div, with no nested <p>/<div> to trip that check.
# The result is one "node" whose text is actually several unrelated
# chunks of a page glued together - confirmed on a real run: average
# node length was 7699 chars (max 25341) when this cap was absent, vs.
# a real paragraph running a few hundred chars at most. Any node over
# this cap is almost certainly one of these merged containers, not a
# genuine single paragraph, so it's excluded from training entirely
# rather than teaching the model on garbage multi-topic blobs.
MAX_NODE_CHARS_FOR_TRAINING = 800

# Two more non-paragraph patterns, confirmed on a real run (1399 rows):
# a "Written by: ... Edited By: ..." byline block (96 rows, 6.9%) and a
# short breadcrumb/category-tag list like "SEO Events | Career Growth |
# Moz News" (varies per post for category/author, so - unlike the nav
# menu boilerplate filter below - these don't repeat identically across
# posts and slip past that dedup check).
_MAX_TAG_LIST_SEGMENT_CHARS = 40
_MAX_TAG_LIST_TOTAL_CHARS = 150


def _is_byline(text: str) -> bool:
    return text.strip().lower().startswith("written by")


def _is_tag_list(text: str) -> bool:
    """True for a short breadcrumb/category-tag list - real paragraphs
    end in sentence punctuation (., !, ?); a list of tags doesn't."""
    if len(text) > _MAX_TAG_LIST_TOTAL_CHARS:
        return False
    if text.rstrip().endswith((".", "!", "?")):
        return False
    segments = [s.strip() for s in re.split(r"[\n|]+", text) if s.strip()]
    if len(segments) < 2:
        return False
    return all(len(seg) <= _MAX_TAG_LIST_SEGMENT_CHARS for seg in segments)


MAX_POSTS_PER_DOMAIN = 15      # keep it small - this is a starter dataset, not a scrape farm
# When a domain has a REQUIRED_PATH_PREFIX filter, most sitemap entries
# get discarded, so we need to look at a much bigger raw pool before
# truncating to MAX_POSTS_PER_DOMAIN - otherwise the filter has nothing
# left to keep. Uses this instead of MAX_POSTS_PER_DOMAIN when resolving
# the sitemap for a filtered domain.
SITEMAP_POOL_SIZE_FOR_FILTERED_DOMAIN = 300
REQUEST_DELAY_SECONDS = 1.5    # be a polite, slow visitor
OUTPUT_FILE = "training_data.jsonl"
USER_AGENT = "EnfraInternalLinkingResearchBot/0.1 (+contact: puja@enfra.ai)"

HEADERS = {"User-Agent": USER_AGENT}


# --- robots.txt compliance ---------------------------------------------------

_robots_cache: Dict[str, urllib.robotparser.RobotFileParser] = {}


def _is_allowed(url: str) -> bool:
    """Checks robots.txt for this domain before fetching. Skips (returns
    False) if actually disallowed, or if robots.txt can't be verified at
    all (fail safe, not fail open).

    Fetches robots.txt with `requests` + our real HEADERS, instead of
    letting urllib.robotparser.read() do its own request - read() uses
    Python's default "Python-urllib/x.y" user-agent, which several
    Cloudflare-fronted sites 403 outright. That failure used to be
    swallowed by a bare `except Exception: return False`, which printed
    the exact same "robots.txt disallows" message as a REAL disallow -
    so a blocked robots.txt fetch and an actual Disallow rule were
    indistinguishable. Now the real reason is logged, and a missing
    robots.txt (404) is correctly treated as "everything allowed" (the
    standard convention) rather than fail-closed.
    """
    parsed = urlparse(url)
    root = f"{parsed.scheme}://{parsed.netloc}"

    if root not in _robots_cache:
        robots_url = urljoin(root, "/robots.txt")
        rp = urllib.robotparser.RobotFileParser()
        rp.set_url(robots_url)
        try:
            resp = requests.get(robots_url, headers=HEADERS, timeout=10)
            if resp.status_code == 404:
                rp.parse([])  # no robots.txt -> nothing disallowed
            elif resp.status_code >= 400:
                print(f"  [robots.txt fetch returned {resp.status_code} for {robots_url} - treating as disallowed]")
                rp.disallow_all = True
            else:
                rp.parse(resp.text.splitlines())
        except Exception as e:
            print(f"  [couldn't fetch {robots_url} ({type(e).__name__}: {e}) - treating as disallowed, fail-safe]")
            rp.disallow_all = True
        _robots_cache[root] = rp

    return _robots_cache[root].can_fetch(USER_AGENT, url)


# --- Fetching helpers ---------------------------------------------------------

# On-disk cache so RE-RUNNING this script (e.g. after a code tweak like
# adding a new field to the output, with no need for fresh web content)
# doesn't have to re-fetch and re-sleep through every URL again. Real
# content is fetched - and the polite REQUEST_DELAY_SECONDS sleep paid -
# only the FIRST time a given URL is ever requested; every later run
# reads the saved response straight off disk, instantly, with no network
# call and no sleep at all. Delete the cache folder any time you want a
# genuinely fresh fetch (e.g. to pick up a site's real content changes).
CACHE_DIR = ".fetch_cache"


def _cache_path(url: str) -> str:
    # Hash the URL for the filename - URLs can contain characters that
    # aren't safe/sane as a filename (?, &, very long query strings).
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return os.path.join(CACHE_DIR, digest + ".html")


def _get(url: str) -> Optional[str]:
    cache_path = _cache_path(url)
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return f.read()

    if not _is_allowed(url):
        print(f"  [skip - robots.txt disallows] {url}")
        return None
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        time.sleep(REQUEST_DELAY_SECONDS)
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(resp.text)
        return resp.text
    except Exception as e:
        # Sleep here too, not just on success - confirmed on a real run:
        # Moz started returning 429 (Too Many Requests), and since this
        # branch previously returned immediately with NO delay, every
        # failed request was immediately followed by another request at
        # full speed - the opposite of backing off, and likely why Moz's
        # whole domain went from thousands of rows to zero. A server
        # that's already rate-limiting us needs MORE space, not less.
        print(f"  [fetch failed] {url}: {e}")
        time.sleep(REQUEST_DELAY_SECONDS)
        return None


def _get_xml_locs(xml: str) -> List[Tuple[str, Optional[str]]]:
    """Returns (url, lastmod) pairs from a sitemap XML - lastmod is None
    when that entry doesn't include one. Works for both a sitemap index
    (<sitemap><loc>...) and a leaf sitemap (<url><loc>...) - both use the
    same <loc>/<lastmod> child-tag shape, just under a different wrapper
    tag name. The lastmod is what lets a leaf sitemap's real post URLs
    be sorted newest-first - see _find_post_urls_from_sitemap."""
    soup = BeautifulSoup(xml, "xml")
    pairs = []
    for entry in soup.find_all(["sitemap", "url"]):
        loc = entry.find("loc")
        if not loc or not loc.get_text().strip():
            continue
        lastmod_tag = entry.find("lastmod")
        lastmod = lastmod_tag.get_text().strip() if lastmod_tag else None
        pairs.append((loc.get_text().strip(), lastmod))
    if pairs:
        return pairs
    # Fallback for malformed/unusual sitemaps with bare <loc> tags not
    # wrapped in <sitemap>/<url> - no lastmod available, but still usable.
    return [(loc.get_text().strip(), None) for loc in soup.find_all("loc")]


# Most real-world /sitemap.xml files are a SITEMAP INDEX - a list of
# OTHER sitemaps (post-sitemap.xml, page-sitemap.xml, author-sitemap.xml,
# category-sitemap.xml, ...), not a flat list of post URLs. Treating
# every <loc> entry in that index as if it were already a blog post (the
# previous version of this function) means fetching an XML sitemap file
# and running the HTML post-parser on it - which silently returns 0
# nodes, no error, nothing obviously wrong in the output except every
# domain mysteriously harvesting zero pairs.
#
# Sub-sitemap names that are very likely to contain actual blog posts.
_POST_SITEMAP_HINTS = ("post", "blog", "article")
# Sub-sitemap names that are very unlikely to be blog posts - skipped so
# we don't waste fetches/parses on them even when no "post"-like sitemap
# is found and we fall back to trying everything.
_SKIP_SITEMAP_HINTS = (
    "author", "category", "categorygroup", "tag", "page-sitemap",
    "glossary", "tool-sitemap", "deal-sitemap", "topic-sitemap",
    "product", "misc", "external", "about", "apiproduct",
)


# Extensions that mean "this <loc> entry is an asset, not an article
# page" - confirmed on a real run: backlinko's own sitemap listed image
# URLs (backlinko.com/app/uploads/.../screenshot.png) as ordinary <url>
# entries right alongside real posts. Since MAX_POSTS_PER_DOMAIN caps how
# many URLs we'll even try, every image URL that gets through wastes one
# of those slots on something that will always parse to "0 nodes" -
# which is exactly what happened: 13 of backlinko's 15 slots went to
# images, leaving only 2 real article pages to harvest from.
_NON_HTML_EXTENSIONS = (
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".bmp", ".ico",
    ".pdf", ".doc", ".docx", ".zip", ".mp4", ".mp3", ".css", ".js",
)


def _looks_like_page(url: str) -> bool:
    path = urlparse(url).path.lower()
    if path.endswith(_NON_HTML_EXTENSIONS):
        return False
    if _looks_like_non_post_listing(url):
        return False
    return True


def _find_post_urls_from_sitemap(domain: str, limit: int, _depth: int = 0) -> List[str]:
    """
    Resolves a domain down to actual leaf post URLs, following a sitemap
    index at most 2 levels deep (real sites are rarely nested deeper than
    that) and preferring sub-sitemaps that look post/blog-related.

    At depth 0, tries sitemap.xml at the exact path given (so
    "https://ahrefs.com/blog" tries ".../blog/sitemap.xml" first, since
    some sites publish a per-section sitemap) and falls back to the site
    root's /sitemap.xml if that 404s or isn't found.
    """
    if _depth == 0:
        candidates = []
        domain_slash = domain if domain.endswith("/") else domain + "/"
        candidates.append(urljoin(domain_slash, "sitemap.xml"))
        parsed = urlparse(domain)
        root_sitemap = urljoin(f"{parsed.scheme}://{parsed.netloc}", "/sitemap.xml")
        if root_sitemap not in candidates:
            candidates.append(root_sitemap)

        locs: List[Tuple[str, Optional[str]]] = []
        for sitemap_url in candidates:
            xml = _get(sitemap_url)
            if not xml:
                continue
            locs = _get_xml_locs(xml)
            if locs:
                break
        if not locs:
            return []
    else:
        xml = _get(domain)  # `domain` holds the sub-sitemap URL at depth > 0
        if not xml:
            return []
        locs = _get_xml_locs(xml)
        if not locs:
            return []

    # Leaf sitemap (urlset) - these <loc> entries are real post/page URLs
    # (or, per _NON_HTML_EXTENSIONS above, sometimes assets mixed in).
    if not all(url.endswith(".xml") for url, _ in locs):
        real_pages = [(url, lastmod) for url, lastmod in locs if _looks_like_page(url)]
        # Newest-first, when the sitemap gives us a <lastmod> - so the
        # MAX_POSTS_PER_DOMAIN slots we spend go to current content, not
        # whatever arbitrary order the CMS happened to emit. Entries
        # without a lastmod (empty string) sort last.
        real_pages.sort(key=lambda pair: pair[1] or "", reverse=True)
        return [url for url, _ in real_pages][:limit]

    # Sitemap index - every entry is itself another sitemap. Recurse,
    # preferring post/blog-named sitemaps and skipping ones that are
    # clearly not posts, until we hit `limit` URLs or run out of
    # candidates.
    if _depth >= 2:
        print(f"  [sitemap index nested too deep at {domain} - giving up on this branch]")
        return []

    sitemap_urls = [url for url, _ in locs]
    preferred = [u for u in sitemap_urls if any(h in u.lower() for h in _POST_SITEMAP_HINTS)]
    fallback = [u for u in sitemap_urls if u not in preferred and
                not any(h in u.lower() for h in _SKIP_SITEMAP_HINTS)]
    ordered = preferred + fallback

    post_urls: List[str] = []
    for sub_sitemap in ordered:
        post_urls.extend(_find_post_urls_from_sitemap(sub_sitemap, limit - len(post_urls), _depth=_depth + 1))
        if len(post_urls) >= limit:
            break
    return post_urls[:limit]


def _extract_page_title(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    if soup.title and soup.title.get_text().strip():
        return soup.title.get_text().strip()
    h1 = soup.find("h1")
    return h1.get_text().strip() if h1 else ""


def _url_qualifies(domain: str, url: str) -> bool:
    """True unless this domain has a REQUIRED_PATH_PREFIX and this URL
    fails it - e.g. for enfra.ai, keeps "/blog/some-real-post" but drops
    the bare "/blog/" index and sitemap-artifact pages like
    "/blog/sitemap.html".

    Looks for the required segment ANYWHERE in the path, not just at the
    very start - confirmed necessary for shopify.com/blog, whose real
    posts sit under a locale prefix (e.g. "/in/blog/young-entrepreneurs",
    presumably "/en/blog/...", "/ca/blog/..." etc. per region) rather
    than directly at the site root like enfra.ai's "/blog/some-post"."""
    if url in _EXTRA_NON_POST_URLS.get(domain, ()):
        return False  # known bare hub/feed page for this domain - see _EXTRA_NON_POST_URLS
    prefix = REQUIRED_PATH_PREFIX.get(domain)
    if not prefix:
        return True
    path = urlparse(url).path
    idx = path.find(prefix)
    if idx == -1:
        return False  # required segment doesn't appear anywhere in the path
    after = path[idx + len(prefix):].strip("/")
    if not after:
        return False  # nothing after the section - just the (possibly locale-prefixed) index page
    if "sitemap" in path.lower():
        return False
    return True


# --- Core harvesting logic -----------------------------------------------------

def harvest_positive_pairs(domain: str) -> List[Dict]:
    """
    For one domain: find posts, parse each with the SAME parser.py used
    in the real pipeline, and turn every existing internal link into a
    (node_text, target_title, label=1) training example.
    """
    print(f"\nHarvesting: {domain}")
    sitemap_pool_size = (
        SITEMAP_POOL_SIZE_FOR_FILTERED_DOMAIN if domain in REQUIRED_PATH_PREFIX else MAX_POSTS_PER_DOMAIN
    )
    raw_urls = _find_post_urls_from_sitemap(domain, sitemap_pool_size)
    post_urls = [u for u in raw_urls if _url_qualifies(domain, u)][:MAX_POSTS_PER_DOMAIN]
    if domain in REQUIRED_PATH_PREFIX:
        dropped = len(raw_urls) - len(post_urls)
        print(f"  {len(raw_urls)} sitemap URL(s) found, {dropped} dropped by path filter "
              f"(require path under {REQUIRED_PATH_PREFIX[domain]!r}), {len(post_urls)} kept")
    if not post_urls:
        print("  No sitemap URLs found, skipping domain.")
        return []

    pairs = []
    title_cache: Dict[str, str] = {}
    # Tracks, for every distinct node text seen on this domain, which post
    # URLs it showed up on - see the boilerplate filter below for why.
    node_text_seen_on: Dict[str, set] = {}
    oversized_nodes_skipped = 0
    byline_or_taglist_skipped = 0

    for url in post_urls:
        html = _get(url)
        if not html:
            continue

        parsed = parse_post(html)  # <-- reusing your existing parser.py exactly as-is

        for node in parsed.nodes:
            node_text = node.text.strip()
            node_text_seen_on.setdefault(node_text, set()).add(url)

            # See MAX_NODE_CHARS_FOR_TRAINING's definition - a node this
            # long is almost certainly several unrelated chunks of the
            # page merged together by parser.py's leaf-div heuristic, not
            # a genuine single paragraph. Skip entirely, including all of
            # its links, rather than training on a mislabeled mega-blob.
            if len(node_text) > MAX_NODE_CHARS_FOR_TRAINING:
                oversized_nodes_skipped += 1
                continue

            # See _is_byline/_is_tag_list above - byline blocks and
            # breadcrumb/category lists, same category of problem as the
            # nav boilerplate filter below, just varying enough per-post
            # (different author/category each time) to dodge that check.
            if _is_byline(node_text) or _is_tag_list(node_text):
                byline_or_taglist_skipped += 1
                continue

            for link in node.existing_links:
                if not link.href or not link.anchor_text.strip():
                    continue

                target_url = urljoin(url, link.href)
                # Only keep INTERNAL links (same domain) - that's the
                # relevant signal for internal-linking training, and
                # avoids fetching arbitrary third-party sites.
                if urlparse(target_url).netloc != urlparse(domain).netloc:
                    continue

                # Skip SAME-PAGE anchor jumps (a table-of-contents' own
                # "#some-heading" links, "back to top", etc.) - confirmed
                # on a real run: 29.6% of rows were a ToC linking to
                # fragments of ITS OWN post, not a different page. That's
                # not real internal-linking signal (a paragraph "related
                # to" its own page's title is trivially true and
                # teaches nothing useful) - compare path, ignoring any
                # #fragment, which urlparse already strips off separately.
                if (urlparse(target_url).netloc == urlparse(url).netloc
                        and urlparse(target_url).path.rstrip("/") == urlparse(url).path.rstrip("/")):
                    continue

                if target_url not in title_cache:
                    target_html = _get(target_url)
                    title_cache[target_url] = _extract_page_title(target_html) if target_html else ""

                target_title = title_cache[target_url]
                if not target_title:
                    continue

                pairs.append({
                    "text": node_text,
                    "target_title": target_title,
                    "label": 1,
                    "source_url": url,
                    "target_url": target_url,
                })

        print(f"  parsed {url} -> {len(parsed.nodes)} nodes")

    if oversized_nodes_skipped:
        print(f"  skipped {oversized_nodes_skipped} oversized node(s) (>{MAX_NODE_CHARS_FOR_TRAINING} chars - "
              f"merged containers, not real single paragraphs)")
    if byline_or_taglist_skipped:
        print(f"  skipped {byline_or_taglist_skipped} byline/tag-list node(s) (page chrome, not real paragraphs)")

    # parser.py has no concept of "article body" vs. "shared page
    # template" - it extracts every text node with links, including the
    # header/sidebar/footer nav that most CMSs repeat verbatim on EVERY
    # page. A real article paragraph essentially never appears
    # word-for-word on more than one post; a global nav block does, on
    # nearly all of them. So anything whose exact text showed up on 2+
    # different post URLs this run is treated as boilerplate, not
    # genuine paragraph content, and dropped - this is what was letting
    # things like a Moz nav menu become the majority of the dataset.
    BOILERPLATE_MIN_POSTS = 2
    boilerplate_texts = {text for text, urls in node_text_seen_on.items() if len(urls) >= BOILERPLATE_MIN_POSTS}
    if boilerplate_texts:
        before = len(pairs)
        pairs = [p for p in pairs if p["text"] not in boilerplate_texts]
        print(f"  dropped {before - len(pairs)} pair(s) whose text repeated verbatim across "
              f"{BOILERPLATE_MIN_POSTS}+ posts (nav/footer boilerplate, not real article content)")

    print(f"  {len(pairs)} positive pairs harvested from {domain}")
    return pairs


def generate_negative_pairs(positive_pairs: List[Dict], ratio: float = 1.0) -> List[Dict]:
    """
    For every positive pair, create a negative by pairing that same node
    text with a RANDOM other pair's target_title - almost certainly
    unrelated, which is exactly the contrastive signal
    MultipleNegativesRankingLoss (used in finetune_candidates_model.py)
    is trained on.
    """
    # Keep title and target_url paired up when sampling a "wrong" target,
    # so a negative's target_url still actually points at the page named
    # by its target_title, instead of a title from one page glued to a
    # URL from another.
    all_title_urls = [(p["target_title"], p["target_url"]) for p in positive_pairs]
    negatives = []

    n_negatives = int(len(positive_pairs) * ratio)
    for p in random.sample(positive_pairs, min(n_negatives, len(positive_pairs))):
        wrong_title, wrong_url = random.choice(all_title_urls)
        if wrong_title == p["target_title"]:
            continue
        negatives.append({
            "text": p["text"],
            "target_title": wrong_title,
            "label": 0,
            "source_url": p["source_url"],
            "target_url": wrong_url,
        })

    return negatives


def main():
    all_positive = []
    for domain in SEED_DOMAINS:
        all_positive.extend(harvest_positive_pairs(domain))

    if not all_positive:
        print("\nNo training pairs harvested - check robots.txt / sitemap availability "
              "for the domains in SEED_DOMAINS.")
        return

    all_negative = generate_negative_pairs(all_positive)
    dataset = all_positive + all_negative
    random.shuffle(dataset)

    with open(OUTPUT_FILE, "w") as f:
        for row in dataset:
            f.write(json.dumps(row) + "\n")

    print(f"\nWrote {len(dataset)} training rows "
          f"({len(all_positive)} positive, {len(all_negative)} negative) to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()