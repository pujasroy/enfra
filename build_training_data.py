"""
build_training_data.py
=======================
Builds a fine-tuning dataset for the candidate-matching embedding model,
using PUBLIC marketing/SEO blog posts instead of Enfra's private client
data - sidesteps the "I don't have access to client data" problem
entirely, and is a cleaner resume story too.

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
import json
import random
import time
import urllib.robotparser
from typing import List, Dict, Optional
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
# The rest are well-known SEO/marketing blogs known for heavy, deliberate
# internal linking (good signal density) - useful for general
# marketing/SEO vocabulary and writing style, but a secondary source, not
# a substitute for Enfra's own. VERIFY each domain's robots.txt / terms
# before running at any real scale - this list is a starting point, not a
# pre-cleared list.
SEED_DOMAINS = [
    "https://enfra.ai",
    "https://backlinko.com",
    "https://ahrefs.com/blog",
    "https://moz.com/blog",
]

MAX_POSTS_PER_DOMAIN = 15      # keep it small - this is a starter dataset, not a scrape farm
REQUEST_DELAY_SECONDS = 1.5    # be a polite, slow visitor
OUTPUT_FILE = "training_data.jsonl"
USER_AGENT = "EnfraInternalLinkingResearchBot/0.1 (+contact: puja@enfra.ai)"

HEADERS = {"User-Agent": USER_AGENT}


# --- robots.txt compliance ---------------------------------------------------

_robots_cache: Dict[str, urllib.robotparser.RobotFileParser] = {}


def _is_allowed(url: str) -> bool:
    """Checks robots.txt for this domain before fetching. Skips (returns
    False) if disallowed, or if robots.txt can't be read at all (fail safe,
    not fail open)."""
    parsed = urlparse(url)
    root = f"{parsed.scheme}://{parsed.netloc}"

    if root not in _robots_cache:
        rp = urllib.robotparser.RobotFileParser()
        rp.set_url(urljoin(root, "/robots.txt"))
        try:
            rp.read()
        except Exception:
            return False  # can't verify -> don't fetch
        _robots_cache[root] = rp

    return _robots_cache[root].can_fetch(USER_AGENT, url)


# --- Fetching helpers ---------------------------------------------------------

def _get(url: str) -> Optional[str]:
    if not _is_allowed(url):
        print(f"  [skip - robots.txt disallows] {url}")
        return None
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        time.sleep(REQUEST_DELAY_SECONDS)
        return resp.text
    except Exception as e:
        print(f"  [fetch failed] {url}: {e}")
        return None


def _find_post_urls_from_sitemap(domain: str, limit: int) -> List[str]:
    """
    Tries the common sitemap.xml location. Falls back to nothing if not
    found - a more thorough version would also try /sitemap_index.xml
    and follow nested sitemaps, but keeping this simple on purpose.
    """
    sitemap_url = urljoin(domain, "/sitemap.xml")
    xml = _get(sitemap_url)
    if not xml:
        return []

    soup = BeautifulSoup(xml, "xml")
    locs = [loc.get_text().strip() for loc in soup.find_all("loc")]
    return locs[:limit]


def _extract_page_title(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    if soup.title and soup.title.get_text().strip():
        return soup.title.get_text().strip()
    h1 = soup.find("h1")
    return h1.get_text().strip() if h1 else ""


# --- Core harvesting logic -----------------------------------------------------

def harvest_positive_pairs(domain: str) -> List[Dict]:
    """
    For one domain: find posts, parse each with the SAME parser.py used
    in the real pipeline, and turn every existing internal link into a
    (node_text, target_title, label=1) training example.
    """
    print(f"\nHarvesting: {domain}")
    post_urls = _find_post_urls_from_sitemap(domain, MAX_POSTS_PER_DOMAIN)
    if not post_urls:
        print("  No sitemap URLs found, skipping domain.")
        return []

    pairs = []
    title_cache: Dict[str, str] = {}

    for url in post_urls:
        html = _get(url)
        if not html:
            continue

        parsed = parse_post(html)  # <-- reusing your existing parser.py exactly as-is

        for node in parsed.nodes:
            for link in node.existing_links:
                if not link.href or not link.anchor_text.strip():
                    continue

                target_url = urljoin(url, link.href)
                # Only keep INTERNAL links (same domain) - that's the
                # relevant signal for internal-linking training, and
                # avoids fetching arbitrary third-party sites.
                if urlparse(target_url).netloc != urlparse(domain).netloc:
                    continue

                if target_url not in title_cache:
                    target_html = _get(target_url)
                    title_cache[target_url] = _extract_page_title(target_html) if target_html else ""

                target_title = title_cache[target_url]
                if not target_title:
                    continue

                pairs.append({
                    "text": node.text.strip(),
                    "target_title": target_title,
                    "label": 1,
                })

        print(f"  parsed {url} -> {len(parsed.nodes)} nodes")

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
    all_titles = [p["target_title"] for p in positive_pairs]
    negatives = []

    n_negatives = int(len(positive_pairs) * ratio)
    for p in random.sample(positive_pairs, min(n_negatives, len(positive_pairs))):
        wrong_title = random.choice(all_titles)
        if wrong_title == p["target_title"]:
            continue
        negatives.append({
            "text": p["text"],
            "target_title": wrong_title,
            "label": 0,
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