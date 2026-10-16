"""
prepare_zapier_test.py
=========================
Same idea as prepare_real_post_test.py, but for the externally-sourced
Zapier post (https://zapier.com/blog/ai-orchestration/) instead of an
Enfra WordPress post - so this script does NOT touch wp_seed_data.json
or wp_live_state.json, since Zapier isn't WordPress and has nothing to do
with the Enfra candidate pool. It produces its own, separate pair of
files instead.

WHAT COUNTS AS A REAL INTERNAL LINK HERE: every <a> inside the article
whose href starts with "/blog/" is a link to another real Zapier blog
post - that's it, one clean rule, and it happens to correctly separate:
  - KEEP (strip + record as ground truth): all 47 real "/blog/..." links
    - both the ones inline in body paragraphs (e.g. "/blog/ai-agent/")
      and the 7 in the "Related articles" footer section at the bottom
      (e.g. "/blog/aiops/") - both are genuine internal links to other
      Zapier posts, just in different parts of the page.
  - LEAVE ALONE (not stripped, not in ground truth): everything else -
    same-page table-of-contents anchors ("#definition", "#how-it-works",
    ...), the UTM-tagged consultation CTA, "Contact Sales", bare
    "https://zapier.com" / "https://zapier.com/ai" brand+CTA links,
    "https://zapier.com/resources/guides/..." (a guide, not a blog post -
    doesn't belong to the "blog post inventory" candidate pool anyway),
    and the two arxiv.org citations. None of these start with "/blog/",
    so the one rule excludes all of them automatically - verified by hand
    against all 66 links found in the article before writing this.

OUTPUT FILES:
  1. zapier_live_content.json - the article's inner HTML with every
     "/blog/..." <a> tag unwrapped (tag removed, visible text kept) -
     this is the "post with its internal links stripped" you asked for.
     Also includes the plain title and source URL for reference.
  2. zapier_ground_truth_links.json - one entry per stripped link:
     anchor_text (the visible text that was linked), href (the real
     target, e.g. "/blog/ai-agent/"), and resolved_url (the full
     "https://zapier.com/blog/ai-agent/" form) - this is what a
     correct proposal should point back to, once the full Zapier blog
     inventory (title+url per post) is built as the candidate pool.

NOTE ON THE CANDIDATE POOL: this script only produces the STRIPPED POST
and its ground truth - it does NOT build the candidate pool (the full
list of other Zapier blog posts to choose from). That's a separate step
(scraping/compiling Zapier's blog post titles+URLs), still pending.
"""
from __future__ import annotations
import json
from urllib.parse import urljoin

from bs4 import BeautifulSoup

SOURCE_HTML_PATH = "/root/.claude/uploads/efd3674d-5741-5637-9ec0-cec94b96c3b8/88f5dff9-What_is_AI_orchestration____Zapier.html"
SOURCE_URL = "https://zapier.com/blog/ai-orchestration/"
POST_TITLE = "What is AI orchestration?"

LIVE_CONTENT_OUT = "zapier_live_content.json"
GROUND_TRUTH_OUT = "zapier_ground_truth_links.json"


def main():
    with open(SOURCE_HTML_PATH, encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "html.parser")

    article = soup.find("article", class_="css-1fdcukk")
    if article is None:
        raise RuntimeError("Could not find <article class='css-1fdcukk'> - page structure may have changed.")

    all_links = article.find_all("a")
    print(f"Total <a> tags in article: {len(all_links)}")

    ground_truth = []
    stripped_count = 0
    left_alone_count = 0

    for a in all_links:
        href = a.get("href", "")
        if href.startswith("/blog/"):
            anchor_text = a.get_text(strip=True)
            resolved_url = urljoin(SOURCE_URL, href)
            ground_truth.append({
                "anchor_text": anchor_text,
                "href": href,
                "resolved_url": resolved_url,
            })
            a.unwrap()  # removes the <a>, keeps its visible text in place
            stripped_count += 1
        else:
            left_alone_count += 1

    print(f"Stripped (genuine /blog/ internal links): {stripped_count}")
    print(f"Left alone (TOC/CTA/external/brand/guide links): {left_alone_count}")

    # De-dupe ground truth note: the same href can appear more than once
    # (e.g. "/blog/agentic-ai/" appears twice) - both occurrences are kept
    # as separate ground-truth entries since they're two different nodes a
    # real pipeline run would score and propose for independently, exactly
    # like any post can link the same target twice from different spots.
    dupe_hrefs = len(ground_truth) - len({g["href"] for g in ground_truth})
    if dupe_hrefs:
        print(f"Note: {dupe_hrefs} ground-truth entries repeat an href already seen elsewhere in the post (kept as separate entries - see note above).")

    stripped_inner_html = article.decode_contents()

    with open(LIVE_CONTENT_OUT, "w", encoding="utf-8") as f:
        json.dump({
            "title": POST_TITLE,
            "source_url": SOURCE_URL,
            "content_html": stripped_inner_html,
        }, f, indent=2)

    with open(GROUND_TRUTH_OUT, "w", encoding="utf-8") as f:
        json.dump({
            "source_url": SOURCE_URL,
            "title": POST_TITLE,
            "original_links": ground_truth,
        }, f, indent=2)

    print(f"\nWrote {LIVE_CONTENT_OUT} (stripped post content)")
    print(f"Wrote {GROUND_TRUTH_OUT} ({len(ground_truth)} ground-truth links)")


if __name__ == "__main__":
    main()