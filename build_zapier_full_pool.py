"""
build_zapier_full_pool.py
=============================
Builds the REAL full candidate pool, from the actual Zapier blog sitemap
you provided (zapier_blog_sitemap.xml) - not the 45-post subset
build_zapier_candidate_pool.py made earlier, which only covered the posts
already linked FROM the AI-orchestration article. This is "their
inventory" as actually asked for: every real post in Zapier's blog, used
as the candidate pool - 4,227 posts (the AI-orchestration post itself is
excluded, since a post never gets to link to itself).

WHY NOT REAL FETCHED TITLES FOR ALL 4,227: fetching each post's real
<title> one at a time (the approach used for the earlier 45-post pool)
does not scale to thousands of pages - it would mean thousands of
individual web requests, which is neither fast nor a reasonable thing to
do over a public site. Instead, each post's title is DERIVED from its
URL slug: hyphens -> spaces, each word capitalized, with a short list of
known acronyms (AI, CRM, API, SEO, LLM, SaaS, iPaaS, RPA, BPM, MCP, GTM,
ROI, KPI, UI, UX, SQL, HTML, CSS, IT) kept upper/mixed-case instead of
Title-Cased into nonsense ("Api" -> "API"). This is clearly labeled here
and in the output file as SLUG-DERIVED, not scraped - it's a reasonable
stand-in for ranking purposes (Zapier's own slugs are written to be
descriptive, e.g. "robotic-process-automation" -> "Robotic Process
Automation" is already very close to that post's real title), but it is
not guaranteed to match the page's actual <title> tag exactly, unlike
the 45 titles in zapier_candidate_pool.json (those WERE individually
fetched and verified for real).

If better accuracy is ever needed for a specific subset (e.g. the top-N
candidates an embedding pre-filter actually shortlists for one node),
real titles for just THOSE could still be fetched on demand - this file
does not preclude that, it just doesn't do it for all 4,227 upfront.

SOURCE: zapier_blog_sitemap.xml must be saved in this folder - it's the
file you pulled from https://zapier.com/blog/sitemap.xml (or wherever
your browser found it) and attached.

OUTPUT: zapier_full_candidate_pool.json - same shape as
zapier_candidate_pool.json (post_id/title/url/href/excerpt), just ~94x
bigger and slug-derived instead of fetched.
"""
from __future__ import annotations
import json
import re
import sys

SITEMAP_PATH = "zapier_blog_sitemap.xml"
OUT_PATH = "zapier_full_candidate_pool.json"

# The post this whole test is ABOUT - never a candidate for itself.
EXCLUDE_SLUG = "ai-orchestration"

_ACRONYMS = {
    "ai": "AI", "crm": "CRM", "api": "API", "seo": "SEO", "llm": "LLM",
    "llms": "LLMs", "saas": "SaaS", "ipaas": "iPaaS", "rpa": "RPA",
    "bpm": "BPM", "mcp": "MCP", "gtm": "GTM", "roi": "ROI", "kpi": "KPI",
    "kpis": "KPIs", "ui": "UI", "ux": "UX", "sql": "SQL", "html": "HTML",
    "css": "CSS", "it": "IT", "vs": "vs.", "faq": "FAQ", "b2b": "B2B",
    "b2c": "B2C", "cms": "CMS", "erp": "ERP", "sdr": "SDR", "crms": "CRMs",
}


def _title_from_slug(slug: str) -> str:
    words = slug.split("-")
    out = []
    for i, w in enumerate(words):
        lw = w.lower()
        if lw in _ACRONYMS:
            out.append(_ACRONYMS[lw])
        elif lw.isdigit():
            out.append(w)
        else:
            out.append(lw.capitalize())
    return " ".join(out)


def main():
    try:
        with open(SITEMAP_PATH, encoding="utf-8") as f:
            content = f.read()
    except FileNotFoundError:
        print(f"Could not find {SITEMAP_PATH} - save the sitemap XML/text you pulled "
              f"from zapier.com into this folder under that exact name and re-run.")
        sys.exit(1)

    locs = re.findall(r"<loc>(.*?)</loc>", content)
    post_urls = [
        l for l in locs
        if re.match(r"https://zapier\.com/blog/[^/]+/?$", l)
        and not re.search(r"/(categories|all-articles|authors?|tags?)/?$", l)
    ]

    pool = []
    post_id = 1
    skipped_target = 0
    seen_slugs = set()
    for url in post_urls:
        slug = url.rstrip("/").rsplit("/", 1)[-1]
        if slug == EXCLUDE_SLUG:
            skipped_target += 1
            continue
        if slug in seen_slugs:
            continue  # defensive - sitemap shouldn't have dupes, but don't trust blindly
        seen_slugs.add(slug)
        title = _title_from_slug(slug)
        pool.append({
            "post_id": post_id,
            "title": title,
            "url": url,
            "href": f"/blog/{slug}/",
            "excerpt": title,
            "title_source": "slug_derived",
        })
        post_id += 1

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(pool, f, indent=2)

    print(f"Parsed {len(locs)} total sitemap <loc> entries.")
    print(f"Found {len(post_urls)} real blog post URLs.")
    print(f"Excluded {skipped_target} (the target post itself, '{EXCLUDE_SLUG}').")
    print(f"Wrote {OUT_PATH}: {len(pool)} candidate posts (slug-derived titles).")


if __name__ == "__main__":
    main()
