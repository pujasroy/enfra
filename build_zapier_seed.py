"""
build_zapier_seed.py
========================
Final assembly step: combines zapier_live_content.json (the stripped
AI-orchestration post, from prepare_zapier_test.py) and
zapier_candidate_pool.json (the 45 other real Zapier posts, from
build_zapier_candidate_pool.py) into ONE file, zapier_seed_data.json,
shaped exactly the way local_wp_server.py expects (same shape as
wp_seed_data.json) - so the REAL pipeline (run_live_demo.py, unmodified)
can run against it, exactly like the Enfra test, just pointed at a
different seed file via the WP_SEED_FILE env var.

Post id 1 is the AI-orchestration post itself (the one with real content
and its links stripped). Post ids 2-46 are the 45 candidate pool posts -
title/url only, content_raw left empty on purpose: page_summarizer.py
returns the WordPress fallback excerpt with ZERO LLM calls whenever
content_html is empty (see its get_or_generate_summary() - "if not
plain_text: return wp_fallback_excerpt"), so this candidate pool costs
nothing to load, same as the thin Enfra stub pages did.
"""
import json

LIVE_CONTENT_PATH = "zapier_live_content.json"
# Full real inventory (4,227 posts, from the real sitemap you provided -
# see build_zapier_full_pool.py) takes priority over the smaller 45-post
# subset (zapier_candidate_pool.json, the posts actually linked FROM the
# article, with real fetched titles) - this merges both, preferring the
# REAL fetched title over the slug-derived one wherever a post appears
# in both (same href), since a verified title is strictly better than a
# guessed one for the same page.
FULL_POOL_PATH = "zapier_full_candidate_pool.json"
SMALL_POOL_PATH = "zapier_candidate_pool.json"  # fallback if the full pool hasn't been built yet
OUT_PATH = "zapier_seed_data.json"

TARGET_POST_ID = 1


def _load_pool():
    import os
    if os.path.exists(FULL_POOL_PATH):
        with open(FULL_POOL_PATH) as f:
            full_pool = json.load(f)
        real_titles_by_href = {}
        if os.path.exists(SMALL_POOL_PATH):
            with open(SMALL_POOL_PATH) as f:
                small_pool = json.load(f)
            real_titles_by_href = {c["href"]: c["title"] for c in small_pool}
        merged = []
        for c in full_pool:
            entry = dict(c)
            if entry["href"] in real_titles_by_href:
                entry["title"] = real_titles_by_href[entry["href"]]
                entry["excerpt"] = real_titles_by_href[entry["href"]]
                entry["title_source"] = "fetched_real"
            merged.append(entry)
        print(f"Using FULL candidate pool: {len(merged)} posts "
              f"({sum(1 for c in merged if c.get('title_source') == 'fetched_real')} with real fetched titles, "
              f"rest slug-derived).")
        return merged
    with open(SMALL_POOL_PATH) as f:
        pool = json.load(f)
    print(f"zapier_full_candidate_pool.json not found - falling back to the smaller "
          f"{len(pool)}-post pool (posts actually linked from the article only).")
    return pool


def main():
    with open(LIVE_CONTENT_PATH) as f:
        live_content = json.load(f)
    pool = _load_pool()

    posts = [
        {
            "id": TARGET_POST_ID,
            "title": live_content["title"],
            "url": live_content["source_url"],
            "status": "publish",
            "content_raw": live_content["content_html"],
            # excerpt left unset on purpose - local_wp_server.py auto-generates
            # one from content_raw (_make_excerpt), same as the Enfra seed.
        }
    ]

    for c in pool:
        posts.append({
            "id": c["post_id"] + 1,  # +1 so candidate ids never collide with TARGET_POST_ID=1
            "title": c["title"],
            "url": c["url"],
            "status": "publish",
            "content_raw": "",       # no scraped body - title+excerpt only, zero LLM cost
            "excerpt": c["excerpt"],
        })

    with open(OUT_PATH, "w") as f:
        json.dump(posts, f, indent=2)

    print(f"Wrote {OUT_PATH}: 1 target post (id={TARGET_POST_ID}) + {len(pool)} candidate posts "
          f"(ids 2-{len(pool) + 1}).")
    if len(pool) >= 60:
        print(f"Pool size {len(pool)} is >= pipeline.py's CANDIDATE_POOL_FILTER_THRESHOLD (60) - "
              f"this run will use candidates.get_candidates() (the real embedding+lexical "
              f"shortlist per node), so your fine-tuned CANDIDATES_EMBEDDING_MODEL will "
              f"actually get exercised here, unlike the 21-page Enfra test.")
    else:
        print(f"NOTE: pool size {len(pool)} is below CANDIDATE_POOL_FILTER_THRESHOLD (60), so "
              f"this run will use get_all_candidates() (no embedding/scoring) instead.")


if __name__ == "__main__":
    main()
