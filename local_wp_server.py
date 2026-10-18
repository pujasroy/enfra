"""
local_wp_server.py
===================
A tiny local stand-in for the WordPress REST API - NOT WordPress itself,
but a server that speaks the exact same shape wp_client.py's real
WordPressClient expects, so the rest of the pipeline can't tell the
difference:

  GET  /wp-json/wp/v2/posts/{id}?context=edit  -> raw (unrendered) content
  GET  /wp-json/wp/v2/posts/{id}                -> same shape, rendered view
  POST /wp-json/wp/v2/posts/{id}                -> body {"content": "<html>"},
                                                    updates content and
                                                    snapshots a revision first
  GET  /wp-json/wp/v2/posts?per_page=100        -> list of all posts, used
                                                    by list_candidate_pages()

Seeded from wp_seed_data.json - real Enfra blog posts (post id 1 is the
actual "Best Content Optimization Tools" post, full real content; the rest
are real titles/URLs pulled from https://enfra.ai/blog/, used as the real
candidate pool candidates.py picks from).

Writes go to wp_live_state.json, NOT wp_seed_data.json, so the original
seed is never mutated - delete wp_live_state.json any time to reset the
demo back to a clean slate before a re-run.

Run:
    pip3 install fastapi uvicorn --break-system-packages
    python3 local_wp_server.py

Then point wp_client.WordPressClient at http://127.0.0.1:8000 (this is
exactly what run_live_demo.py does).
"""

from __future__ import annotations
import json
import os
from typing import Dict

import math

from fastapi import FastAPI, HTTPException, Query, Response
from bs4 import BeautifulSoup
import uvicorn

# Overridable via env var so a DIFFERENT seed (e.g. zapier_seed_data.json,
# built by build_zapier_candidate_pool.py + prepare_zapier_test.py for the
# Zapier A/B test) can be served without touching the Enfra seed files at
# all - same idea as GROQ_MODEL/CANDIDATES_EMBEDDING_MODEL being
# overridable elsewhere in this project. Defaults unchanged, so every
# existing `python3 local_wp_server.py` invocation still serves the real
# Enfra seed exactly as before.
SEED_PATH = os.path.join(os.path.dirname(__file__), os.environ.get("WP_SEED_FILE", "wp_seed_data.json"))
STATE_PATH = os.path.join(os.path.dirname(__file__), os.environ.get("WP_STATE_FILE", "wp_live_state.json"))

EXCERPT_LENGTH = 200


def _make_excerpt(content_raw: str, length: int = EXCERPT_LENGTH) -> str:
    """
    Real WordPress auto-generates excerpt.rendered from a post's content
    when no manual excerpt is set - this stand-in does the same thing, so
    wp_client.list_candidate_pages() has something real to strip and pass
    along (see wp_client.py's _plain_excerpt / models.py's Candidate.excerpt).
    Plain-text truncation of the raw HTML content, not the HTML itself.
    """
    text = BeautifulSoup(content_raw, "html.parser").get_text(" ", strip=True)
    if len(text) <= length:
        return text
    return text[:length].rsplit(" ", 1)[0] + "..."


def _load_state() -> Dict[int, Dict]:
    # Prefer the live state (previous edits) if it exists, otherwise start
    # fresh from the real seed data. This is what makes "reset the demo"
    # as simple as deleting one file.
    path = STATE_PATH if os.path.exists(STATE_PATH) else SEED_PATH
    with open(path) as f:
        posts = json.load(f)
    # Some seeds (e.g. zapier_seed_data.json) store ids as strings; the
    # routes look posts up by int, so normalise here.
    return {int(p["id"]): {**p, "id": int(p["id"])} for p in posts}


def _save_state(posts_by_id: Dict[int, Dict]) -> None:
    with open(STATE_PATH, "w") as f:
        json.dump(list(posts_by_id.values()), f, indent=2)


posts_by_id = _load_state()

app = FastAPI(title="Local WP stand-in (not real WordPress)")


def _post_response(p: Dict) -> Dict:
    """
    Shaped like the real WP REST API's post object - just the subset
    wp_client.py's real implementation actually reads:
      - content.raw   -> the unrendered source, what fetch_post_html() wants
      - link          -> the permalink, what resolve_permalink() wants
      - status        -> what post_is_valid_target() checks for "publish"
      - title.rendered -> what a candidate-page title listing wants
    """
    return {
        "id": p["id"],
        "link": p["url"],
        "status": p.get("status", "publish"),
        "title": {"rendered": p["title"]},
        "content": {"raw": p["content_raw"], "rendered": p["content_raw"]},
        "excerpt": {"rendered": p.get("excerpt") or _make_excerpt(p["content_raw"])},
        "modified": p.get("modified", ""),
        # Real WordPress with Yoast exposes the SEO meta description here.
        "yoast_head_json": {"description": p.get("meta_description", "")},
    }


@app.get("/wp-json/wp/v2/posts/{post_id}")
def get_post(post_id: int, context: str = Query(default="view")):
    p = posts_by_id.get(post_id)
    if p is None:
        raise HTTPException(status_code=404, detail=f"post {post_id} not found")
    return _post_response(p)


@app.post("/wp-json/wp/v2/posts/{post_id}")
def update_post(post_id: int, body: Dict):
    p = posts_by_id.get(post_id)
    if p is None:
        raise HTTPException(status_code=404, detail=f"post {post_id} not found")
    if "content" not in body:
        raise HTTPException(status_code=400, detail="body must include 'content'")

    # Snapshot a revision BEFORE overwriting - mirrors real WP's automatic
    # revision behavior, which is what wp_client.py's push_post_html()
    # relies on for the "one-click rollback" safety net (point 6).
    p.setdefault("revisions", []).append(p["content_raw"])
    p["content_raw"] = body["content"]
    _save_state(posts_by_id)
    return _post_response(p)


@app.get("/wp-json/wp/v2/posts")
def list_posts(response: Response, per_page: int = Query(default=10), page: int = Query(default=1),
               _fields: str = Query(default="")):
    """
    Real WordPress paginates (per_page capped at 100 server-side) and
    reports X-WP-TotalPages so a client knows when to stop - see
    wp_client.py's list_candidate_pages() docstring for why that matters
    once a site has more posts than fit in one page. This stand-in now
    mirrors both of those so pagination can actually be exercised against
    it, instead of only against real WordPress.
    """
    per_page = min(per_page, 100)
    all_posts = list(posts_by_id.values())
    total_pages = max(1, math.ceil(len(all_posts) / per_page))
    if page > total_pages:
        # Matches real WordPress's rest_post_invalid_page_number behavior -
        # the client's pagination loop treats this as "no more pages",
        # not an error.
        raise HTTPException(status_code=400, detail="rest_post_invalid_page_number")

    response.headers["X-WP-TotalPages"] = str(total_pages)
    response.headers["X-WP-Total"] = str(len(all_posts))
    start = (page - 1) * per_page
    rows = [_post_response(p) for p in all_posts[start : start + per_page]]
    if _fields:  # real WP supports ?_fields= to trim the payload
        keep = {f.strip() for f in _fields.split(",")}
        rows = [{k: v for k, v in r.items() if k in keep} for r in rows]
    return rows


@app.get("/wp-json/wp/v2/posts/{post_id}/revisions")
def get_revisions(post_id: int):
    p = posts_by_id.get(post_id)
    if p is None:
        raise HTTPException(status_code=404, detail=f"post {post_id} not found")
    return [{"content": {"raw": html}} for html in p.get("revisions", [])]


if __name__ == "__main__":
    print(f"Loaded {len(posts_by_id)} posts "
          f"(from {STATE_PATH if os.path.exists(STATE_PATH) else SEED_PATH} "
          f"{'(has previous edits)' if os.path.exists(STATE_PATH) else '(clean seed)'}).")
    print("Serving at http://127.0.0.1:8000 ...")
    print(f"(delete {os.path.basename(STATE_PATH)} to reset the demo to a clean slate)")
    uvicorn.run(app, host="127.0.0.1", port=8000)