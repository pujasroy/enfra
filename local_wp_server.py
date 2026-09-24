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

from fastapi import FastAPI, HTTPException, Query
import uvicorn

SEED_PATH = os.path.join(os.path.dirname(__file__), "wp_seed_data.json")
STATE_PATH = os.path.join(os.path.dirname(__file__), "wp_live_state.json")


def _load_state() -> Dict[int, Dict]:
    # Prefer the live state (previous edits) if it exists, otherwise start
    # fresh from the real seed data. This is what makes "reset the demo"
    # as simple as deleting one file.
    path = STATE_PATH if os.path.exists(STATE_PATH) else SEED_PATH
    with open(path) as f:
        posts = json.load(f)
    return {p["id"]: p for p in posts}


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
def list_posts(per_page: int = Query(default=10)):
    return [_post_response(p) for p in list(posts_by_id.values())[:per_page]]


@app.get("/wp-json/wp/v2/posts/{post_id}/revisions")
def get_revisions(post_id: int):
    p = posts_by_id.get(post_id)
    if p is None:
        raise HTTPException(status_code=404, detail=f"post {post_id} not found")
    return [{"content": {"raw": html}} for html in p.get("revisions", [])]


if __name__ == "__main__":
    print(f"Loaded {len(posts_by_id)} posts "
          f"({'from wp_live_state.json (has previous edits)' if os.path.exists(STATE_PATH) else 'from wp_seed_data.json (clean seed)'}).")
    print("Serving at http://127.0.0.1:8000 ...")
    print("(delete wp_live_state.json to reset the demo to a clean slate)")
    uvicorn.run(app, host="127.0.0.1", port=8000)