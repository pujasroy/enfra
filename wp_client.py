"""
wp_client.py
============
Thin wrapper around the WordPress REST API.

This is the ONLY file that talks to WordPress. Keeping it isolated means:
  - fetch_post() always gets the raw, unrendered content (content.raw),
    never content.rendered (which WP may have already mangled with theme
    filters / shortcode expansion - you want the source of truth).
  - resolve_permalink() is what turns a target_post_id into a real,
    CURRENT url. This is called by the validator/patcher, never by the LLM -
    see models.py's comment on LinkProposal for why that matters.
  - push_post() is the only function allowed to write back to WordPress,
    and it always snapshots a revision first (point 6 - safety net / rollback).

In production you'd point BASE_URL / AUTH at the real site and use
`requests`. Here it's mocked with an in-memory "fake WordPress" so you can
run the whole pipeline end-to-end without needing real credentials.
"""

from __future__ import annotations
from typing import Dict, List
import copy


class FakeWordPressSite:
    """
    Stand-in for a real WP install so this module is runnable offline.
    Swap this for real `requests.get/post` calls against
    `https://yoursite.com/wp-json/wp/v2/...` with Application Password auth
    when you wire it up for real.
    """

    def __init__(self):
        # post_id -> { "content_raw": str, "revisions": [str, ...] }
        self._posts: Dict[int, Dict] = {}
        # post_id -> permalink, this is our "database of real pages"
        self._permalinks: Dict[int, str] = {}

    def seed_post(self, post_id: int, html: str, permalink: str):
        self._posts[post_id] = {"content_raw": html, "revisions": []}
        self._permalinks[post_id] = permalink

    def get_content(self, post_id: int) -> str:
        return self._posts[post_id]["content_raw"]

    def get_permalink(self, post_id: int) -> str:
        """The one source of truth for URLs. Never guessed, never typed by an LLM."""
        if post_id not in self._permalinks:
            raise KeyError(f"post_id {post_id} does not exist - refusing to link to it")
        return self._permalinks[post_id]

    def post_exists_and_published(self, post_id: int) -> bool:
        return post_id in self._posts

    def snapshot_revision(self, post_id: int):
        """Called immediately before any write - this is your one-click rollback."""
        current = self._posts[post_id]["content_raw"]
        self._posts[post_id]["revisions"].append(current)

    def update_content(self, post_id: int, new_html: str):
        self._posts[post_id]["content_raw"] = new_html

    def list_all_published_posts(self) -> List[Dict]:
        """Used by the candidate generator to know what pages exist to link to."""
        return [
            {"id": pid, "url": self._permalinks[pid]}
            for pid in self._posts
        ]


class WordPressClient:
    """
    Public interface the rest of the pipeline imports. In production, the
    body of each method becomes a `requests` call to the real REST API:

        GET  /wp-json/wp/v2/posts/{id}?context=edit   -> content.raw
        POST /wp-json/wp/v2/posts/{id}                -> update content
        POST /wp-json/wp/v2/posts/{id}/revisions       -> (revisions are
             created automatically by WP on every update; you don't need to
             call this yourself, but you should always update_content()
             through this client so nothing bypasses the snapshot step)
    """

    def __init__(self, site: FakeWordPressSite):
        self.site = site

    def fetch_post_html(self, post_id: int) -> str:
        return self.site.get_content(post_id)

    def resolve_permalink(self, post_id: int) -> str:
        return self.site.get_permalink(post_id)

    def post_is_valid_target(self, post_id: int) -> bool:
        return self.site.post_exists_and_published(post_id)

    def push_post_html(self, post_id: int, new_html: str):
        # Safety net (point 6): always snapshot before writing, so a bad
        # push is a revert, not a manual hunt through WP revision history.
        self.site.snapshot_revision(post_id)
        self.site.update_content(post_id, new_html)

    def list_candidate_pages(self) -> List[Dict]:
        return self.site.list_all_published_posts()
