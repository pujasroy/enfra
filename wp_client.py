"""
wp_client.py
============
Thin wrapper around the WordPress REST API.

This is the ONLY file that talks to WordPress. Keeping it isolated means:
  - fetch_post_html() always gets the raw, unrendered content (content.raw),
    never content.rendered (which WP may have already mangled with theme
    filters / shortcode expansion - you want the source of truth).
  - resolve_permalink() is what turns a target_post_id into a real,
    CURRENT url. This is called by the validator/patcher, never by the LLM -
    see models.py's comment on LinkProposal for why that matters.
  - push_post_html() is the only function allowed to write back to
    WordPress, and it relies on the server snapshotting a revision first
    (point 6 - safety net / rollback) - see local_wp_server.py's
    update_post(), which does this exactly the way real WP does
    automatically on every content update.

This makes real HTTP calls against a WP-REST-API-shaped server - either a
real WordPress install (point BASE_URL at it, add Application Password
auth to the headers), or local_wp_server.py, the local stand-in used for
the live demo. Both speak the identical REST shape, so this file's code
doesn't change between them - only the base_url does.
"""

from __future__ import annotations
from typing import Dict, List, Optional
import requests


class WordPressClient:
    """
    Public interface the rest of the pipeline imports (parser/candidates/
    pipeline never import `requests` themselves - this is the ONLY file
    that talks over HTTP to WordPress, real or stand-in):

        GET  /wp-json/wp/v2/posts/{id}?context=edit   -> content.raw
        POST /wp-json/wp/v2/posts/{id}                -> update content
             (revisions are snapshotted automatically by the server on
             every update - real WP does this natively; local_wp_server.py
             replicates it - so this client never needs to call a separate
             revisions endpoint itself.)
        GET  /wp-json/wp/v2/posts?per_page=...        -> candidate pages
    """

    def __init__(self, base_url: str, auth: Optional[tuple] = None):
        """
        base_url: e.g. "http://127.0.0.1:8000" for the local demo server,
                  or "https://client-site.com" for a real WP install.
        auth: (username, application_password) tuple for real WordPress's
              Application Password auth - unused against local_wp_server.py,
              which has no auth at all (it's a local, single-purpose demo
              server, never exposed to the network).
        """
        self.base_url = base_url.rstrip("/")
        self.auth = auth

    def _get(self, path: str, **params) -> Dict:
        r = requests.get(f"{self.base_url}{path}", params=params, auth=self.auth, timeout=10)
        r.raise_for_status()
        return r.json()

    def fetch_post_html(self, post_id: int) -> str:
        data = self._get(f"/wp-json/wp/v2/posts/{post_id}", context="edit")
        return data["content"]["raw"]

    def resolve_permalink(self, post_id: int) -> str:
        """The one source of truth for URLs. Never guessed, never typed by an LLM."""
        data = self._get(f"/wp-json/wp/v2/posts/{post_id}")
        return data["link"]

    def post_is_valid_target(self, post_id: int) -> bool:
        try:
            data = self._get(f"/wp-json/wp/v2/posts/{post_id}")
        except requests.HTTPError:
            return False
        return data.get("status") == "publish"

    def push_post_html(self, post_id: int, new_html: str):
        # The server snapshots a revision BEFORE overwriting (point 6 -
        # safety net / rollback) - see local_wp_server.py's update_post().
        r = requests.post(
            f"{self.base_url}/wp-json/wp/v2/posts/{post_id}",
            json={"content": new_html},
            auth=self.auth,
            timeout=10,
        )
        r.raise_for_status()

    def list_candidate_pages(self) -> List[Dict]:
        """Used by the candidate generator to know what pages exist to link to."""
        data = self._get("/wp-json/wp/v2/posts", per_page=100)
        return [{"id": p["id"], "url": p["link"]} for p in data]