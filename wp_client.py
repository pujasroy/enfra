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
import os
from typing import Dict, List, Optional
import requests
from bs4 import BeautifulSoup

# WP's REST API caps per_page at 100 regardless of what's requested, so a
# site with more than 100 posts needs real pagination, not a bigger
# per_page value. This is a hard safety cap on how many PAGES of results
# we'll walk (not how many posts exist) - just a guard against an
# unexpectedly huge or misbehaving site turning one candidate-pool fetch
# into an unbounded loop of HTTP calls; 200 pages * 100/page = 20,000
# posts, comfortably past any realistic client site.
_CANDIDATE_PAGE_SIZE = 100
_MAX_CANDIDATE_PAGES = int(os.environ.get("WP_MAX_CANDIDATE_PAGES", "200"))


def _plain_excerpt(html_excerpt: str) -> str:
    """
    WordPress's own excerpt.rendered comes back as a small blob of HTML
    (usually one <p>...</p>, sometimes with a trailing "[...]" read-more
    marker) - strip it down to plain text so it can go straight into an
    LLM prompt without also feeding the model stray markup.
    """
    if not html_excerpt:
        return ""
    return BeautifulSoup(html_excerpt, "html.parser").get_text(" ", strip=True)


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
        # Cached for the lifetime of this client instance - see
        # list_candidate_pages()'s docstring for why re-fetching (and
        # repaginating) the whole inventory on every single node, which is
        # what candidates.get_candidates() would otherwise trigger once
        # per node per post, is both wasteful and unnecessary within one
        # run. Invalidated on push_post_html() since that can change the
        # very content this cache holds.
        self._candidate_pages_cache: Optional[List[Dict]] = None
        self._inventory_cache: Optional[List[Dict]] = None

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
        # This post's own content likely just changed, which invalidates
        # anything list_candidate_pages() cached about it (its excerpt,
        # content, and - downstream in candidates.py/page_summarizer.py -
        # its content-hash-keyed summary/embedding cache entries, which
        # will naturally regenerate once the hash no longer matches).
        self._candidate_pages_cache = None

    def list_candidate_pages(self) -> List[Dict]:
        """
        Used by the candidate generator to know what pages exist to link to.
        Includes each page's excerpt (plain text, HTML stripped) alongside
        its id/url - WordPress's core REST API returns excerpt.rendered on
        this same list endpoint by default, no extra request needed - so
        candidates.py can hand the LLM a short summary of what a page
        CURRENTLY says, not just its title. See models.py's Candidate.excerpt
        for why title alone isn't enough to judge continued relevance.

        Also includes each page's rendered content - the same list endpoint
        already returns content.rendered for free, no extra request either -
        so page_summarizer.py can generate a real LLM summary from the
        page's actual current text when it wants something better than
        WordPress's own blunt auto-excerpt. Public, filtered HTML (not
        content.raw, which needs ?context=edit) - fine here since we only
        ever read it to summarize, never to re-publish it.

        PAGINATES across the full inventory rather than relying on a
        single per_page=100 call - WP's REST API hard-caps per_page at
        100, so a site with more than 100 posts used to have its
        candidate pool silently truncated to whichever 100 the API
        returned first, regardless of anything candidates.py's filtering
        did downstream. That's the opposite of "handle sites with too
        many posts" - walks /posts?page=1,2,3,... until WordPress's own
        X-WP-TotalPages response header says there's nothing left (with a
        _MAX_CANDIDATE_PAGES safety cap - see module-level comment - so a
        misbehaving server can't turn this into an unbounded loop).

        Cached for the lifetime of this client (see __init__) - called
        once per NODE by candidates.get_candidates() once that becomes
        the main per-node filter for large sites, and re-paginating the
        entire inventory from scratch on every single node would be
        exactly the kind of cost this whole filtering effort is trying to
        cut.
        """
        if self._candidate_pages_cache is not None:
            return self._candidate_pages_cache

        all_posts: List[Dict] = []
        page = 1
        while True:
            r = requests.get(
                f"{self.base_url}/wp-json/wp/v2/posts",
                params={"per_page": _CANDIDATE_PAGE_SIZE, "page": page},
                auth=self.auth,
                timeout=10,
            )
            if page > 1 and r.status_code == 400:
                # WordPress's own way of saying "there is no page this far
                # past the end" (rest_post_invalid_page_number) - a normal,
                # expected end-of-pagination signal here, not an error.
                break
            r.raise_for_status()
            batch = r.json()
            if not batch:
                break
            all_posts.extend(batch)

            total_pages_header = r.headers.get("X-WP-TotalPages")
            total_pages = int(total_pages_header) if total_pages_header else None
            if total_pages is not None and page >= total_pages:
                break
            if len(batch) < _CANDIDATE_PAGE_SIZE:
                # Short page with no X-WP-TotalPages header to confirm it -
                # treat a partial page as the last one rather than looping
                # again just to confirm it's empty.
                break

            page += 1
            if page > _MAX_CANDIDATE_PAGES:
                print(
                    f"  [wp_client] hit the {_MAX_CANDIDATE_PAGES}-page pagination "
                    f"safety cap ({_MAX_CANDIDATE_PAGES * _CANDIDATE_PAGE_SIZE} posts) "
                    "- stopping early. Raise WP_MAX_CANDIDATE_PAGES if this site "
                    "genuinely has more posts than that."
                )
                break

        self._candidate_pages_cache = [
            {
                "id": p["id"],
                "url": p["link"],
                "excerpt": _plain_excerpt(p.get("excerpt", {}).get("rendered", "")),
                "content": p.get("content", {}).get("rendered", ""),
            }
            for p in all_posts
        ]
        return self._candidate_pages_cache

    # Only the fields the inventory needs - no content, so listing a
    # 4,000-post site moves kilobytes per page of results, not megabytes.
    _INVENTORY_FIELDS = "id,link,title,excerpt,modified,status,yoast_head_json,meta_description"

    def list_inventory(self) -> List[Dict]:
        """
        Lightweight listing for inventory.py: id, link, title, excerpt,
        modified date, and the SEO meta description when an SEO plugin
        exposes one (Yoast's yoast_head_json is on the posts endpoint by
        default). Never fetches post content. Same pagination and safety
        cap as list_candidate_pages().
        """
        if self._inventory_cache is not None:
            return self._inventory_cache
        out: List[Dict] = []
        page = 1
        while True:
            r = requests.get(
                f"{self.base_url}/wp-json/wp/v2/posts",
                params={"per_page": _CANDIDATE_PAGE_SIZE, "page": page,
                        "_fields": self._INVENTORY_FIELDS},
                auth=self.auth,
                timeout=20,
            )
            if page > 1 and r.status_code == 400:
                break
            r.raise_for_status()
            batch = r.json()
            if not batch:
                break
            out.extend(p for p in batch if p.get("status", "publish") == "publish")
            total = r.headers.get("X-WP-TotalPages")
            if (total and page >= int(total)) or len(batch) < _CANDIDATE_PAGE_SIZE:
                break
            page += 1
            if page > _MAX_CANDIDATE_PAGES:
                print(f"  [wp_client] inventory hit the {_MAX_CANDIDATE_PAGES}-page cap - stopping early.")
                break
        self._inventory_cache = out
        return out

    def live_permalinks(self) -> set:
        """Every published post's current URL - what link_health checks against."""
        return {p.get("link") for p in self.list_inventory()}

