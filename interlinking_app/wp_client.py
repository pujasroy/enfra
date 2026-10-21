"""
wp_client.py - the only file that talks to WordPress (REST API).
=================================================================

WHERE IT SITS
  pipeline.py, inventory.py, validator.py and link_health.py call it. Tests and the
  web app pass in a fake with the same methods (run_case.CaseWP, webapp's PastedSite).

MAIN METHODS
  fetch_post_html(id)        the raw post source (content.raw), not theme-rendered HTML
  resolve_permalink(id)      the page's real, current URL - the ONLY source of link URLs
  post_is_valid_target(id)   exists and is published
  push_post_html(id, html)   the only write; WordPress keeps a revision for rollback
  list_inventory()           every linkable page, all content types, plus extra sitemaps
                             (sitemap_source.py) for pages that live outside WordPress
  list_candidate_pages()     posts with excerpt + rendered content (site_anchors.py reads
                             existing links from it; link_health.py uses its URLs)
  live_permalinks()          every live URL, for dead-link checks

Auth: pass auth=(user, application_password) for a real site.
"""

from __future__ import annotations
import _paths  # noqa: F401  (finds the shared core/ folder)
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
    REST calls used:
        GET  /wp-json/wp/v2/<type>/{id}?context=edit  -> content.raw
        POST /wp-json/wp/v2/<type>/{id}               -> update content (WordPress keeps a revision)
        GET  /wp-json/wp/v2/<type>?per_page=100&page=N -> the inventory, page by page
    """

    def __init__(self, base_url: str, auth: Optional[tuple] = None, extra_sitemaps: Optional[List[str]] = None):
        """
        base_url: e.g. "https://client-site.com".
        auth: (username, application_password) for WordPress Application Password auth.
        """
        self.base_url = base_url.rstrip("/")
        self.auth = auth
        # which REST route each inventory id came from (posts / pages / a custom
        # type), and the URL of every non-WordPress page from extra_sitemaps
        self._rest_base_of: Dict[int, str] = {}
        self._sitemap_url_of: Dict[int, str] = {}
        self.extra_sitemaps: List[str] = list(extra_sitemaps or [])
        # Cached for the lifetime of this client; push_post_html() clears the post list.
        self._candidate_pages_cache: Optional[List[Dict]] = None
        self._inventory_cache: Optional[List[Dict]] = None

    def _get(self, path: str, **params) -> Dict:
        r = requests.get(f"{self.base_url}{path}", params=params, auth=self.auth, timeout=10)
        r.raise_for_status()
        return r.json()

    def fetch_post_html(self, post_id: int) -> str:
        data = self._get(f"/wp-json/wp/v2/{self._route(post_id)}/{post_id}", context="edit")
        return data["content"]["raw"]

    def _route(self, post_id: int) -> str:
        return self._rest_base_of.get(int(post_id), "posts")

    def resolve_permalink(self, post_id: int) -> str:
        """The one source of truth for URLs. Never guessed, never typed by an LLM."""
        if int(post_id) in self._sitemap_url_of:          # a non-WordPress page from the sitemap
            return self._sitemap_url_of[int(post_id)]
        data = self._get(f"/wp-json/wp/v2/{self._route(post_id)}/{post_id}")
        return data["link"]

    def post_is_valid_target(self, post_id: int) -> bool:
        if int(post_id) in self._sitemap_url_of:
            return True                                   # listed in the site's sitemap; link_health checks it's alive
        try:
            data = self._get(f"/wp-json/wp/v2/{self._route(post_id)}/{post_id}")
        except requests.HTTPError:
            return False
        return data.get("status") == "publish"

    def push_post_html(self, post_id: int, new_html: str):
        # WordPress snapshots a revision before overwriting, so every write can be rolled back.
        r = requests.post(
            f"{self.base_url}/wp-json/wp/v2/{self._route(post_id)}/{post_id}",
            json={"content": new_html},
            auth=self.auth,
            timeout=10,
        )
        r.raise_for_status()
        # This post's content just changed, so the cached post list is stale.
        self._candidate_pages_cache = None

    def list_candidate_pages(self) -> List[Dict]:
        """
        Every post as {id, url, excerpt, content (rendered HTML)}. site_anchors.py reads
        existing links from the content; link_health.py uses the URLs as "known alive".
        Pages through the whole site (WordPress caps per_page at 100) until
        X-WP-TotalPages says stop, with a WP_MAX_CANDIDATE_PAGES safety cap. Cached.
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

    # WordPress's own internal types - never pages a reader would land on
    _NON_CONTENT_TYPES = {"attachment", "nav_menu_item", "wp_block", "wp_template", "wp_template_part",
                          "wp_navigation", "wp_font_family", "wp_font_face", "wp_global_styles",
                          "elementor_library", "oembed_cache", "user_request", "custom_css", "revision"}

    def content_types(self) -> List[Dict]:
        """
        Every public content type on the site: posts, pages, and any custom
        types (use cases, solutions, integrations, docs ...), as
        [{"slug", "rest_base"}]. Falls back to posts only.
        """
        try:
            types = self._get("/wp-json/wp/v2/types")
        except Exception:
            return [{"slug": "post", "rest_base": "posts"}]
        out = []
        for slug, t in (types or {}).items():
            if slug in self._NON_CONTENT_TYPES or not isinstance(t, dict):
                continue
            if t.get("viewable") is False:
                continue
            base = t.get("rest_base") or slug
            out.append({"slug": slug, "rest_base": base})
        out.sort(key=lambda t: t["slug"] != "post")         # posts first
        return out or [{"slug": "post", "rest_base": "posts"}]

    def list_inventory(self) -> List[Dict]:
        """
        Lightweight listing for inventory.py across EVERY public content type
        (posts, pages, custom types): id, link, title, excerpt, modified date,
        and the SEO meta description when an SEO plugin exposes one. Never
        fetches content. Each row is tagged with its type (_wp_type) so
        page_types.py can tell a use-case page from a blog post.

        Pages outside WordPress (site_settings extra_sitemaps, e.g. a marketing
        site on another CMS) are added from their sitemap - title + meta only,
        fetched once per URL.
        """
        if self._inventory_cache is not None:
            return self._inventory_cache
        out: List[Dict] = []
        for t in self.content_types():
            for row in self._list_type(t["rest_base"]):
                row["_wp_type"] = t["slug"]
                self._rest_base_of[int(row["id"])] = t["rest_base"]
                out.append(row)
        if self.extra_sitemaps:
            import sitemap_source
            from urllib.parse import urlparse
            extra = sitemap_source.inventory_rows(self.extra_sitemaps, urlparse(self.base_url).netloc,
                                                  skip_urls=[r.get("link", "") for r in out])
            for row in extra:
                self._sitemap_url_of[int(row["id"])] = row["link"]
            out.extend(extra)
        self._inventory_cache = out
        return out

    def _list_type(self, rest_base: str) -> List[Dict]:
        out: List[Dict] = []
        page = 1
        while True:
            r = requests.get(
                f"{self.base_url}/wp-json/wp/v2/{rest_base}",
                params={"per_page": _CANDIDATE_PAGE_SIZE, "page": page,
                        "_fields": self._INVENTORY_FIELDS},
                auth=self.auth,
                timeout=20,
            )
            if page > 1 and r.status_code == 400:
                break
            if r.status_code in (401, 403, 404) and rest_base != "posts":
                break                                    # a type we can't list - skip it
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
                print(f"  [wp_client] {rest_base}: hit the {_MAX_CANDIDATE_PAGES}-page cap - stopping early.")
                break
        return out

    def live_permalinks(self) -> set:
        """Every published post's current URL - what link_health checks against."""
        return {p.get("link") for p in self.list_inventory()}

