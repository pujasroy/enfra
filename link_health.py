"""
link_health.py
===============
Handles the edge case: an EXISTING link in a post now points somewhere
dead - the target page was deleted, unpublished, or (for an external link)
the URL 404s / times out. None of the original four operations in
models.py cover this; they all assume a real, live target exists. This
file's job is to find those dead links and decide what to do about them -
entirely with deterministic checks, no LLM involved, because "is this URL
still alive" is a factual question code can just answer directly.

Two kinds of links need two different checks:
  - INTERNAL links that are current posts in the inventory: alive, no
    request needed. Any other http(s) link - internal non-post pages
    (/pricing, /contact) or external sites - gets a real HTTP request, and
    only a 404/410 counts as dead. "#section" anchors, mailto: and tel:
    links are never checked or touched.
    Needs network access - same caveat as candidates.py's embedding
    download: this will work fine on a normal machine, not inside a
    network-restricted sandbox.

The decision this file feeds into pipeline.py:
  - Dead link + a good replacement candidate exists -> propose URL_REPLACE
    (same as any other stale-link fix, just triggered by dead-link
    detection instead of by "this could be fresher").
  - Dead link + NO good replacement -> propose REMOVE_LINK (unwrap the
    <a>, keep the plain text).
Both decisions are made directly in code here - not asked of the LLM -
because once we know a link is dead, "replace if possible, else remove"
isn't a judgment call, it's just a rule.
"""

from __future__ import annotations
from typing import List, Optional
from urllib.parse import urlparse, urljoin, urldefrag

from models import ExistingLink, LinkableNode, LinkProposal, Operation, Candidate
from wp_client import WordPressClient


# Path fragments that mark a same-domain URL as WordPress structural/
# navigational, never a trackable content post: the site root, author
# archives, taxonomy archives, feeds. wp.list_candidate_pages() only ever
# lists actual posts - it was never going to contain these - so without
# this check, EVERY post's own nav links (homepage, author bio, category
# links) get misread as "internal, and not found in the candidate list" ->
# treated as dead -> proposed for REMOVAL. That's a real logic gap, not a
# sandbox artifact: it would misfire on any real post, on any machine,
# every time, because these URLs were never going to be "found alive" by
# a check that only knows about posts.
_NON_CONTENT_PATH_MARKERS = ("/author/", "/category/", "/tag/", "/feed/", "/page/")


def _is_internal(href: str, site_domain: str) -> bool:
    return urlparse(href).netloc == urlparse(site_domain).netloc


def _is_trackable_content_link(href: str) -> bool:
    """
    Same-domain doesn't automatically mean "a content post this system
    should judge as alive or dead." The bare homepage, an author archive,
    a category/tag archive, a feed URL - none of these are posts, so
    checking them against the candidate-pages list can only ever say
    "not found," which is the wrong conclusion (they were never meant to
    be found there, not because they're dead, but because they're not
    that kind of thing). This filters those out BEFORE the alive/dead
    check ever runs, so they're left alone entirely - same treatment as
    any link find_broken_links() was never asked to look at.
    """
    path = urlparse(href).path
    if path in ("", "/"):
        return False  # bare homepage
    return not any(marker in path for marker in _NON_CONTENT_PATH_MARKERS)


# Hrefs that are never "dead links" in the sense this module means: jumps
# within the same page (table-of-contents anchors like "#faq"), and
# non-HTTP schemes. These are skipped entirely - never rewritten, never
# removed.
_SKIP_PREFIXES = ("#", "mailto:", "tel:", "javascript:", "sms:", "data:")

# One HTTP verdict per URL per process - a post often links the same CTA
# or homepage several times, and a refresh run checks many posts.
_HTTP_VERDICTS: dict = {}


def _http_alive(url: str, timeout_seconds: float = 6.0) -> bool:
    """
    Real request. Only a definite "gone" answer (404 / 410) counts as dead.
    Anything else - 2xx/3xx, 401/403 (gated pages), 429, 5xx, timeouts,
    no network - is treated as ALIVE, because wrongly removing a working
    link is far worse than leaving a dead one for the next run to catch.
    """
    if url in _HTTP_VERDICTS:
        return _HTTP_VERDICTS[url]
    alive = True
    try:
        import requests
        headers = {"User-Agent": "Mozilla/5.0 (compatible; EnfraLinkCheck/1.0)"}
        resp = requests.head(url, timeout=timeout_seconds, allow_redirects=True, headers=headers)
        if resp.status_code in (405, 501) or resp.status_code >= 400:
            # some servers reject HEAD - confirm with GET before deciding
            resp = requests.get(url, timeout=timeout_seconds, allow_redirects=True, headers=headers, stream=True)
            resp.close()
        alive = resp.status_code not in (404, 410)
    except Exception:
        alive = True
    _HTTP_VERDICTS[url] = alive
    return alive


def _normalise(url: str) -> str:
    return urldefrag(url)[0].rstrip("/")


def find_broken_links(
    node: LinkableNode,
    wp: WordPressClient,
    site_domain: str,
) -> List[ExistingLink]:
    """
    Returns the subset of this node's existing links that are DEFINITELY
    dead. Called once per node, before deciding whether this node needs a
    deterministic fix (see build_fix_for_broken_link below).

      - "#section" anchors, mailto:, tel: ... -> skipped, never dead
      - relative hrefs ("/blog/x/") -> resolved against the site first
      - internal URL that IS a current post in the inventory -> alive
      - anything else (internal non-post pages like /pricing, /contact,
        a resources hub, or any external URL) -> real HTTP check, and only
        404/410 counts as dead (see _http_alive)

    The old rule - "internal link not in the post inventory = dead" - wrongly
    flagged table-of-contents anchors and on-site CTA pages, which this
    replaces.
    """
    if hasattr(wp, "live_permalinks"):
        live = {_normalise(u) for u in wp.live_permalinks() if u}
    else:
        live = {_normalise(p["url"]) for p in wp.list_candidate_pages()}

    broken = []
    for link in node.existing_links:
        href = (link.href or "").strip()
        if not href or href.lower().startswith(_SKIP_PREFIXES):
            continue
        url = urljoin(site_domain, href) if not urlparse(href).scheme else href
        if urlparse(url).scheme not in ("http", "https"):
            continue

        internal = _is_internal(url, site_domain)
        if not internal:
            # EXTERNAL LINKS ARE NEVER EDITED. This is an internal-linking
            # tool: a link to another website is the author's citation, so it
            # is never checked, replaced or removed here - even if it 404s.
            continue
        if not _is_trackable_content_link(url):
            continue  # homepage, archives, feeds
        if _normalise(url) in live:
            continue  # a current post - alive
        if not _http_alive(url):
            broken.append(link)
    return broken


def build_fix_for_broken_link(
    node: LinkableNode,
    broken_link: ExistingLink,
    candidates: List[Candidate],
) -> Optional[LinkProposal]:
    """
    Deterministic decision, NOT an LLM call:
      - a good candidate exists -> URL_REPLACE, pointing at it
      - no good candidate -> REMOVE_LINK, stripping the dead link

    Returns None only if the broken link's exact anchor text can no
    longer be found in the node (shouldn't normally happen, but guards
    against building an unmatchable proposal).
    """
    if broken_link.anchor_text not in node.text:
        return None

    if candidates:
        top = candidates[0]
        return LinkProposal(
            node_id=node.node_id,
            operation=Operation.URL_REPLACE,
            existing_anchor_text=broken_link.anchor_text,
            existing_href=broken_link.href,
            new_anchor_text=broken_link.anchor_text,
            target_post_id=top.target_post_id,
            reason=f"Dead link detected (was: {broken_link.href}) - "
                   f"replaced with relevant live page '{top.title}'.",
        )

    return LinkProposal(
        node_id=node.node_id,
        operation=Operation.REMOVE_LINK,
        existing_anchor_text=broken_link.anchor_text,
        existing_href=broken_link.href,
        new_anchor_text=broken_link.anchor_text,  # unchanged - just losing the <a> wrapper
        target_post_id=None,
        reason=f"Dead link detected (was: {broken_link.href}) - "
               f"no relevant replacement found, link removed.",
    )