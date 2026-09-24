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
  - INTERNAL links (pointing at one of our own WordPress posts): checked
    against wp.list_candidate_pages() - if the target post no longer
    exists there, it's dead.
  - EXTERNAL links (pointing off-site): checked with a real HTTP request.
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
from urllib.parse import urlparse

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


def _internal_link_is_alive(href: str, wp: WordPressClient, site_domain: str) -> bool:
    """
    An internal link is alive if its href matches the CURRENT permalink of
    some real, published post. We don't try to parse the post id out of
    the URL (fragile) - instead we just check the href against the live
    set of real permalinks WordPress reports right now.
    """
    live_permalinks = {page["url"] for page in wp.list_candidate_pages()}
    return href in live_permalinks


def _external_link_is_alive(href: str, timeout_seconds: float = 5.0) -> bool:
    """
    Real HTTP check for an off-site link. Requires actual network access -
    will fail/skip gracefully inside a network-restricted sandbox, same
    caveat as the embeddings model download in candidates.py.
    """
    try:
        import requests
        resp = requests.head(href, timeout=timeout_seconds, allow_redirects=True)
        # Some servers don't support HEAD properly - fall back to GET if so.
        if resp.status_code >= 400:
            resp = requests.get(href, timeout=timeout_seconds, allow_redirects=True)
        return resp.status_code < 400
    except Exception:
        # Timeout, DNS failure, connection refused, etc. - treat as dead.
        # Fails SAFE: an unreachable check means we treat the link as
        # broken and let it flow into the same deterministic
        # replace-or-remove decision, rather than silently trusting it.
        return False


def find_broken_links(
    node: LinkableNode,
    wp: WordPressClient,
    site_domain: str,
) -> List[ExistingLink]:
    """
    Returns the subset of this node's existing links that are dead.
    Called once per node, before deciding whether this node needs a
    deterministic fix (see build_fix_for_broken_link below) instead of
    going through the normal candidate-generation + LLM flow.
    """
    broken = []
    for link in node.existing_links:
        if not link.href:
            continue

        internal = _is_internal(link.href, site_domain)

        # Same-domain nav/structural links (homepage, author bio, category
        # archives, feeds) are never candidates for the dead-link check -
        # see _is_trackable_content_link's docstring for why. Skip them
        # entirely, same as if they weren't in existing_links at all.
        if internal and not _is_trackable_content_link(link.href):
            continue

        alive = (
            _internal_link_is_alive(link.href, wp, site_domain)
            if internal
            else _external_link_is_alive(link.href)
        )
        if not alive:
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