"""
patcher.py - step 7: apply validated edits to the HTML tree, touching nothing else.
====================================================================================

WHERE IT SITS
  pipeline.py calls apply_all(parsed, accepted) after validator.py. Only
  ValidatedEdit objects come in; the tree is the one parser.py built.

HOW IT WORKS
  Each edit names a node id, so the patcher goes straight to that tag and changes
  only it: wraps a phrase in <a>, changes an href, moves a link onto other words,
  or unwraps a dead link. A phrase may cross inline tags ("Our <strong>SEO</strong>
  tools") and keeps its formatting. Every other tag is left alone, so images,
  embeds and other paragraphs come out byte-identical.

MAIN NAMES
  apply_all(parsed, edits) -> new HTML string
  apply_edit(parsed, edit)                      one edit
  phrase_is_patchable / relocate_is_patchable   "could this be applied?" - used by validator.py
"""

from __future__ import annotations
import _paths  # noqa: F401  (finds the shared core/ folder)
from typing import List
from bs4 import BeautifulSoup, NavigableString

from models import ValidatedEdit, Operation
from parser import ParsedPost


# Shared helper - used by URL_REPLACE, STRING_REPLACE, URL_STRING_REPLACE,
# GENERATED_REPLACE and REMOVE_LINK to re-find the exact <a> a proposal
# was made against, before touching it.
def _unwrap_link(a) -> None:
    """
    Remove an <a> but keep its text. Some themes/page builders put link
    styling INSIDE the anchor (e.g. Zapier wraps link text in <u>); left
    behind, that markup keeps underlining text that is no longer a link.
    """
    for inner in a.find_all("u"):
        inner.unwrap()
    a.unwrap()


def _find_anchor_tag(tag, anchor_text: str, href: str):
    """Locate the exact <a> inside `tag` that matches text+href."""
    for a in tag.find_all("a"):
        if a.get_text() == anchor_text and a.get("href", "") == href:
            return a
    return None


# Logic for INJECTION / GENERATED_INJECTION (boundary-crossing fallback) -
# only reached when the phrase spans an inline tag like <strong>/<em> and
# can't be found inside one single text fragment.
def _wrap_phrase_across_boundaries(tag, phrase: str, href: str, anchor_text: str) -> bool:
    """
    Fallback used by _wrap_first_occurrence_in_link when `phrase` isn't
    sitting inside a single text fragment - i.e. it's split across an
    inline tag boundary, like "SEO tools" in
    `Our <strong>SEO</strong> tools guide...`.

    Works at the level of tag's DIRECT children (top-level text nodes and
    inline tags) - exactly the shape a real paragraph has. Each direct
    child's span in the flattened text is computed with the same
    get_text() flattening parser.py uses to build node.text, so this
    lines up with what the LLM saw and what validator.py already
    approved.

    Any child FULLY inside the match range moves into the new <a> as one
    whole unit - so a <strong>SEO</strong> that's entirely consumed
    keeps its bold formatting once relocated inside the link, no matter
    how deeply nested its own insides are. Only the two EDGE children
    (first/last, if only partially overlapped) ever get split, and only
    if they're bare text - if the match's boundary instead falls partway
    through a *tag* child (e.g. matching "SEO t" inside
    <strong>SEO</strong>), there's no safe way to split part of a tag's
    content without either mangling its formatting or guessing what the
    reader wants, so that one case is rejected (returns False, no
    mutation) rather than risking broken or misleading HTML. Overlapping
    an existing <a> (or a tag that contains one) is rejected the same
    way, to avoid nesting links.

    Returns True and mutates `tag` in place on success.
    """
    children = list(tag.contents)
    if not children:
        return False

    offsets = []
    pos = 0
    flat_parts = []
    for child in children:
        text = child if isinstance(child, NavigableString) else child.get_text()
        offsets.append((pos, pos + len(text)))
        flat_parts.append(text)
        pos += len(text)
    flat_text = "".join(flat_parts)

    idx = flat_text.find(phrase)
    if idx == -1:
        return False
    match_start, match_end = idx, idx + len(phrase)

    overlap_indices = [i for i, (s, e) in enumerate(offsets) if e > match_start and s < match_end]
    if not overlap_indices:
        return False
    first_i, last_i = overlap_indices[0], overlap_indices[-1]

    # Never wrap an existing link (or something containing one) inside
    # another link - checked up front, across ALL overlapping children,
    # whether they'd end up fully or partially consumed.
    for i in overlap_indices:
        child = children[i]
        if not isinstance(child, NavigableString) and (child.name == "a" or child.find("a") is not None):
            return False

    before_text = ""
    after_text = ""
    pieces = []
    for i in overlap_indices:
        child = children[i]
        span_s, span_e = offsets[i]
        fully_contained = span_s >= match_start and span_e <= match_end
        if fully_contained:
            pieces.append(child)
            continue

        # Partial overlap only ever happens at the two edges, and is
        # only handled here for bare text - see docstring.
        if not isinstance(child, NavigableString):
            return False

        text = str(child)
        local_start = max(0, match_start - span_s)
        local_end = min(span_e - span_s, match_end - span_s)
        if i == first_i:
            before_text = text[:local_start]
        if i == last_i:
            after_text = text[local_end:]
        matched_slice = text[local_start:local_end]
        if matched_slice:
            pieces.append(matched_slice)

    root = tag
    while getattr(root, "parent", None) is not None:
        root = root.parent
    a_tag = root.new_tag("a", href=href)

    if anchor_text == phrase:
        # Preserve formatting: move the real pieces (tags and text) into
        # the new <a> exactly as they were, just relocated.
        for piece in pieces:
            if isinstance(piece, str):
                if piece:
                    a_tag.append(piece)
            else:
                piece.extract()
                a_tag.append(piece)
    else:
        # Generated anchor text (GENERATED_INJECTION): the displayed text
        # is new wording, not the old phrase, so preserving the old
        # formatting/substructure doesn't mean anything - just show the
        # generated text and drop whatever formatting the old phrase had.
        for piece in pieces:
            if not isinstance(piece, str):
                piece.extract()
        a_tag.string = anchor_text

    anchor_sibling = children[first_i - 1] if first_i > 0 else None

    # Remove whatever's left of the overlapping children from the tree.
    # Fully-contained tag pieces were already .extract()-ed above when
    # moved into a_tag; the two edge text nodes (if any) still need
    # removing here since only their matched slice was captured above.
    for i in overlap_indices:
        child = children[i]
        if isinstance(child, NavigableString) and child.parent is not None:
            child.extract()

    new_nodes = [n for n in (before_text, a_tag, after_text) if n != ""]

    if anchor_sibling is not None:
        anchor_sibling.insert_after(*new_nodes)
    else:
        for offset_i, node in enumerate(new_nodes):
            tag.insert(offset_i, node)

    return True


# Logic for INJECTION and GENERATED_INJECTION - both route through here.
# For plain INJECTION, `phrase` and `anchor_text` are the same value
# (find real text, wrap it, display it as-is). For GENERATED_INJECTION,
# `phrase` is the real grounded text to find/remove and `anchor_text` is
# the LLM-generated wording to show in its place - see apply_edit()'s
# GENERATED_INJECTION branch below for why those two can differ.
def _wrap_first_occurrence_in_link(tag, phrase: str, href: str, anchor_text: str):
    """
    INJECTION case: find the exact text `phrase` inside `tag` and wrap
    just that span in a new <a>. Everything else in the tag - other
    text, existing child tags - is left untouched.

    Tries the fast path first: `phrase` sitting whole inside a single
    text fragment (the common case). If that fails - because `phrase`
    is actually split across an inline tag boundary, like "SEO tools" in
    `Our <strong>SEO</strong> tools guide...` - falls back to
    _wrap_phrase_across_boundaries, which can move a fully-consumed
    inline tag into the new link as one unit and only splits plain text
    at the two edges. See that function's docstring for the one case it
    still can't handle (a boundary landing partway through a tag's own
    text).
    """
    for text_node in list(tag.find_all(string=True, recursive=True)):
        if phrase not in text_node:
            continue
        # Skip text that's already inside a link (avoid nested anchors).
        if text_node.find_parent("a") is not None:
            continue

        before, _, after = text_node.partition(phrase)

        root = tag
        while getattr(root, "parent", None) is not None:
            root = root.parent
        a_tag = root.new_tag("a", href=href)
        a_tag.string = anchor_text

        text_node.replace_with(before, a_tag, after)
        return True

    return _wrap_phrase_across_boundaries(tag, phrase, href, anchor_text)


# Validation-time check for INJECTION / GENERATED_INJECTION (called from
# validator.py, before a proposal is ever accepted) - not an operation's
# own patch logic, but the read-only "could this actually be patched?"
# guard that keeps validator.py's approvals in sync with what
# _wrap_first_occurrence_in_link can really do.
def phrase_is_patchable(tag, phrase: str) -> bool:
    """
    Read-only check: True if `phrase` can actually be located and
    wrapped by _wrap_first_occurrence_in_link - INCLUDING the
    boundary-crossing case that function now handles (e.g. "SEO tools"
    split across `Our <strong>SEO</strong> tools guide...`).

    Implemented as a dry run of the REAL wrap logic against a disposable
    scratch copy (round-tripped through HTML, so the live tag is never
    touched), rather than a separately-maintained simpler predicate -
    so this check can never drift out of sync with what the patcher can
    actually do. See _wrap_first_occurrence_in_link and
    _wrap_phrase_across_boundaries's docstrings for exactly what
    "patchable" covers and the one remaining limitation (a match
    boundary falling partway through a nested tag's own text, e.g.
    matching "SEO t" inside <strong>SEO</strong> - still rejected, since
    there's no safe way to split part of a tag's formatting).
    """
    scratch = BeautifulSoup(str(tag), "html.parser").find(True)
    if scratch is None:
        return False
    return _wrap_first_occurrence_in_link(scratch, phrase, "http://dry-run.invalid/", phrase)


# Validation-time check for STRING_REPLACE / URL_STRING_REPLACE (called
# from validator.py) - the relocate-path equivalent of phrase_is_patchable
# above.
def relocate_is_patchable(tag, old_anchor_text: str, old_href: str, new_anchor_text: str) -> bool:
    """
    The equivalent patchability check for STRING_REPLACE/URL_STRING_REPLACE
    (routed through _relocate_anchor, not _wrap_first_occurrence_in_link
    directly). _relocate_anchor unwraps the OLD anchor and merges its text
    into adjacent siblings (via .smooth()) BEFORE searching for
    new_anchor_text - so what's findable afterward can differ from what's
    findable right now, in the tag's current, unmodified state. This
    simulates exactly that sequence on a disposable scratch copy (built by
    round-tripping through HTML, so the real, live tag is never touched)
    and then runs the same phrase_is_patchable check on the result.
    """
    scratch = BeautifulSoup(str(tag), "html.parser").find(True)
    a = _find_anchor_tag(scratch, old_anchor_text, old_href)
    if a is None:
        return False
    _unwrap_link(a)
    scratch.smooth()
    return phrase_is_patchable(scratch, new_anchor_text)


# Logic for STRING_REPLACE and URL_STRING_REPLACE - both route through
# here. For STRING_REPLACE the caller passes the SAME value for old_href
# and new_href (only the anchor text moves); for URL_STRING_REPLACE the
# caller passes a genuinely different new_href (both the text and the
# link move) - see apply_edit()'s two branches below.
def _relocate_anchor(tag, old_anchor_text: str, old_href: str, new_anchor_text: str, new_href: str) -> bool:
    """
    Used by STRING_REPLACE and URL_STRING_REPLACE.

    THE BUG THIS REPLACES: the original implementation just retexted the
    EXISTING <a> in place (a.string = new_anchor_text), leaving the <a>
    at its old DOM position. validator.py's check on new_anchor_text only
    proves that phrase exists SOMEWHERE in the node's text - not that
    it's unique, and not that it has anything to do with where the old
    anchor sits. So if new_anchor_text also occurs elsewhere in the
    node's plain text (a real, ordinary case - words repeat), the reader
    ends up seeing that phrase TWICE: once as the relocated-in-meaning
    but not relocated-in-DOM link, and once still sitting there as
    ordinary unlinked text at its original spot.

    THE FIX: actually move the link. Unwrap the old <a> back into plain
    text at its original position, then wrap the new anchor text's ACTUAL
    occurrence using the same helper INJECTION already uses. This
    guarantees exactly one live link afterward and no leftover duplicate,
    whether new_anchor_text happens to land back on the same words, a
    completely different spot in the node, or is identical text moved
    onto itself (a true no-op, which is fine - unwrap then immediately
    rewrap the same spot is indistinguishable from doing nothing).
    """
    a = _find_anchor_tag(tag, old_anchor_text, old_href)
    if a is None:
        return False

    _unwrap_link(a)
    # unwrap() can leave the old anchor's text sitting right next to
    # sibling NavigableStrings without merging into one - which would
    # break _wrap_first_occurrence_in_link's per-text-node phrase search
    # if new_anchor_text happens to span exactly where that old <a>
    # boundary used to be. smooth() merges adjacent text nodes back into
    # single strings, undoing that fragmentation before we search.
    tag.smooth()

    return _wrap_first_occurrence_in_link(tag, new_anchor_text, new_href, new_anchor_text)


def apply_edit(parsed: ParsedPost, edit: ValidatedEdit):
    """Apply exactly one ValidatedEdit to the live tree."""
    tag = parsed.tag_for(edit.node_id)

    if edit.operation == Operation.URL_REPLACE:
        # Logic for URL_REPLACE: same anchor text, new destination - find
        # the existing <a> and swap only its href.
        a = _find_anchor_tag(tag, edit.match_anchor_text, edit.match_href)
        if a is None:
            raise RuntimeError(
                f"URL_REPLACE: could not re-locate anchor "
                f"'{edit.match_anchor_text}' -> '{edit.match_href}' in node {edit.node_id}"
            )
        a["href"] = edit.new_href   # only the href changes; anchor text untouched

    elif edit.operation == Operation.STRING_REPLACE:
        # Logic for STRING_REPLACE: same link destination, new anchor
        # text - unwrap the old <a> and rewrap the real new-text
        # occurrence via _relocate_anchor.
        # href is unchanged for this op, so old_href == new_href here -
        # see _relocate_anchor's docstring for why this actually MOVES
        # the link (unwrap + rewrap) instead of just retexting the
        # existing <a> in place.
        ok = _relocate_anchor(
            tag, edit.match_anchor_text, edit.match_href, edit.new_anchor_text, edit.match_href
        )
        if not ok:
            raise RuntimeError(
                f"STRING_REPLACE: could not re-locate anchor "
                f"'{edit.match_anchor_text}' -> '{edit.match_href}' in node {edit.node_id}"
            )

    elif edit.operation == Operation.URL_STRING_REPLACE:
        # Logic for URL_STRING_REPLACE: both the anchor text AND the
        # destination change - same _relocate_anchor mechanism as
        # STRING_REPLACE, but with a genuinely different new_href.
        ok = _relocate_anchor(
            tag, edit.match_anchor_text, edit.match_href, edit.new_anchor_text, edit.new_href
        )
        if not ok:
            raise RuntimeError(
                f"URL_STRING_REPLACE: could not re-locate anchor "
                f"'{edit.match_anchor_text}' -> '{edit.match_href}' in node {edit.node_id}"
            )

    elif edit.operation == Operation.INJECTION:
        # Logic for INJECTION: no prior link at all - find the real
        # plain-text phrase and wrap a brand-new <a> around it.
        ok = _wrap_first_occurrence_in_link(
            tag, edit.new_anchor_text, edit.new_href, edit.new_anchor_text
        )
        if not ok:
            raise RuntimeError(
                f"INJECTION: could not find text '{edit.new_anchor_text}' "
                f"to wrap in node {edit.node_id}"
            )

    elif edit.operation == Operation.GENERATED_REPLACE:
        # Logic for GENERATED_REPLACE: LLM-authored anchor text, same
        # link position - retext the existing <a> in place (not
        # relocated, since generated text isn't verbatim in the node).
        # NOT routed through _relocate_anchor, on purpose - and this is now
        # the one real mechanical difference from URL_STRING_REPLACE.
        # _relocate_anchor works by finding the new anchor text's ACTUAL
        # occurrence in the node and wrapping it there - but generated_text
        # is LLM-authored, not verbatim (see validator.py's
        # _OPS_WITH_GENERATED_TEXT branch), so it typically doesn't exist
        # anywhere in node.text to go find. There's nothing to relocate
        # onto - so the correct move here really is "retext this exact
        # <a> in place", which is also why this op can't have
        # STRING_REPLACE's duplicate-phrase bug: a freshly-generated
        # phrase isn't already sitting elsewhere in the node's plain text
        # by construction (barring pure coincidence).
        a = _find_anchor_tag(tag, edit.match_anchor_text, edit.match_href)
        if a is None:
            raise RuntimeError(
                f"GENERATED_REPLACE: could not re-locate anchor "
                f"'{edit.match_anchor_text}' -> '{edit.match_href}' in node {edit.node_id}"
            )
        a["href"] = edit.new_href
        a.string = edit.new_anchor_text

    elif edit.operation == Operation.GENERATED_INJECTION:
        # Logic for GENERATED_INJECTION: no prior link, LLM-authored
        # display text - find the REAL grounded phrase and wrap it, but
        # show the generated wording instead of the phrase itself.
        # Unlike plain INJECTION, the phrase we search for/remove
        # (edit.match_anchor_text - a REAL, grounded, existing plain-text
        # phrase, proven by validator.py's _check_plain_text_is_real_substring)
        # is NOT the same as what ends up displayed (edit.new_anchor_text -
        # the generated anchor). _wrap_first_occurrence_in_link already
        # supports this: `phrase` (what to find and remove) and
        # `anchor_text` (what to display inside the new <a>) were always
        # separate parameters - plain INJECTION just happens to pass the
        # same value for both, since there's nothing to swap there.
        ok = _wrap_first_occurrence_in_link(
            tag, edit.match_anchor_text, edit.new_href, edit.new_anchor_text
        )
        if not ok:
            raise RuntimeError(
                f"GENERATED_INJECTION: could not find real phrase "
                f"'{edit.match_anchor_text}' to replace with generated anchor "
                f"'{edit.new_anchor_text}' in node {edit.node_id}"
            )

    elif edit.operation == Operation.REMOVE_LINK:
        # Logic for REMOVE_LINK: dead link, nothing good to replace it
        # with - strip the <a> wrapper but keep its text as plain text.
        # Edge case handler: the link this <a> pointed to is dead and
        # nothing relevant was found to replace it with. .unwrap() is a
        # built-in BeautifulSoup method that removes the tag itself but
        # keeps its contents in place - "setup guide" stays as plain
        # text, the <a href="..."> wrapper around it disappears.
        a = _find_anchor_tag(tag, edit.match_anchor_text, edit.match_href)
        if a is None:
            raise RuntimeError(
                f"REMOVE_LINK: could not re-locate anchor "
                f"'{edit.match_anchor_text}' -> '{edit.match_href}' in node {edit.node_id}"
            )
        _unwrap_link(a)

    else:
        raise ValueError(f"Unknown operation {edit.operation}")


def insert_related_line(parsed: ParsedPost, node_id: str, links: List[tuple]) -> None:
    """A new paragraph "Related: <a>Title</a> · <a>Title</a>" right after the block node_id sits in
    (after the whole list, for a bullet). links: [(href, title)]. Nothing else changes."""
    tag = parsed.tag_for(node_id)
    if tag.name == "li":
        tag = tag.find_parent(["ul", "ol"]) or tag
    elif tag.name == "span" and tag.parent is not None and tag.parent.name in ("p", "li", "blockquote"):
        tag = tag.parent
    p = parsed.soup.new_tag("p")
    p.append("Related: ")
    for i, (href, title) in enumerate(links):
        if i:
            p.append(" · ")
        a = parsed.soup.new_tag("a", href=href)
        a.string = title
        p.append(a)
    tag.insert_after(p)


def apply_all(parsed: ParsedPost, edits: List[ValidatedEdit]) -> str:
    """
    Applies every validated edit, then serializes. If ANY edit fails to
    apply cleanly, we abort and raise rather than pushing a half-patched
    post - see pipeline.py's _run_safety_checks for the
    img/link-count assertions run on the result of this function.
    """
    for edit in edits:
        apply_edit(parsed, edit)
    return parsed.render()