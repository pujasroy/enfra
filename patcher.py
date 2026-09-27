"""
patcher.py
==========
STEP 5 from the theory: deterministic DOM surgery.

Takes the ParsedPost (from parser.py, which still holds the live
BeautifulSoup tree) and a list of ValidatedEdit objects (from validator.py -
the ONLY things allowed in here), and mutates ONLY the specific tags named
by node_id. No LLM involved. No full-document regeneration.

Because every node we don't touch is left completely alone, when we
serialize back to HTML at the end, all images/figures/shortcodes/other
paragraphs come out byte-identical to the input. This is what structurally
prevents "images disappeared" and "other content got rewritten" bugs.
"""

from __future__ import annotations
from typing import List
from bs4 import NavigableString

from models import ValidatedEdit, Operation
from parser import ParsedPost


def _find_anchor_tag(tag, anchor_text: str, href: str):
    """Locate the exact <a> inside `tag` that matches text+href."""
    for a in tag.find_all("a"):
        if a.get_text() == anchor_text and a.get("href", "") == href:
            return a
    return None


def _wrap_first_occurrence_in_link(tag, phrase: str, href: str, anchor_text: str):
    """
    INJECTION case: find the exact text `phrase` inside `tag`'s text nodes
    and wrap just that span in a new <a>. Everything else in the tag - other
    text, existing child tags - is left untouched.
    """
    for text_node in list(tag.find_all(string=True, recursive=True)):
        if phrase not in text_node:
            continue
        # Skip text that's already inside a link (avoid nested anchors).
        if text_node.find_parent("a") is not None:
            continue

        before, _, after = text_node.partition(phrase)

        new_a = tag.new_tag if hasattr(tag, "new_tag") else None
        soup = text_node.find_parent()  # any ancestor gives us access to the soup via .new_tag below
        # BeautifulSoup tags don't carry a reference to the top-level soup
        # directly on Tag, so we walk up to find an object with new_tag().
        root = tag
        while getattr(root, "parent", None) is not None:
            root = root.parent
        a_tag = root.new_tag("a", href=href)
        a_tag.string = anchor_text

        text_node.replace_with(before, a_tag, after)
        return True

    return False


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

    a.unwrap()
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
        a = _find_anchor_tag(tag, edit.match_anchor_text, edit.match_href)
        if a is None:
            raise RuntimeError(
                f"URL_REPLACE: could not re-locate anchor "
                f"'{edit.match_anchor_text}' -> '{edit.match_href}' in node {edit.node_id}"
            )
        a["href"] = edit.new_href   # only the href changes; anchor text untouched

    elif edit.operation == Operation.STRING_REPLACE:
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
        ok = _relocate_anchor(
            tag, edit.match_anchor_text, edit.match_href, edit.new_anchor_text, edit.new_href
        )
        if not ok:
            raise RuntimeError(
                f"URL_STRING_REPLACE: could not re-locate anchor "
                f"'{edit.match_anchor_text}' -> '{edit.match_href}' in node {edit.node_id}"
            )

    elif edit.operation == Operation.INJECTION:
        ok = _wrap_first_occurrence_in_link(
            tag, edit.new_anchor_text, edit.new_href, edit.new_anchor_text
        )
        if not ok:
            raise RuntimeError(
                f"INJECTION: could not find text '{edit.new_anchor_text}' "
                f"to wrap in node {edit.node_id}"
            )

    elif edit.operation == Operation.GENERATED_REPLACE:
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
        a.unwrap()

    else:
        raise ValueError(f"Unknown operation {edit.operation}")


def apply_all(parsed: ParsedPost, edits: List[ValidatedEdit]) -> str:
    """
    Applies every validated edit, then serializes. If ANY edit fails to
    apply cleanly, we abort and raise rather than pushing a half-patched
    post - see pipeline.py's pre-write safety check (point 6) for the
    img/link-count assertions run on the result of this function.
    """
    for edit in edits:
        apply_edit(parsed, edit)
    return parsed.render()