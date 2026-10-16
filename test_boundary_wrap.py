"""
test_boundary_wrap.py
======================
Targeted tests for the cross-tag-boundary wrapping upgrade in patcher.py:
_wrap_phrase_across_boundaries, the updated _wrap_first_occurrence_in_link,
and the redefined phrase_is_patchable (now a dry run of the real logic).

Run: python3 test_boundary_wrap.py
"""
from bs4 import BeautifulSoup

from patcher import (
    _wrap_first_occurrence_in_link,
    _relocate_anchor,
    phrase_is_patchable,
    relocate_is_patchable,
)


def _tag(html):
    return BeautifulSoup(html, "html.parser").find(True)


def case_1_original_repro():
    """The exact case that used to crash: phrase split across <strong>."""
    tag = _tag("<p>Our <strong>SEO</strong> tools guide beginners well.</p>")
    assert phrase_is_patchable(tag, "SEO tools") is True

    ok = _wrap_first_occurrence_in_link(tag, "SEO tools", "https://example.com/seo", "SEO tools")
    assert ok is True, "expected the boundary-crossing wrap to succeed"

    out = str(tag)
    print("case_1 output:", out)
    assert '<a href="https://example.com/seo"><strong>SEO</strong> tools</a>' in out
    # formatting preserved, no duplicate/dangling <strong> left behind
    assert out.count("<strong>") == 1
    assert out.count("<a ") == 1


def case_2_partial_mid_tag_rejected():
    """Match boundary falls PARTWAY through <strong>'s own text - must reject, not crash."""
    tag = _tag("<p>Our <strong>SEO</strong> tools guide beginners well.</p>")
    # "EO tools" starts mid-way through the <strong> content - can't split
    # part of a tag's own text safely.
    assert phrase_is_patchable(tag, "EO tools") is False

    ok = _wrap_first_occurrence_in_link(tag, "EO tools", "https://example.com/seo", "EO tools")
    assert ok is False
    # tag must be completely untouched
    assert str(tag) == "<p>Our <strong>SEO</strong> tools guide beginners well.</p>"


def case_3_existing_link_overlap_rejected():
    """Phrase overlaps an existing <a> - must reject (no nested links)."""
    tag = _tag('<p>Read <a href="/x">our guide</a> today for tips.</p>')
    assert phrase_is_patchable(tag, "guide today") is False

    ok = _wrap_first_occurrence_in_link(tag, "guide today", "https://example.com/y", "guide today")
    assert ok is False
    assert str(tag) == '<p>Read <a href="/x">our guide</a> today for tips.</p>'


def case_4_plain_single_fragment_regression():
    """Ordinary case (no tag boundary at all) must still work via the fast path."""
    tag = _tag("<p>Read our complete guide to onboarding.</p>")
    assert phrase_is_patchable(tag, "complete guide") is True

    ok = _wrap_first_occurrence_in_link(tag, "complete guide", "https://example.com/z", "complete guide")
    assert ok is True
    assert '<a href="https://example.com/z">complete guide</a>' in str(tag)


def case_5_string_replace_relocation_across_boundary():
    """STRING_REPLACE relocating an existing anchor onto a boundary-crossing phrase."""
    tag = _tag('<p><a href="/old">old link</a> and our <strong>SEO</strong> tools guide beginners well.</p>')
    assert relocate_is_patchable(tag, "old link", "/old", "SEO tools") is True

    ok = _relocate_anchor(tag, "old link", "/old", "SEO tools", "/old")
    assert ok is True
    out = str(tag)
    print("case_5 output:", out)
    assert '<a href="/old"><strong>SEO</strong> tools</a>' in out
    # the old anchor text is gone from its old spot (unwrapped), and there's
    # still exactly one <a> in the tree (relocated, not duplicated)
    assert out.count("<a ") == 1
    assert "old link" in out  # unwrapped plain text remains, just no longer linked


def case_6_generated_injection_style_drops_formatting():
    """
    anchor_text != phrase (as in GENERATED_INJECTION): the matched
    formatting is intentionally dropped and the generated text shown
    plainly instead.
    """
    tag = _tag("<p>Our <strong>SEO</strong> tools guide beginners well.</p>")
    ok = _wrap_first_occurrence_in_link(tag, "SEO tools", "https://example.com/seo", "search engine optimization tools")
    assert ok is True
    out = str(tag)
    print("case_6 output:", out)
    assert "<strong>" not in out
    assert '<a href="https://example.com/seo">search engine optimization tools</a>' in out


def main():
    case_1_original_repro()
    print("PASS: case 1 (original crash repro - now wraps correctly)")
    case_2_partial_mid_tag_rejected()
    print("PASS: case 2 (partial mid-tag boundary - cleanly rejected)")
    case_3_existing_link_overlap_rejected()
    print("PASS: case 3 (existing link overlap - cleanly rejected)")
    case_4_plain_single_fragment_regression()
    print("PASS: case 4 (plain single-fragment regression)")
    case_5_string_replace_relocation_across_boundary()
    print("PASS: case 5 (STRING_REPLACE relocation across boundary)")
    case_6_generated_injection_style_drops_formatting()
    print("PASS: case 6 (generated anchor text drops old formatting)")
    print("\nALL BOUNDARY-WRAP TESTS PASSED.")


if __name__ == "__main__":
    main()
