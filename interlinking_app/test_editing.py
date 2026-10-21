"""
test_editing.py - offline tests for the editing half of the pipeline (no APIs, no network).
=============================================================================================

  patcher.py     wrapping a phrase in a link even when it crosses inline tags
                 ("Our <strong>SEO</strong> tools"), and refusing edits it can't make safely
  validator.py   the same page is never linked twice in one run
  llm_proposer_minimax.py
                 the prompt MiniMax gets: candidate excerpts, surrounding-paragraph CONTEXT,
                 existing links resolved to what their target page says now

Run:  python3 -m unittest test_editing
"""
import _paths  # noqa: F401  (finds the shared core/ folder)
import unittest

from bs4 import BeautifulSoup

from llm_proposer_minimax import build_batch_user_prompt
from models import Candidate, ExistingLink, LinkableNode, LinkProposal, Operation
from patcher import _relocate_anchor, _wrap_first_occurrence_in_link, phrase_is_patchable, relocate_is_patchable
from validator import validate_all


def _tag(html):
    return BeautifulSoup(html, "html.parser").find(True)


class PatcherTest(unittest.TestCase):
    def test_phrase_across_an_inline_tag(self):
        tag = _tag("<p>Our <strong>SEO</strong> tools guide beginners well.</p>")
        self.assertTrue(phrase_is_patchable(tag, "SEO tools"))
        self.assertTrue(_wrap_first_occurrence_in_link(tag, "SEO tools", "https://example.com/seo", "SEO tools"))
        out = str(tag)
        self.assertIn('<a href="https://example.com/seo"><strong>SEO</strong> tools</a>', out)
        self.assertEqual((out.count("<strong>"), out.count("<a ")), (1, 1), "formatting kept, nothing duplicated")

    def test_match_starting_inside_a_tag_is_refused(self):
        html = "<p>Our <strong>SEO</strong> tools guide beginners well.</p>"
        tag = _tag(html)
        self.assertFalse(phrase_is_patchable(tag, "EO tools"))
        self.assertFalse(_wrap_first_occurrence_in_link(tag, "EO tools", "https://example.com/seo", "EO tools"))
        self.assertEqual(str(tag), html, "untouched")

    def test_overlap_with_an_existing_link_is_refused(self):
        html = '<p>Read <a href="/x">our guide</a> today for tips.</p>'
        tag = _tag(html)
        self.assertFalse(phrase_is_patchable(tag, "guide today"))
        self.assertFalse(_wrap_first_occurrence_in_link(tag, "guide today", "https://example.com/y", "guide today"))
        self.assertEqual(str(tag), html, "no nested links")

    def test_plain_phrase(self):
        tag = _tag("<p>Read our complete guide to onboarding.</p>")
        self.assertTrue(_wrap_first_occurrence_in_link(tag, "complete guide", "https://example.com/z", "complete guide"))
        self.assertIn('<a href="https://example.com/z">complete guide</a>', str(tag))

    def test_moving_an_existing_link_onto_a_phrase_across_a_tag(self):
        tag = _tag('<p><a href="/old">old link</a> and our <strong>SEO</strong> tools guide beginners well.</p>')
        self.assertTrue(relocate_is_patchable(tag, "old link", "/old", "SEO tools"))
        self.assertTrue(_relocate_anchor(tag, "old link", "/old", "SEO tools", "/old"))
        out = str(tag)
        self.assertIn('<a href="/old"><strong>SEO</strong> tools</a>', out)
        self.assertEqual(out.count("<a "), 1, "moved, not duplicated")
        self.assertIn("old link", out, "the old words stay as plain text")

    def test_generated_anchor_replaces_the_matched_words(self):
        tag = _tag("<p>Our <strong>SEO</strong> tools guide beginners well.</p>")
        self.assertTrue(_wrap_first_occurrence_in_link(tag, "SEO tools", "https://example.com/seo",
                                                       "search engine optimization tools"))
        out = str(tag)
        self.assertNotIn("<strong>", out)
        self.assertIn('<a href="https://example.com/seo">search engine optimization tools</a>', out)


class _FakeParsedPost:
    """The two methods validate_all() needs: node() and tag_for()."""

    def __init__(self, nodes):
        self._nodes = nodes
        self._tags = {nid: BeautifulSoup(f"<p>{n.text}</p>", "html.parser").p for nid, n in nodes.items()}

    def node(self, node_id):
        return self._nodes[node_id]

    def tag_for(self, node_id):
        return self._tags[node_id]


class _FakeWP:
    def resolve_permalink(self, post_id):
        return f"https://example.com/blog/page-{post_id}/"

    def post_is_valid_target(self, post_id):
        return post_id == 999


class ValidatorTest(unittest.TestCase):
    def test_same_page_is_linked_once_per_run(self):
        nodes = {"n1": LinkableNode(node_id="n1", text="Good content strategy matters."),
                 "n2": LinkableNode(node_id="n2", text="Great content strategy wins.")}
        proposals = [LinkProposal(node_id=nid, operation=Operation.INJECTION, new_anchor_text="content strategy",
                                  target_post_id=999, reason="test") for nid in ("n1", "n2")]
        accepted, rejected = validate_all(proposals, _FakeParsedPost(nodes), wp=_FakeWP(), current_post_id=0)
        self.assertEqual([e.node_id for e in accepted], ["n1"])
        self.assertEqual([p.node_id for p, _ in rejected], ["n2"])
        self.assertIn("already linked", rejected[0][1])


class MiniMaxPromptTest(unittest.TestCase):
    def test_candidates_show_their_excerpt(self):
        node = LinkableNode(node_id="n0", text="Our SEO tools help beginners.")
        cands = [Candidate(target_post_id=1, title="Content Optimization Strategy", url="https://x/co",
                           excerpt="A guide to refreshing old blog content for SEO.")]
        prompt = build_batch_user_prompt([(node, cands)])
        self.assertIn('title="Content Optimization Strategy"', prompt)
        self.assertIn('excerpt="A guide to refreshing old blog content for SEO."', prompt)

    def test_context_from_the_paragraphs_around_it(self):
        n0, n1, n2 = (LinkableNode(node_id=f"n{i}", text=t) for i, t in enumerate(
            ["First paragraph about onboarding.", "Second paragraph, the one we're evaluating.",
             "Third paragraph wraps things up."]))
        prompt = build_batch_user_prompt([(n1, [Candidate(target_post_id=1, title="Onboarding Guide", url="https://x/o")])],
                                         all_nodes_in_order=[n0, n1, n2])
        self.assertIn('PRECEDING: "First paragraph about onboarding."', prompt)
        self.assertIn('FOLLOWING: "Third paragraph wraps things up."', prompt)
        self.assertIn('TEXT: "Second paragraph, the one we\'re evaluating."', prompt)

    def test_existing_link_shows_what_its_target_says_now(self):
        node = LinkableNode(node_id="n0", text="Check out our SEO tools guide for more.",
                            existing_links=[ExistingLink(node_id="n0", anchor_text="SEO tools guide", href="https://x/seo")])
        cands = [Candidate(target_post_id=5, title="Pricing Plans", url="https://x/seo",
                           excerpt="Compare our monthly and annual pricing tiers.")]
        prompt = build_batch_user_prompt([(node, cands)])
        self.assertIn('current_title="Pricing Plans"', prompt)
        self.assertIn('current_excerpt="Compare our monthly and annual pricing tiers."', prompt)

    def test_existing_link_outside_the_candidates(self):
        node = LinkableNode(node_id="n0", text="See the docs for details.",
                            existing_links=[ExistingLink(node_id="n0", anchor_text="docs", href="https://external.example/docs")])
        prompt = build_batch_user_prompt([(node, [Candidate(target_post_id=1, title="Some Page", url="https://x/other")])])
        self.assertIn('anchor_text="docs" href="https://external.example/docs"', prompt)
        self.assertNotIn("current_title=", prompt)

    def test_no_context_without_the_full_post(self):
        prompt = build_batch_user_prompt([(LinkableNode(node_id="n0", text="Some text here."),
                                           [Candidate(target_post_id=1, title="A Page", url="https://x/a")])])
        self.assertNotIn("CONTEXT", prompt)


if __name__ == "__main__":
    unittest.main()
