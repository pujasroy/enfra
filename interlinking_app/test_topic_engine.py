"""
test_topic_engine.py - offline tests for topic order and the placement nudges.
===============================================================================
Fake inventory and fake Jev scores - no Jev, no network, no cost.

    python3 -m unittest test_topic_engine
"""
import _paths  # noqa: F401  (finds the shared core/ folder)
import os
import sys
import tempfile
import unittest

TMP = tempfile.mkdtemp()
os.environ.setdefault("JEV_MOCK", "1")
os.environ.setdefault("INVENTORY_DIR", TMP)
os.environ.setdefault("JEV_STAGE1_CACHE", os.path.join(TMP, "stage1.json"))
os.environ.setdefault("JEV_ANSWER_CACHE", os.path.join(TMP, "answers.json"))
os.environ.setdefault("JEV_QUIET", "1")
os.environ.setdefault("LINK_DENSITY", "10")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import term_linker as tl      # noqa: E402
import topic_engine as tg     # noqa: E402
from inventory import Page    # noqa: E402

B = "https://example.com/blog"
PAGES = {1: ("Content refresh in 2026: what to update and what to skip", "intro"),
         2: ("Refresh old blog posts: a walkthrough", "howto"),
         3: ("SEO content refresh checklist", "list"),
         4: ("Keyword research guide", "intro")}
MAP = {"host": "example.com", "broad": ["Content", "SEO"],
       "topics": [{"name": "Content refresh", "broad": 0, "about": "", "not_for": ""},
                  {"name": "Keyword research", "broad": 1, "about": "", "not_for": ""}],
       "pages": [[t, f"{B}/p{i}/", "", [0] if i < 4 else [1], [0] if i < 4 else [1]] for i, (t, r) in PAGES.items()],
       "roles": [r for t, r in PAGES.values()]}


class Inv:
    def __init__(self):
        self.pages = {i: Page(i, f"{B}/p{i}/", t) for i, (t, r) in PAGES.items()}

    def get(self, pid):
        return self.pages.get(pid)


class TopicOrderTest(unittest.TestCase):
    def setUp(self):
        self.inv = Inv()
        self.st = tg.SiteTopics(MAP, self.inv)
        self.order = {"n1": 1, "n2": 2, "n3": 3}

    def link(self, nid, anchor, pid, score, alts):
        return tl.TermLink(nid, anchor, 0, self.inv.get(pid), score, 0.0, alts)

    def test_first_plain_mention_goes_to_the_introduction(self):
        found = [self.link("n1", "content refresh", 2, 0.64, {1: 0.46, 2: 0.64, 3: 0.60}),
                 self.link("n3", "content refresh", 2, 0.70, {1: 0.50, 2: 0.70})]
        self.assertEqual(tg.topic_order(found, self.st, self.order, self.inv), 1)
        self.assertEqual(found[0].page.id, 1, "first mention: the introduction")
        self.assertEqual(found[1].page.id, 2, "later mention: the deeper page")

    def test_specific_phrase_keeps_its_page(self):
        found = [self.link("n1", "content refresh checklist", 3, 0.80, {1: 0.50, 3: 0.80})]
        self.assertEqual(tg.topic_order(found, self.st, self.order, self.inv), 0)
        self.assertEqual(found[0].page.id, 3)

    def test_weak_introduction_fit_is_not_forced(self):
        found = [self.link("n1", "content refresh", 2, 0.64, {1: 0.20, 2: 0.64})]
        self.assertEqual(tg.topic_order(found, self.st, self.order, self.inv), 0)

    def test_one_word_anchor_untouched(self):
        found = [self.link("n1", "refresh", 2, 0.70, {1: 0.60, 2: 0.70})]
        self.assertEqual(tg.topic_order(found, self.st, self.order, self.inv), 0)

    def test_already_introduced_topic(self):
        found = [self.link("n1", "content refresh", 1, 0.70, {1: 0.70, 2: 0.65}),
                 self.link("n2", "content refresh", 2, 0.75, {1: 0.60, 2: 0.75})]
        self.assertEqual(tg.topic_order(found, self.st, self.order, self.inv), 0)


class Node:
    def __init__(self, nid, tag, text):
        self.node_id, self.tag_name, self.text = nid, tag, text


class NudgeTest(unittest.TestCase):
    def setUp(self):
        self.old = (tl.BULLET_NUDGE, tl.ADJACENT_NUDGE)
        tl.BULLET_NUDGE = tl.ADJACENT_NUDGE = 0.10

    def tearDown(self):
        tl.BULLET_NUDGE, tl.ADJACENT_NUDGE = self.old

    def test_paragraph_preferred_over_an_equal_bullet(self):
        nodes = [Node("n1", "li", "Use keyword research tools."), Node("n2", "p", "Keyword research starts with seeds.")]
        P = Page(4, f"{B}/p4/", "Keyword research guide")
        # the earliest mention normally wins when it is within FIRST_MENTION_SLACK (0.20) of the best;
        # the nudge pushes this bullet (0.64 -> 0.54) out of that range, so the paragraph (0.82) links
        found = [tl.TermLink("n1", "keyword research", 4, P, 0.64, 0.0), tl.TermLink("n2", "Keyword research", 0, P, 0.82, 0.0)]
        got = tl.select_links(found, {"n1": 1, "n2": 2}, 5, layout=tl.block_layout(nodes))
        self.assertEqual([t.node_id for t in got], ["n2"])
        tl.BULLET_NUDGE = 0.0
        got = tl.select_links(found, {"n1": 1, "n2": 2}, 5, layout=tl.block_layout(nodes))
        self.assertEqual([t.node_id for t in got], ["n1"], "without the nudge the earlier bullet would win")

    def test_clearly_better_bullet_still_wins(self):
        nodes = [Node("n1", "li", "Use keyword research tools."), Node("n2", "p", "Keyword research starts with seeds.")]
        P = Page(4, f"{B}/p4/", "Keyword research guide")
        found = [tl.TermLink("n1", "keyword research", 4, P, 0.90, 0.0), tl.TermLink("n2", "Keyword research", 0, P, 0.60, 0.0)]
        got = tl.select_links(found, {"n1": 1, "n2": 2}, 5, layout=tl.block_layout(nodes))
        self.assertEqual([t.node_id for t in got], ["n1"])

    def test_back_to_back_bullets_spread_out(self):
        nodes = [Node("n1", "li", "Alpha tools help."), Node("n2", "li", "Beta tools help."), Node("n3", "p", "Beta matters a lot.")]
        A, Bp = Page(1, f"{B}/a/", "Alpha"), Page(2, f"{B}/b/", "Beta")
        found = [tl.TermLink("n1", "Alpha tools", 0, A, 0.80, 0.0), tl.TermLink("n2", "Beta tools", 0, Bp, 0.75, 0.0),
                 tl.TermLink("n3", "Beta", 0, Bp, 0.70, 0.0)]
        got = tl.select_links(found, {"n1": 1, "n2": 2, "n3": 3}, 5, layout=tl.block_layout(nodes))
        self.assertEqual(sorted(t.node_id for t in got), ["n1", "n3"], "Beta moves out of the bullet right after a linked one")

    def test_side_by_side_allowed_without_an_alternative(self):
        nodes = [Node("n1", "li", "Alpha tools help."), Node("n2", "li", "Beta tools help.")]
        A, Bp = Page(1, f"{B}/a/", "Alpha"), Page(2, f"{B}/b/", "Beta")
        found = [tl.TermLink("n1", "Alpha tools", 0, A, 0.80, 0.0), tl.TermLink("n2", "Beta tools", 0, Bp, 0.75, 0.0)]
        got = tl.select_links(found, {"n1": 1, "n2": 2}, 5, layout=tl.block_layout(nodes))
        self.assertEqual(len(got), 2, "a nudge, not a ban")


if __name__ == "__main__":
    unittest.main()
