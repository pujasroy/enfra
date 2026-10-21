"""
test_writer_pointers.py - offline tests for the two "the writer points at a page" rules.
=========================================================================================
  title match    a paragraph quoting a page's title word for word links exactly those words,
                 ahead of the page's other mentions and of shorter phrases inside it
  pointer phrase "check out our guide on X", "(The full walkthrough: X)", "see also: X" ...
                 - the reference after it is found, gets a lower bar, and wins for its page
No Jev, no network, no cost.

    python3 -m unittest test_writer_pointers
"""
import _paths  # noqa: F401  (finds the shared core/ folder)
import os
import sys
import unittest

os.environ.setdefault("JEV_MOCK", "1")
os.environ.setdefault("JEV_QUIET", "1")
os.environ.setdefault("LINK_DENSITY", "10")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import term_linker as tl                 # noqa: E402
from inventory import Page               # noqa: E402
from models import LinkableNode          # noqa: E402

B = "https://www.frase.io/blog"
TITLES = {1: "How to Make Your Website Agent-Ready | Frase.io",
          2: "What Is WebMCP? Websites That Hand AI Agents Tools",
          3: "Agent Readiness Checklist",
          4: "SEO"}


class Inv:
    def __init__(self):
        self.pages = {i: Page(i, f"{B}/p{i}", t) for i, t in TITLES.items()}

    def get(self, pid):
        return self.pages.get(pid)


def node(nid, text, tag="li"):
    return LinkableNode(node_id=nid, text=text, tag_name=tag)


WEBMCP = ("Be readable first. Clean HTML, real headings, working schema markup, a Markdown version of your "
          "content, an llms.txt. An agent that can't parse your pages has no use for your tools. "
          "(The full walkthrough: how to make your website agent-ready.)")


class TitleMatchTest(unittest.TestCase):
    def test_the_webmcp_case(self):
        out = tl.title_matches([node("n35", WEBMCP)], Inv())
        self.assertEqual([(t.anchor, t.page.id, t.kind, t.cue) for t in out],
                         [("how to make your website agent-ready", 1, "title", True)])

    def test_title_before_the_question_mark_and_whole_words_only(self):
        text = "Before you build, see our explainer on what is WebMCP. Not SEO or agent readiness checklists."
        out = tl.title_matches([node("n1", text)], Inv())
        self.assertEqual([t.page.id for t in out], [2], "the 3-word head of a 'X? Y' title; no partial word match")

    def test_three_word_title_counts_only_after_a_pointer(self):
        self.assertEqual(tl.title_matches([node("n1", "The agent readiness checklist is long.")], Inv()), [],
                         "a 3-word title as an ordinary phrase is left to Jev")
        out = tl.title_matches([node("n1", "Grab our template: agent readiness checklist.")], Inv())
        self.assertEqual([(t.page.id, t.cue) for t in out], [(3, True)])

    def test_short_titles_are_not_matched(self):
        self.assertEqual(tl.title_matches([node("n1", "Good SEO matters.")], Inv()), [])

    def test_the_post_itself_is_never_a_target(self):
        self.assertEqual(tl.title_matches([node("n35", WEBMCP)], Inv(), exclude_ids=[1]), [])


class CueTest(unittest.TestCase):
    def ref(self, text):
        return [text[a:b] for a, b in tl.cue_regions(text)]

    def test_pointer_phrases(self):
        for text, want in [
            ("For the details, check out our guide on content refresh.", "content refresh."),
            ("Read our post about keyword clustering before you start.", "keyword clustering before you start."),
            ("(The full walkthrough: how to make your website agent-ready.)", "how to make your website agent-ready.)"),
            ("See also: AI search visibility", "AI search visibility"),
            ("We cover this in more detail in our GEO playbook.", "GEO playbook."),
            ("Take a look at the step-by-step tutorial on schema markup.", "schema markup."),
        ]:
            self.assertEqual(self.ref(text), [want], text)

    def test_ordinary_text_has_no_pointer(self):
        for text in ["See how agents read your pages.", "A guide dog walks.", "Our tools help teams write faster."]:
            self.assertEqual(self.ref(text), [], text)


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.inv = Inv()

    def link(self, nid, anchor, start, pid, score, kind="term", cue=False):
        return tl.TermLink(nid, anchor, start, self.inv.get(pid), score, 0.5, {}, kind=kind, cue=cue)

    def test_title_beats_an_earlier_mention_and_overlapping_phrases(self):
        order = {"n2": 2, "n35": 35}
        earlier = self.link("n2", "agent", 10, 1, 0.74)                                  # first mention, decent fit
        inside = self.link("n35", "website agent-ready", WEBMCP.index("website agent"), 1, 0.90)
        title = tl.title_matches([node("n35", WEBMCP)], self.inv)[0]
        chosen = tl.select_links([earlier, inside, title], order, budget=10)
        self.assertEqual([(t.node_id, t.anchor) for t in chosen], [("n35", "how to make your website agent-ready")])

    def test_intro_rule_does_not_take_a_title_link_away(self):
        # the WebMCP bug: "AI agents" in the intro also fits the page, and "the intro gets a link"
        # used to move the page's only link there, dropping the quoted title
        order = {"n1": 1, "n35": 35}
        intro_mention = self.link("n1", "AI agents", 0, 1, 0.60)
        title = tl.title_matches([node("n35", WEBMCP)], self.inv)[0]
        other = self.link("n1", "agent readiness", 20, 3, 0.70)
        chosen = tl.select_links([intro_mention, title, other], order, budget=10, intro={"n1"})
        got = {(t.node_id, t.anchor) for t in chosen}
        self.assertIn(("n35", "how to make your website agent-ready"), got)
        self.assertIn(("n1", "agent readiness"), got, "the intro still gets a link - from another page")

    def test_pointer_mention_wins_over_the_first_mention(self):
        order = {"n1": 1, "n9": 9}
        first = self.link("n1", "agent readiness", 0, 3, 0.80)
        pointed = self.link("n9", "agent readiness", 30, 3, 0.62, cue=True)
        chosen = tl.select_links([first, pointed], order, budget=10)
        self.assertEqual([t.node_id for t in chosen], ["n9"])

    def test_pointer_lowers_the_bar_in_judging(self):
        class Jev:                       # Jev says 0.45: below TERM_KEEP, enough after a pointer
            def ask(self, stage, state, spec):
                return {k: ({"noul": 0.45} if q["type"] == "noul" else {"choice": "p3", "confidence": 0.8,
                                                                         "probabilities": {"p3": 0.8}})
                        for k, q in spec.items()}
        text_cue = "For more, check out our guide on agent readiness."
        text_plain = "Agent readiness matters for every site we audit."
        for text, expect in [(text_cue, 1), (text_plain, 0)]:
            start = text.lower().index("agent readiness")
            sp = tl.Span("n1", start, start + 15, text[start:start + 15], ("agent", "readiness"), [3])
            out = tl.judge_paragraph(Jev(), {"paragraph": text}, [sp], self.inv)
            self.assertEqual(len(out), expect, text)
            if out:
                self.assertTrue(out[0].cue)


class CommaAnchorTest(unittest.TestCase):
    """A comma inside an anchor: Jev decides whether the whole phrase is one name in that paragraph."""

    class Jev:
        def __init__(self, yes):
            self.yes, self.asked = yes, []

        def ask(self, stage, state, spec):
            self.asked += [q["instructions"]["phrase"] for q in spec.values()]
            return {k: {"noul": 0.9 if q["instructions"]["phrase"] in self.yes else 0.1} for k, q in spec.items()}

    def test_jev_says_one_name_or_not(self):
        inv = Inv()
        jev = self.Jev(yes={"SEO, Marketing, and Tech"})
        items = [("Our hub for SEO, Marketing, and Tech teams.", "SEO, Marketing, and Tech", inv.get(3)),
                 ("We cover tracking, monitoring and alerts.", "tracking, monitoring", inv.get(3))]
        scores = tl.judge_punctuation(jev, items)
        self.assertEqual([s >= tl.PUNCT_KEEP for s in scores], [True, False])
        self.assertEqual(jev.asked, ["SEO, Marketing, and Tech", "tracking, monitoring"], "one question each")

    def test_confirmed_comma_anchor_can_be_linked(self):
        inv = Inv()
        t = tl.TermLink("n1", "SEO, Marketing, and Tech", 4, inv.get(3), 0.8, 0.5, {})
        self.assertEqual(tl.select_links([t], {"n1": 1}, budget=5), [], "unconfirmed: the plain rule blocks it")
        t.punct_ok = True
        self.assertEqual([x.anchor for x in tl.select_links([t], {"n1": 1}, budget=5)], ["SEO, Marketing, and Tech"])

    def test_other_anchor_rules_still_apply(self):
        self.assertFalse(tl.anchor_ok("tracking, monitoring across", 0.9, punct_ok=True), "still can't end on 'across'")



class PunctuationAnchorTest(unittest.TestCase):
    """The Vivitrol post: prev/next nav glued titles into the text, and 'Shakes: Why They Happen' /
    'Carry Narcan? (Hint: Probably' got linked as half-titles."""

    def test_punctuated_anchors(self):
        import term_linker as tl
        assert tl.unbalanced("Carry Narcan? (Hint: Probably")
        assert not tl.anchor_ok("Carry Narcan? (Hint: Probably", 0.9, punct_ok=True)   # never, even if Jev says yes
        assert not tl.anchor_ok("Shakes: Why They Happen", 0.9)                       # colon needs Jev
        assert tl.anchor_ok("Shakes: Why They Happen", 0.9, punct_ok=True)
        assert tl.anchor_ok("Node.js tutorial", 0.9)                                  # a dot inside a word is fine
        assert not tl.needs_punct_check("content refresh guide.")                     # trailing stop ignored
        import site_pages
        html = ('<article><p>Opioid withdrawal can start within hours.</p>'
                '<div class="post-navigation"><a href="/a">Opioid Shakes: Why They Happen</a>'
                '<a href="/b">Should You Carry Narcan? (Hint: Probably Yes)</a></div>'
                '<p>Next, talk to your doctor.</p>'
                '<div><span>Previous post</span> <a href="/c">Older thing</a></div></article>')
        from bs4 import BeautifulSoup
        body = site_pages.article_body(BeautifulSoup(html, "html.parser"))
        text = str(body)
        assert "Shakes" not in text and "Narcan" not in text and "Older thing" not in text
        assert "Next, talk to your doctor" in text

    def test_elementor_post_content_is_the_body(self):
        """Elementor sites have no <article>/<main>: without this the whole <body> was read."""
        import site_pages
        from bs4 import BeautifulSoup
        para = "<p>" + "Vivitrol blocks opioid receptors for about a month. " * 12 + "</p>"
        html = ('<body><header><a href="/">Skip to content</a> Check Insurance</header>'
                '<div class="post_content"><div class="elementor-widget-theme-post-content">' + para + para +
                '</div><div class="sidebar"><p>Partial Hospitalization Program</p></div></div>'
                '<div class="elementor-post-navigation"><a rel="prev" href="/x">Alcohol Shakes: Why They Happen</a></div></body>')
        text = site_pages.article_body(BeautifulSoup(html, "html.parser")).get_text(" ", strip=True)
        self.assertTrue(text.startswith("Vivitrol blocks"))
        for junk in ("Skip to content", "Partial Hospitalization", "Shakes"):
            self.assertNotIn(junk, text)

if __name__ == "__main__":
    unittest.main()
