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


if __name__ == "__main__":
    unittest.main()
