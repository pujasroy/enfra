"""
test_anchor_and_editor_review.py - Jev picks how many words an anchor covers; Jev re-checks the
editor's links and repoints one only when another page is clearly better for the same words.
    python3 -m unittest test_anchor_and_editor_review
"""
import os
import tempfile
import unittest

os.environ["ENGINE_DATA"] = tempfile.mkdtemp()
os.environ["JEV_MOCK"] = "1"
os.environ.setdefault("LINK_DENSITY", "10")
import _paths  # noqa: E402,F401
import jev_linker  # noqa: E402
import pipeline  # noqa: E402
import term_linker as tl  # noqa: E402
import test_jev_pipeline as T  # noqa: E402
from inventory import Inventory, Page  # noqa: E402
from jev_client import JevStats  # noqa: E402
from parser import parse_post  # noqa: E402

TEXT = "Vivitrol doesn't manage acute withdrawal during opioid detox, so plan ahead."


class PickJev:
    """Answers every anchor Choice with the option whose text is `want` (else the first)."""
    def __init__(self, want):
        self.want, self.stats = want, JevStats()

    def ask(self, stage, state, spec):
        out = {}
        for k, q in spec.items():
            pick = next((c for c, txt in q["criteria"].items() if txt == self.want), next(iter(q["criteria"])))
            out[k] = {"choice": pick, "confidence": 0.9, "probabilities": {pick: 0.9}}
        return out


class AnchorSpanTest(unittest.TestCase):
    def test_options_stay_in_the_sentence_and_off_other_links(self):
        start = TEXT.find("during")
        opts = [ph for _, ph in tl.span_options(TEXT, start, "during")]
        self.assertEqual(opts[0], "during")                     # the chosen words come first
        self.assertIn("during opioid detox", opts)
        self.assertFalse(any("plan" in o or "," in o for o in opts), "never across the comma")
        blocked = [(TEXT.find("acute withdrawal"), TEXT.find("acute withdrawal") + len("acute withdrawal"))]
        opts = [ph for _, ph in tl.span_options(TEXT, start, "during", blocked)]
        self.assertFalse(any("withdrawal" in o for o in opts), "never over another link")

    def test_jev_widens_a_cut_off_anchor(self):
        page = Page(5, "https://s.com/opioid-detox/", "Opioid detox: what to expect")
        got = tl.refine_anchors(PickJev("during opioid detox"),
                                [{"text": TEXT, "start": TEXT.find("during"), "anchor": "during", "page": page}])
        self.assertEqual(got, [(TEXT.find("during"), "during opioid detox")])

    def test_jev_can_keep_the_words_as_they_are(self):
        page = Page(5, "https://s.com/opioid-detox/", "Opioid detox")
        s = TEXT.find("opioid detox")
        got = tl.refine_anchors(PickJev("opioid detox"), [{"text": TEXT, "start": s, "anchor": "opioid detox",
                                                           "page": page}])
        self.assertEqual(got, [(s, "opioid detox")])


class FitJev:
    """Term questions: Noul fit per page title; the Choice goes to the best-fitting page."""
    def __init__(self, fits):
        self.fits, self.stats = fits, JevStats()

    def ask(self, stage, state, spec):
        out, best = {}, {}
        for k, q in spec.items():
            if q["type"] == "noul":
                f = self.fits.get(q["instructions"]["candidate_page"]["title"], 0.1)
                out[k] = {"noul": f}
                si = k.split("_")[0][1:]
                if f > best.get(si, ("", -1))[1]:
                    best[si] = (k.split("_")[1], f)
        for k, q in spec.items():
            if q["type"] == "choice":
                pick = f"p{best[k[1:]][0]}" if k[1:] in best else "none"
                out[k] = {"choice": pick, "confidence": 0.9, "probabilities": {pick: 0.9}}
        return out


class EditorReviewTest(unittest.TestCase):
    def setUp(self):
        self.inv = Inventory("review_test")
        B = "https://s.com"
        self.inv.sync([Page(1, f"{B}/post/", "Vivitrol shot"), Page(2, f"{B}/programs/", "Our programs"),
                       Page(3, f"{B}/programs/iop/", "Intensive Outpatient Program"),
                       Page(4, f"{B}/blog/detox/", "Detox guide")])
        html = ('<p>Many people get medication alongside structured care through an '
                f'<a href="{B}/programs/">Intensive Outpatient Program</a>, where they build skills.</p>')
        self.parsed = parse_post(html)
        self.index = tl.TermIndex(self.inv, exclude_ids=[1])
        self.by_url = {jev_linker.topic_engine.norm_url(p.url): pid for pid, p in self.inv.pages.items()}

    def review(self, fits):
        stats = JevStats()
        sections = jev_linker.build_sections(self.parsed.nodes)
        sec_of = {n.node_id: si for si, sec in enumerate(sections) for n in sec["nodes"]}
        swaps = jev_linker.review_editor_links(FitJev(fits), self.parsed, self.inv, self.index, None, 1, "Vivitrol shot",
                                               {1}, {2: 1}, self.by_url, "https://s.com/post/", sections, sec_of,
                                               stats, say=lambda *a: None)
        return swaps, stats

    def test_clearly_better_page_takes_the_link(self):
        swaps, stats = self.review({"Our programs": 0.45, "Intensive Outpatient Program": 0.93})
        self.assertEqual([(s["old"], s["new"], s["anchor"]) for s in swaps],
                         [(2, 3, "Intensive Outpatient Program")])
        self.assertEqual(stats.editor_links, (1, 1))

    def test_editor_page_stays_unless_clearly_beaten(self):
        swaps, _ = self.review({"Our programs": 0.70, "Intensive Outpatient Program": 0.85})   # only 0.15 better
        self.assertEqual(swaps, [])
        swaps, _ = self.review({"Our programs": 0.20, "Intensive Outpatient Program": 0.70})   # not sure enough
        self.assertEqual(swaps, [])


class RepointInPipelineTest(unittest.TestCase):
    def test_only_jevs_repoint_changes_an_editor_link(self):
        wp = T.FakeWP(n_filler=10)
        wp.repair_links = False
        wp.posts[1]["content"] = wp.posts[1]["content"].replace(
            "<p>Sign up for a free trial today.</p>",
            '<p>We covered <a href="https://blog.example.com/post-3/">crawl budget</a> before.</p>')
        saved = jev_linker.review_editor_links

        def fake(jev, parsed, inv, *a, **k):
            n = next(n for n in parsed.nodes if "We covered" in n.text)
            return [{"node_id": n.node_id, "anchor": "crawl budget", "href": "https://blog.example.com/post-3/",
                     "old": 3, "new": 2, "old_fit": 0.3, "new_fit": 0.95}]
        jev_linker.review_editor_links = fake
        try:
            res = pipeline.refresh_internal_links(1, wp, dry_run=True, inventory=Inventory("repoint_pipe"))
        finally:
            jev_linker.review_editor_links = saved
        self.assertIn('href="https://blog.example.com/post-2/">crawl budget</a>', res.new_html)
        self.assertNotIn('href="https://blog.example.com/post-3/">crawl budget</a>', res.new_html)
        self.assertEqual(res.new_html.count('href="https://blog.example.com/post-2/"'), 1,
                         "the repointed page isn't linked a second time from its other mention")
        self.assertTrue(res.safety_check_passed, res.safety_check_notes)
        rep = [e for e in res.applied_edits if e.operation.value == "URL_REPLACE"]
        self.assertEqual(len(rep), 1)
        self.assertTrue(rep[0].requires_review)
        self.assertIn("old-dead-post", res.new_html, "every other editor link is untouched")


if __name__ == "__main__":
    unittest.main()
