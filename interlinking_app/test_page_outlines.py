"""
test_page_outlines.py - Jev reads what a page covers (headings + opening), not just its title.
    python3 -m unittest test_page_outlines
"""
import json
import os
import tempfile
import unittest

os.environ.setdefault("ENGINE_DATA", tempfile.mkdtemp())
os.environ["JEV_MOCK"] = "1"
import _paths  # noqa: E402,F401
import sitemap_source as ss  # noqa: E402

PAGE = """<html><head><title>IOP | Greater Boston</title><meta name="description" content="Call us."></head>
<body><header>Skip to content Check Insurance</header>
<div class="elementor-widget-theme-post-content">
<p>Clinically reviewed by Dr. Someone</p>
<p>Our Intensive Outpatient Program gives you structured addiction treatment for several hours a day,
three to five days a week, while you keep living at home and keep your job.</p>
<h2>Table of Contents</h2>
<h2>What Is an IOP?</h2><p>text</p><h2>Who Is IOP For?</h2><h2>What a Week Looks Like</h2>
<h2>Insurance and Cost</h2><h2>Related posts</h2></div>
<footer>Partial Hospitalization Program</footer></body></html>"""


class OutlineTest(unittest.TestCase):
    def test_outline_is_headings_and_opening(self):
        t, m, o = ss.page_info(PAGE)
        self.assertEqual(t, "IOP")
        self.assertIn("Sections: What Is an IOP? · Who Is IOP For? · What a Week Looks Like · Insurance and Cost", o)
        self.assertIn("Opens: Our Intensive Outpatient Program gives you structured addiction treatment", o)
        for junk in ("Table of Contents", "Related posts", "Clinically reviewed", "Check Insurance", "Partial"):
            self.assertNotIn(junk, o)
        self.assertLessEqual(len(o), ss.OUTLINE_MAX)

    def test_old_cache_entries_are_read_once_more(self):
        site = "outline-test.example"
        path = ss._cache_path(site)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump({"https://outline-test.example/iop/": {"title": "IOP", "meta": "Call us."}}, fh)
        calls = []

        def fetcher(u):
            calls.append(u)
            return PAGE
        got = ss.fetch_metas(["https://outline-test.example/iop/"], site, fetcher=fetcher, delay=0)
        self.assertEqual(len(calls), 1)                                   # no outline yet: read again
        self.assertTrue(got["https://outline-test.example/iop/"]["outline"].startswith("Sections:"))
        ss.fetch_metas(["https://outline-test.example/iop/"], site, fetcher=fetcher, delay=0)
        self.assertEqual(len(calls), 1)                                   # now cached
        self.assertIn("https://outline-test.example/iop/", ss.cached_outlines(site))

    def test_outline_reaches_the_inventory_and_one_page_questions(self):
        import inventory
        import term_linker as tl
        p = inventory.page_from_wp({"id": 7, "link": "https://x.example/iop/", "title": {"rendered": "IOP"},
                                    "_outline": "Sections: What Is an IOP?"})
        self.assertEqual(p.outline, "Sections: What Is an IOP?")
        self.assertEqual(p.fingerprint, inventory.Page(7, p.url, p.title, p.meta).fingerprint)  # not an "edit"

        seen = []

        class Spy:
            def ask(self, stage, state, spec):
                seen.append(spec)
                return {}

        class Inv:
            def get(self, pid):
                return p
        tl.judge_paragraph(Spy(), {"paragraph": "an intensive outpatient program"},
                           [tl.Span("n1", 0, 3, "IOP", ("iop",), [7])], Inv())
        self.assertTrue(seen)
        if seen:
            noul = next(v for k, v in seen[0].items() if k.startswith("t"))
            choice = next(v for k, v in seen[0].items() if k.startswith("c"))
            self.assertEqual(noul["instructions"]["candidate_page"]["outline"], "Sections: What Is an IOP?")
            self.assertNotIn("Sections:", json.dumps(choice))             # long lists stay title-only


if __name__ == "__main__":
    unittest.main()
