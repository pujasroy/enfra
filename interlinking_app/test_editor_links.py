"""
test_editor_links.py - the editor's links stay: shown before, kept after, never repaired or
duplicated, and a paragraph may carry as many links as Jev passed.
    python3 -m unittest test_editor_links
"""
import os
import tempfile
import unittest

TMP = tempfile.mkdtemp()
os.environ["ENGINE_DATA"] = TMP
os.environ["JEV_MOCK"] = "1"
os.environ.setdefault("LINK_DENSITY", "10")
import _paths  # noqa: E402,F401
import site_pages  # noqa: E402
import test_jev_pipeline as T  # noqa: E402   (FakeWP, mock HTTP)
import pipeline  # noqa: E402
import validator  # noqa: E402
from inventory import Inventory  # noqa: E402


class KeepEditorLinksTest(unittest.TestCase):
    def test_links_listed_but_kept(self):
        html = '<p>See <a href="/blog/a/">our guide</a> and <a href="https://x.com/">elsewhere</a>.</p>'
        linkable = {site_pages.norm("https://s.com/blog/a/"): "https://s.com/blog/a/"}
        kept, gold = site_pages.strip_internal_links(html, "https://s.com/blog/post/", linkable, unwrap=False)
        self.assertIn('<a href="/blog/a/">our guide</a>', kept)
        self.assertEqual([g["anchor_text"] for g in gold], ["our guide"])
        stripped, _ = site_pages.strip_internal_links(html, "https://s.com/blog/post/", linkable)
        self.assertNotIn('href="/blog/a/"', stripped)          # the old test mode still works

    def _wp(self):
        wp = T.FakeWP(n_filler=10)
        # the editor already links the crawl-budget page; the text mentions crawl budget elsewhere too
        wp.posts[1]["content"] = wp.posts[1]["content"].replace(
            "<p>Sign up for a free trial today.</p>",
            '<p>We covered <a href="https://blog.example.com/post-2/">crawl budget</a> before.</p>')
        return wp

    def test_page_the_editor_linked_is_not_linked_again(self):
        res = pipeline.refresh_internal_links(1, self._wp(), dry_run=True, inventory=Inventory("editor_dup"))
        self.assertEqual(res.new_html.count('href="https://blog.example.com/post-2/"'), 1)
        self.assertIn('<a href="https://blog.example.com/post-2/">crawl budget</a>', res.new_html)

    def test_web_app_never_repairs_editor_links(self):
        wp = self._wp()
        wp.repair_links = False                  # what the web app's PastedSite says
        res = pipeline.refresh_internal_links(1, wp, dry_run=True, inventory=Inventory("editor_norepair"))
        self.assertIn("old-dead-post", res.new_html, "even a dead editor link is left exactly as it was")
        self.assertFalse([e for e in res.applied_edits if e.operation.value in ("REMOVE_LINK", "URL_REPLACE")])
        wp = self._wp()                          # the WordPress tool still repairs dead links
        res = pipeline.refresh_internal_links(1, wp, dry_run=True, inventory=Inventory("editor_repair"))
        self.assertNotIn("old-dead-post", res.new_html)

    def test_safety_check_refuses_any_change_to_an_editor_link(self):
        before = '<p>See <a href="https://s.com/a/">our guide</a> and more text here.</p>'
        repointed = before.replace("https://s.com/a/", "https://s.com/b/")
        retexted = before.replace(">our guide<", ">our full guide<")
        added = before.replace("more text", '<a href="https://s.com/c/">more text</a>')
        for after, ok in ((repointed, False), (retexted, False), (added, True)):
            got, notes = pipeline._run_safety_checks(before, after, 0, "https://s.com/post/", keep_all_links=True)
            self.assertEqual(got, ok, notes)

    def test_operations_that_edit_existing_links_are_blocked(self):
        from models import Operation
        self.assertEqual(pipeline._EDITS_EXISTING, {Operation.URL_REPLACE, Operation.STRING_REPLACE,
                                                    Operation.URL_STRING_REPLACE, Operation.GENERATED_REPLACE,
                                                    Operation.REMOVE_LINK})

    def test_minimax_is_told_to_reword_first_and_leave_links(self):
        from llm_proposer_minimax import build_batch_user_prompt
        from models import Candidate, LinkableNode
        n = LinkableNode(node_id="n1", text="Many people pair medication with structured care.", tag_name="p")
        c = [Candidate(target_post_id=7, title="Intensive Outpatient Program", url="https://s.com/iop/")]
        prompt = build_batch_user_prompt([(n, c)], must_link={"n1"}, reword_first={"n1"}, keep_links=True)
        self.assertIn("SUGGESTED FOR THIS PARAGRAPH", prompt)
        self.assertIn("a link needs GENERATED_INJECTION", prompt)
        import llm_proposer_minimax as mm
        self.assertIn("Never touch, overlap or put an anchor inside an EXISTING LINK", mm.SYSTEM_PROMPT)
        self.assertNotIn("URL_REPLACE", mm.SYSTEM_PROMPT, "the slim prompt only knows how to add links")
        plain = build_batch_user_prompt([(n, c)], must_link={"n1"})
        self.assertNotIn("SUGGESTED FOR THIS PARAGRAPH", plain)          # a "check out our guide on X" paragraph: link X as written
        self.assertNotIn("EXISTING LINKS ARE FIXED", plain)

    def test_validator_has_no_per_paragraph_cap(self):
        self.assertEqual(validator.MAX_LINKS_PER_NODE, 0)


if __name__ == "__main__":
    unittest.main()
