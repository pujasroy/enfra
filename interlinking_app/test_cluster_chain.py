"""
test_cluster_chain.py - a cluster page keeps getting chances until it's linked: MiniMax rewords
Jev's words; a refused or missing answer is retried with the reason (quick); then the runner-up
paragraph; a very close page with nowhere to go gets a "Related:" line.
    python3 -m unittest test_cluster_chain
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

tl.ABOUT_CHECK = False   # these tests drive MiniMax directly; the "is it about it?" gate has its own test
import test_jev_pipeline as T  # noqa: E402
from inventory import Inventory  # noqa: E402
from jev_client import JevStats  # noqa: E402
from models import LinkProposal, Operation  # noqa: E402

# FakeWP post 1: n0 crawl paragraph, n2 title tags paragraph, n7 "Finally, plan a content refresh ..."
PAGES = {3: ("n0", 0.90), 4: ("n2", 0.85), 5: ("n7", 0.88), 6: ("n7", 0.50)}


class ChainTest(unittest.TestCase):
    def run_post(self, minimax, related=True):
        wp = T.FakeWP(n_filler=0)
        wp.repair_links = False
        wp.allow_related_line = related

        def fake_select(parsed, post_id, inv, site_key, force_node_ids=(), jev=None, site_anchors=None, **kw):
            stats, decisions = JevStats(), {}
            for pid, (nid, fit) in PAGES.items():
                page = inv.get(pid)
                d = decisions.get(nid) or jev_linker.NodeDecision(nid, page, [page], fit, False, "stub",
                                                                  {pid: fit}, pid, [pid], 0, "cluster")
                decisions[nid] = d
                d.cluster_pages.append(page)
                d.cluster_fit[pid] = fit
            decisions["n2"].cluster_phrases[4] = "title tags"
            stats.cluster_backups = {3: ("n7", "content refresh")}
            stats.cluster_targets = []
            return decisions, stats

        calls = []

        def batch(items, **kw):
            calls.append({"nodes": [n.node_id for n, _ in items], **{k: kw.get(k) for k in ("quick", "words", "feedback")}})
            return minimax(len(calls), items, kw)
        saved = (pipeline.select_targets, pipeline.propose_edits_for_nodes_batch, tl.REWORD_CHECK)
        pipeline.select_targets, pipeline.propose_edits_for_nodes_batch, tl.REWORD_CHECK = fake_select, batch, False
        try:
            res = pipeline.refresh_internal_links(1, wp, dry_run=True, inventory=Inventory(f"chain_{id(minimax)}"))
        finally:
            pipeline.select_targets, pipeline.propose_edits_for_nodes_batch, tl.REWORD_CHECK = saved
        return res, calls

    def test_the_chain(self):
        def minimax(round_no, items, kw):
            out = []
            for n, cands in items:
                for c in cands:
                    pid = c.target_post_id
                    if pid == 4 and round_no == 1:      # refused (rewords 8 words, max 6), then fixed
                        out.append(LinkProposal(node_id=n.node_id, operation=Operation.GENERATED_INJECTION,
                                                existing_plain_text="title tags and meta descriptions so each page",
                                                generated_text="title tag guide", new_anchor_text="title tag guide",
                                                target_post_id=pid))
                    elif pid == 4:
                        out.append(LinkProposal(node_id=n.node_id, operation=Operation.INJECTION,
                                                new_anchor_text="title tags", target_post_id=pid))
                    elif pid == 3 and n.node_id == "n7":  # only the runner-up paragraph works for page 3
                        out.append(LinkProposal(node_id=n.node_id, operation=Operation.INJECTION,
                                                new_anchor_text="content refresh", target_post_id=pid))
            return out
        res, calls = self.run_post(minimax)
        html = res.new_html
        self.assertEqual(len(calls), 3, "round 1, a quick retry with feedback, the runner-up paragraph")
        self.assertFalse(calls[0]["quick"])
        self.assertEqual(calls[0]["words"], {"n2": {4: "title tags"}}, "MiniMax is handed Jev's words")
        self.assertTrue(calls[1]["quick"] and calls[2]["quick"])
        self.assertIn("refused", calls[1]["feedback"]["n2"][4], "the retry is told why")
        self.assertIn("left this page out", calls[1]["feedback"]["n0"][3])
        self.assertEqual(calls[2]["nodes"], ["n7"], "then the runner-up paragraph")
        self.assertIn('post-4/">title tags</a>', html)
        self.assertIn('href="https://blog.example.com/post-3/"', html.split("<h2>Content checks</h2>")[1],
                      "page 3 linked in the runner-up paragraph")
        # page 5 (88% related) never found words: a "Related:" line after its paragraph; page 6 (50%) doesn't
        self.assertIn('Related: <a href="https://blog.example.com/post-5/">', html)
        self.assertNotIn("post-6/", html)
        rel = [e for e in res.applied_edits if e.operation == Operation.RELATED_LINE]
        self.assertEqual([(e.node_id, e.requires_review) for e in rel], [("n7", True)])
        self.assertTrue(res.safety_check_passed, res.safety_check_notes)

    def test_a_related_line_carries_only_the_best_fit(self):
        global PAGES
        saved = PAGES
        PAGES = {4: ("n2", 0.70), 5: ("n7", 0.88), 6: ("n7", 0.92)}   # two very close pages in one paragraph
        try:
            res, _ = self.run_post(lambda round_no, items, kw: [])
        finally:
            PAGES = saved
        rel = [e for e in res.applied_edits if e.operation == Operation.RELATED_LINE]
        self.assertEqual([e.new_href for e in rel], ["https://blog.example.com/post-6/"], "only the best Jev fit")
        self.assertNotIn("post-5/", res.new_html)

    def test_inbound_never_falls_back_to_a_related_line(self):
        res, _ = self.run_post(lambda round_no, items, kw: [], related=False)
        self.assertNotIn("Related:", res.new_html)

    def test_first_round_success_costs_one_round(self):
        def minimax(round_no, items, kw):
            return [LinkProposal(node_id=n.node_id, operation=Operation.INJECTION, new_anchor_text=w,
                                 target_post_id=c.target_post_id)
                    for n, cands in items for c in cands
                    for w in [{3: "broken internal links", 4: "title tags", 5: "content refresh",
                               6: "lost rankings"}[c.target_post_id]]]
        res, calls = self.run_post(minimax)
        self.assertEqual(len(calls), 1)
        self.assertNotIn("Related:", res.new_html)


if __name__ == "__main__":
    unittest.main()
