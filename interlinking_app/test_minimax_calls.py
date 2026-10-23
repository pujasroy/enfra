"""
test_minimax_calls.py - how MiniMax is called: streamed, one paragraph per request in parallel (a
failure costs only that paragraph), a short two-operation prompt, and Jev checking every rewording.
    python3 -m unittest test_minimax_calls
"""
import json
import os
import tempfile
import unittest
from types import SimpleNamespace as NS

os.environ["ENGINE_DATA"] = tempfile.mkdtemp()
os.environ["JEV_MOCK"] = "1"
os.environ.setdefault("LINK_DENSITY", "10")
os.environ.setdefault("MINIMAX_API_KEY", "test")
import _paths  # noqa: E402,F401
import llm_proposer_minimax as mm  # noqa: E402
REAL = mm.propose_edits_for_nodes_batch     # test_jev_pipeline swaps in a stub when it's imported
import pipeline  # noqa: E402
import term_linker as tl  # noqa: E402
import test_jev_pipeline as T  # noqa: E402
from inventory import Inventory  # noqa: E402
from jev_client import JevStats  # noqa: E402
from models import Candidate, LinkableNode, LinkProposal, Operation  # noqa: E402


def chunk(content=None, reasoning=None, finish=None):
    return NS(choices=[NS(finish_reason=finish, delta=NS(content=content, reasoning_content=reasoning))])


class StreamClient:
    """Streams a thought, then the JSON answer for whichever node the prompt is about.
    Paragraphs whose text contains 'BROKEN' raise."""
    def __init__(self):
        self.calls = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        user = kw["messages"][1]["content"]
        self.calls.append(kw)
        assert kw["stream"] is True
        if "BROKEN" in user:
            raise RuntimeError("boom")
        nid = user.split("--- NODE ")[1].split(" ---")[0]
        ans = {"proposals": [{"node_id": nid, "operation": "INJECTION", "new_anchor_text": "content decay",
                              "target_post_id": 7}]}
        text = json.dumps(ans)
        return iter([chunk(reasoning="thinking..."), chunk(content=text[:20]), chunk(content=text[20:], finish="stop")])


class CallTest(unittest.TestCase):
    def setUp(self):
        self.client = StreamClient()
        old = mm._client
        mm._client = self.client
        self.addCleanup(setattr, mm, "_client", old)
        mm._cache = {}

    def items(self, texts):
        c = [Candidate(target_post_id=7, title="Content decay guide", url="https://s.com/decay/")]
        return [(LinkableNode(node_id=f"n{i}", text=t, tag_name="p"), c) for i, t in enumerate(texts)]

    def test_one_streamed_request_per_paragraph(self):
        got = REAL(self.items(["Content decay hurts old posts.",
                                                           "Watch for content decay every quarter."]))
        self.assertEqual(sorted(p.node_id for p in got), ["n0", "n1"])
        self.assertEqual(len(self.client.calls), 2, "one request per paragraph")
        self.assertTrue(all("--- NODE n0" not in c["messages"][1]["content"] or "--- NODE n1" not in
                            c["messages"][1]["content"] for c in self.client.calls))

    def test_a_failure_costs_only_that_paragraph(self):
        got = REAL(self.items(["Content decay hurts old posts.",
                                                           "BROKEN paragraph about content decay."]))
        self.assertEqual([p.node_id for p in got], ["n0"])
        self.assertEqual(got.failed, ["n1"])

    def test_nothing_back_at_all_raises(self):
        with self.assertRaises(Exception):
            REAL(self.items(["BROKEN one.", "BROKEN two."]))

    def test_slim_prompt_only_adds_links(self):
        self.assertIn("Two operations, nothing else", mm.SYSTEM_PROMPT)
        for op in ("URL_REPLACE", "STRING_REPLACE", "GENERATED_REPLACE", "REMOVE_LINK"):
            self.assertNotIn(op, mm.SYSTEM_PROMPT)


class RewordCheckTest(unittest.TestCase):
    PHRASE = "pages that lost rankings"

    def _run(self, score):
        import jev_linker
        wp = T.FakeWP(n_filler=0)
        node = next(n for n in pipeline.parse_post(wp.posts[1]["content"]).nodes if self.PHRASE in n.text)

        def fake_select(parsed, post_id, inv, site_key, force_node_ids=(), jev=None, site_anchors=None, **kw):
            page = inv.get(6)
            d = jev_linker.NodeDecision(node.node_id, page, [page], 0.95, False, "stub", {6: 0.95}, 6, [6])
            return {node.node_id: d}, JevStats()

        def stub(items, **kw):
            out = []
            for n, c in items:
                if self.PHRASE in n.text:
                    out.append(LinkProposal(node_id=n.node_id, operation=Operation.GENERATED_INJECTION,
                                            existing_plain_text=self.PHRASE, generated_text="decaying content pages",
                                            new_anchor_text="decaying content pages",
                                            target_post_id=c[0].target_post_id, reason="stub"))
                    out.append(LinkProposal(node_id=n.node_id, operation=Operation.URL_REPLACE,
                                            existing_anchor_text="x", existing_href="https://blog.example.com/x/",
                                            new_anchor_text="x", target_post_id=c[0].target_post_id))
            return out
        saved = (pipeline.propose_edits_for_nodes_batch, tl.judge_rewordings, pipeline.select_targets)
        seen = []

        def judge(jev, items, stage="anchors"):
            seen.extend(items)
            return [score] * len(items)
        pipeline.propose_edits_for_nodes_batch, tl.judge_rewordings, pipeline.select_targets = stub, judge, fake_select
        try:
            res = pipeline.refresh_internal_links(1, wp, dry_run=True, inventory=Inventory(f"reword_{score}"))
        finally:
            pipeline.propose_edits_for_nodes_batch, tl.judge_rewordings, pipeline.select_targets = saved
        return res, seen

    def test_jev_keeps_a_good_rewording(self):
        res, seen = self._run(0.9)
        self.assertEqual(seen[0][1:3], (self.PHRASE, "decaying content pages"))
        self.assertIn(">decaying content pages</a>", res.new_html)
        self.assertTrue(any("MiniMax may only add a link" in r for _, r in res.rejected))

    def test_jev_drops_a_bad_rewording(self):
        res, seen = self._run(0.2)
        self.assertNotIn("decaying content pages", res.new_html)
        self.assertTrue(any(r.startswith("Jev: rewording") for _, r in res.rejected))

    def test_question_shape(self):
        class J:
            stats = JevStats()

            def ask(self, stage, state, spec):
                self.spec = spec
                return {k: {"noul": 0.8} for k in spec}
        j = J()
        page = NS(title="Content decay guide", page_type="blog", outline="Sections: What is content decay?")
        got = tl.judge_rewordings(j, [("Old pages losing traction need work.", "pages losing traction",
                                       "decaying content pages", page)])
        self.assertEqual(got, [0.8])
        ins = j.spec["q0"]["instructions"]
        self.assertEqual((ins["original"], ins["reworded"]), ("pages losing traction", "decaying content pages"))
        self.assertIn("outline", ins["page"])


if __name__ == "__main__":
    unittest.main()
