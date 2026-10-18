"""
test_jev_pipeline.py - end-to-end check of the Jev-wired pipeline, offline.

No network, no keys, no cost:
  * WordPress is faked in memory (FakeWP below)
  * Jev runs in mock mode (word overlap stand-in)
  * MiniMax is replaced by a stub that injects a link on a verbatim phrase

What it proves: inventory sync + delta, Jev stage flow, dead-link repair
from Jev's pick, review-flag propagation, validator/patcher/safety checks,
and that a newly published page is picked up by a cached section (the
"don't reuse stale shortlists" rule).

    python3 test_jev_pipeline.py
"""
import os
import sys
import tempfile
import types
import unittest

TMP = tempfile.mkdtemp()
os.environ["JEV_MOCK"] = "1"
os.environ["INVENTORY_DIR"] = TMP
os.environ["JEV_STAGE1_CACHE"] = os.path.join(TMP, "stage1.json")
os.environ["JEV_ANSWER_CACHE"] = os.path.join(TMP, "answers.json")
os.environ["JEV_QUIET"] = "1"
os.environ["LINK_DENSITY"] = "10"   # the test post is tiny; don't let the budget hide behaviour

# ---- stub MiniMax before pipeline imports it ------------------------------
from models import LinkProposal, Operation  # noqa: E402

CALLS = []


def _stub_batch(nodes_and_candidates, all_nodes_in_order=None, return_debug=False):
    CALLS.append(nodes_and_candidates)
    out = []
    for node, cands in nodes_and_candidates:
        c = cands[0]
        words = [w for w in c.title.split() if len(w) > 3 and w.lower() in node.text.lower()]
        if not words:
            continue
        i = node.text.lower().index(words[0].lower())
        anchor = node.text[i:i + len(words[0])]
        out.append(LinkProposal(node_id=node.node_id, operation=Operation.INJECTION,
                                new_anchor_text=anchor, target_post_id=c.target_post_id,
                                reason="stub"))
    return out


stub = types.ModuleType("llm_proposer_minimax")
stub.propose_edits_for_nodes_batch = _stub_batch
sys.modules["llm_proposer_minimax"] = stub

import pipeline  # noqa: E402
import link_health  # noqa: E402
import jev_linker  # noqa: E402
from inventory import Inventory, Page  # noqa: E402

# No real HTTP in tests: only URLs containing "dead" are gone (404).
HTTP_CHECKED = []


def _fake_http_alive(url, timeout_seconds=6.0):
    HTTP_CHECKED.append(url)
    return "dead" not in url


link_health._http_alive = _fake_http_alive

BASE = "https://blog.example.com"


class FakeWP:
    def __init__(self, n_filler=300):
        self.base_url = BASE
        self.posts = {
            1: {"title": "How to run an SEO audit", "content": (
                "<p>Start every SEO audit by crawling the site for broken internal links and "
                "orphan pages, because they waste crawl budget.</p>"
                "<h2>Technical checks</h2>"
                "<p>Review title tags and meta descriptions so each page matches search intent.</p>"
                "<p>Old guides like <a href=\"https://blog.example.com/old-dead-post/\">our schema guide</a> "
                "explain structured data and schema markup.</p>"
                "<p>Jump to the <a href=\"#faq\">FAQ</a> or see <a href=\"/pricing/\">pricing</a> "
                "and <a href=\"https://other-site.com/guide\">this external guide</a>.</p>"
                "<p>Sign up for a free trial today.</p>"
                "<h2>Content checks</h2>"
                "<p>Finally, plan a content refresh for pages that lost rankings.</p>")},
            2: {"title": "Crawl budget explained", "content": ""},
            3: {"title": "Orphan pages and how to fix them", "content": ""},
            4: {"title": "Writing title tags and meta descriptions", "content": ""},
            5: {"title": "Schema markup guide for structured data", "content": ""},
            6: {"title": "Content refresh checklist for lost rankings", "content": ""},
        }
        # filler so the inventory is bigger than one Choice (forces Stage 1)
        for i in range(n_filler):
            self.posts[100 + i] = {"title": f"Unrelated topic number {i} about gardening tools", "content": ""}
        self.pushed = None

    def url(self, pid):
        return f"{BASE}/post-{pid}/"

    def list_inventory(self):
        return [{"id": pid, "link": self.url(pid), "title": {"rendered": p["title"]},
                 "excerpt": {"rendered": ""}, "status": "publish", "modified": ""}
                for pid, p in self.posts.items()]

    def live_permalinks(self):
        return {self.url(pid) for pid in self.posts}

    def list_candidate_pages(self):
        return [{"id": pid, "url": self.url(pid)} for pid in self.posts]

    def fetch_post_html(self, pid):
        return self.posts[pid]["content"]

    def resolve_permalink(self, pid):
        return self.url(pid)

    def post_is_valid_target(self, pid):
        return pid in self.posts

    def push_post_html(self, pid, html):
        self.pushed = (pid, html)


class JevPipelineTest(unittest.TestCase):
    def test_end_to_end(self):
        wp = FakeWP()
        inv = Inventory("example_test")
        res = pipeline.refresh_internal_links(1, wp, dry_run=True, inventory=inv)

        self.assertEqual(res.notes, [], res.notes)
        self.assertIsNotNone(res.jev_stats)
        print("\n".join(res.jev_stats.lines()))
        self.assertGreater(res.jev_stats.calls["stage1"], 0, "Stage 1 should run on a 306-page inventory")

        # headings and the CTA are never considered (unless they hold a dead link)
        considered = set(res.jev_decisions)
        for n in pipeline.parse_post(wp.posts[1]["content"]).nodes:
            if n.tag_name in ("h2", "h3") or "Sign up" in n.text:
                self.assertNotIn(n.node_id, considered, f"{n.tag_name} {n.text!r} should be skipped")

        # term links are deterministic INJECTIONs; MiniMax (if used at all) only sees <=3 pages
        self.assertGreater(res.jev_stats.term_links, 0, "term-first should find links")
        for call in CALLS:
            for node, cands in call:
                self.assertLessEqual(len(cands), 3)

        # dead link was handled deterministically (replaced or removed)
        ops = {e.operation for e in res.applied_edits}
        self.assertTrue(ops & {Operation.URL_REPLACE, Operation.REMOVE_LINK}, ops)
        self.assertTrue(res.safety_check_passed, res.safety_check_notes)
        self.assertIsNone(wp.pushed, "dry run must not write")
        for e in res.applied_edits:
            print(f"  [{e.operation.value}] {e.node_id}: {e.new_anchor_text!r} -> {e.new_href} "
                  f"{'(review)' if e.requires_review else ''}")

        # second run, nothing changed -> section shortlists reused, no new Stage 1 calls
        before = dict(res.jev_stats.calls)
        res2 = pipeline.refresh_internal_links(1, wp, dry_run=True, inventory=inv)
        self.assertEqual(res2.jev_stats.sections_full, 0)
        self.assertGreater(res2.jev_stats.sections_reused, 0)
        self.assertEqual(res2.inventory_delta, "+0 new, ~0 edited, -0 removed")

        # publish a better page -> cached sections re-check just that page
        wp.posts[7] = {"title": "Broken internal links", "content": ""}
        res3 = pipeline.refresh_internal_links(1, wp, dry_run=True, inventory=inv)
        self.assertTrue(res3.inventory_delta.startswith("+1 new"), res3.inventory_delta)
        self.assertEqual(res3.jev_stats.sections_full, 0)
        self.assertGreater(res3.jev_stats.delta_pages_checked, 0, "cached sections re-check new pages")
        picked = {t.page.id for d in res3.jev_decisions.values() for t in d.term_links} | \
                 {d.target.id for d in res3.jev_decisions.values() if d.target}
        print("picks after publishing page 7:", sorted(picked), res3.inventory_delta)
        self.assertIn(7, picked, "the newly published, better page should be picked")

        # remove a page -> it disappears from shortlists and picks
        del wp.posts[7]
        res4 = pipeline.refresh_internal_links(1, wp, dry_run=True, inventory=inv)
        self.assertIn("-1 removed", res4.inventory_delta)
        self.assertNotIn(7, {d.target.id for d in res4.jev_decisions.values() if d.target})
        self.assertNotIn(7, {t.page.id for d in res4.jev_decisions.values() for t in d.term_links})

    def test_small_site_skips_stage1(self):
        wp = FakeWP(n_filler=0)
        res = pipeline.refresh_internal_links(1, wp, dry_run=True, inventory=Inventory("small_test"))
        self.assertEqual(res.jev_stats.calls["stage1"], 0)
        self.assertGreater(res.jev_stats.calls["stage2"], 0)

    def test_jev_failure_changes_nothing(self):
        wp = FakeWP(n_filler=0)
        orig = pipeline.select_targets

        def boom(*a, **k):
            raise RuntimeError("TYPESAFE_API_KEY is not set")
        pipeline.select_targets = boom
        try:
            res = pipeline.refresh_internal_links(1, wp, dry_run=False, inventory=Inventory("fail_test"))
        finally:
            pipeline.select_targets = orig
        self.assertEqual(res.new_html, res.original_html)
        self.assertFalse(res.applied_edits)
        self.assertIsNone(wp.pushed)
        self.assertIn("Jev unavailable", res.notes[0])


    def test_anchors_and_cta_pages_are_not_dead(self):
        HTTP_CHECKED.clear()
        wp = FakeWP(n_filler=0)
        res = pipeline.refresh_internal_links(1, wp, dry_run=True, inventory=Inventory("anchor_test"))
        touched = {e.match_href for e in res.applied_edits if e.match_href}
        self.assertNotIn("#faq", touched)
        self.assertNotIn("/pricing/", touched)
        self.assertNotIn("https://other-site.com/guide", touched)
        self.assertNotIn("#faq", HTTP_CHECKED, "same-page anchors must never be requested")
        self.assertIn("https://blog.example.com/pricing/", HTTP_CHECKED, "non-post pages get a real check")
        self.assertIn("https://blog.example.com/old-dead-post/", touched, "a real 404 is still repaired")


class AssignmentTest(unittest.TestCase):
    def _inv(self, n):
        inv = Inventory("assign_test_%d" % n)
        inv.sync([Page(id=i, url=f"{BASE}/p{i}/", title=f"Page {i}") for i in range(1, n + 1)])
        return inv

    def test_one_page_one_paragraph_best_match_wins(self):
        inv = self._inv(5)
        D = jev_linker.NodeDecision
        decisions = {
            # all three paragraphs love page 1; n2 loves it most
            "n1": D("n1", None, [], 0.3, False, "", {1: 0.80, 2: 0.75}, pick=1, finalists=[1, 2]),
            "n2": D("n2", None, [], 0.3, False, "", {1: 0.95, 3: 0.40}, pick=1, finalists=[1, 3]),
            "n3": D("n3", None, [], 0.3, False, "", {1: 0.85}, pick=1, finalists=[1]),
        }
        jev_linker.assign_targets(decisions, inv)
        self.assertEqual(decisions["n2"].target.id, 1)          # most relevant gets page 1
        self.assertEqual(decisions["n1"].target.id, 2)          # falls back to its next keep page
        self.assertIsNone(decisions["n3"].target)                # nothing else acceptable
        self.assertIn("more relevant paragraphs", decisions["n3"].reason)
        all_pages = [p.id for d in decisions.values() for p in d.targets]
        self.assertEqual(len(all_pages), len(set(all_pages)), "no page offered to two paragraphs")

    def test_review_rule_ignores_choice_spread(self):
        inv = self._inv(3)
        D = jev_linker.NodeDecision
        decisions = {
            "a": D("a", None, [], 0.15, False, "", {1: 0.90}, pick=1, finalists=[1]),   # low conf, clear yes
            "b": D("b", None, [], 0.90, False, "", {2: 0.50}, pick=2, finalists=[2]),   # high conf, borderline
            "c": D("c", None, [], 0.40, False, "", {3: 0.80}, pick=None, finalists=[3]),  # leaned none, weakly
            "d": D("d", None, [], 0.90, False, "", {}, pick=None, finalists=[]),          # firmly none
        }
        jev_linker.assign_targets(decisions, inv)
        self.assertFalse(decisions["a"].requires_review)
        self.assertTrue(decisions["b"].requires_review)
        self.assertTrue(decisions["c"].requires_review)
        self.assertEqual(decisions["c"].target.id, 3)
        self.assertIsNone(decisions["d"].target)




import term_linker  # noqa: E402


class TermTest(unittest.TestCase):
    def _inv(self, titles):
        inv = Inventory("term_test_%d" % len(titles))
        inv.sync([Page(id=i, url=f"{BASE}/{t.lower().replace(' ', '-').replace('?', '')}/", title=t)
                  for i, t in enumerate(titles, start=1)])
        return inv

    def test_title_heads(self):
        h = term_linker._title_head
        self.assertEqual(h("Machine learning vs. AI: What's the difference?"), ["Machine learning", "AI"])
        self.assertIn("RPA", h("What is robotic process automation (RPA)?"))
        self.assertEqual(h("What is an API?"), ["API"])
        self.assertEqual(h("The 8 best AI automation tools in 2026"), ["AI automation tools"])

    def test_spans_are_verbatim_and_prefer_explainers(self):
        inv = self._inv(["What is machine learning?", "What is an API?", "API integration platform",
                         "Machine learning tools for data teams"])
        idx = term_linker.TermIndex(inv)
        node = pipeline.parse_post("<p>Most APIs today feed machine learning models.</p>").nodes[0]
        spans = {sp.text: sp for sp in idx.find_spans(node)}
        self.assertIn("machine learning", spans)
        self.assertIn("APIs", spans)
        self.assertEqual(inv.get(spans["machine learning"].candidates[0]).title, "What is machine learning?")
        for sp in spans.values():
            self.assertEqual(node.text[sp.start:sp.end], sp.text)

    def test_no_partial_words(self):
        inv = self._inv(["What is an agent?"])
        idx = term_linker.TermIndex(inv)
        node = pipeline.parse_post("<p>Good management needs a human agent.</p>").nodes[0]
        for sp in idx.find_spans(node):
            self.assertNotEqual(node.text.find(sp.text), node.text.find("agent") - 3)  # never inside 'management'
            self.assertTrue(node.text[sp.start - 1] == " " if sp.start else True)

    def test_selection_budget_first_mention_and_per_page(self):
        inv = self._inv(["Alpha", "Beta", "Gamma"])
        P = inv.get
        T = term_linker.TermLink
        found = [T("n5", "alpha", 0, P(1), 0.90, 0.5), T("n1", "alpha", 0, P(1), 0.85, 0.5),   # first mention wins
                 T("n2", "beta", 0, P(2), 0.95, 0.5), T("n2", "gamma", 10, P(3), 0.80, 0.5),
                 T("n2", "beta again", 30, P(2), 0.99, 0.5)]
        order = {"n1": 1, "n2": 2, "n5": 5}
        got = term_linker.select_links(found, order, budget=10)
        self.assertEqual([(t.node_id, t.page.id) for t in got], [("n1", 1), ("n2", 2), ("n2", 3)])
        self.assertEqual(len(term_linker.select_links(found, order, budget=1)), 1)


class MiniMaxFilterTest(unittest.TestCase):
    def test_long_anchors_are_rejected_before_validation(self):
        wp = FakeWP(n_filler=0)
        os.environ["JEV_FALLBACK"] = "1"
        long_stub_calls = []

        def long_anchor_batch(nodes_and_candidates, all_nodes_in_order=None, return_debug=False):
            long_stub_calls.append(1)
            n, c = nodes_and_candidates[0]
            return [LinkProposal(node_id=n.node_id, operation=Operation.GENERATED_INJECTION,
                                 existing_plain_text=n.text.split(".")[0][:20], new_anchor_text="x",
                                 generated_text="a very long invented anchor that is a clause",
                                 target_post_id=c[0].target_post_id, reason="stub")]
        orig = pipeline.propose_edits_for_nodes_batch
        pipeline.propose_edits_for_nodes_batch = long_anchor_batch
        try:
            res = pipeline.refresh_internal_links(1, wp, dry_run=True, inventory=Inventory("long_anchor_test"))
        finally:
            pipeline.propose_edits_for_nodes_batch = orig
        if long_stub_calls:
            self.assertTrue(any("max" in r and "words" in r for _, r in res.rejected), res.rejected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
