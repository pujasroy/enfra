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
import _paths  # noqa: F401  (finds the shared core/ folder)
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


import llm_proposer_minimax  # noqa: E402
llm_proposer_minimax.propose_edits_for_nodes_batch = _stub_batch   # only the MiniMax call is faked

import pipeline  # noqa: E402
pipeline.propose_edits_for_nodes_batch = _stub_batch                # in case pipeline was imported earlier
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
    # the 70-word fixture already holds 4 links, so the crowding rule would
    # (rightly) call it full; crowding has its own tests (CrowdingTest)
    def setUp(self):
        self._crowd, term_linker.CROWD = term_linker.CROWD, False

    def tearDown(self):
        term_linker.CROWD = self._crowd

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
        # a 6-page shortlist is short enough to go straight to Stage 3
        self.assertEqual(res.jev_stats.calls["stage2"], 0)
        self.assertGreater(res.jev_stats.calls["stage3"], 0)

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
term_linker.ABOUT_CHECK = False   # these tests drive MiniMax directly; the gate has its own test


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

    def test_post_layout(self):
        nodes = pipeline.parse_post("<h1>Title</h1><p>Short.</p><p>This is the opening paragraph of the post.</p>"
                                    "<p>Second intro paragraph with more words here.</p><h2>Body</h2>"
                                    "<p>Body paragraph with plenty of words in it.</p>").nodes
        opening, intro = term_linker.post_layout(nodes)
        texts = {n.node_id: n.text for n in nodes}
        self.assertTrue(texts[opening].startswith("This is the opening"))
        self.assertEqual({texts[i][:6] for i in intro}, {"Short.", "This i", "Second"})

    def test_skip_opening_when_page_has_another_mention(self):
        inv = self._inv(["Alpha", "Beta"])
        P, T = inv.get, term_linker.TermLink
        found = [T("n1", "alpha", 0, P(1), 0.90, 0.5), T("n2", "alpha", 0, P(1), 0.85, 0.5),
                 T("n1", "beta", 10, P(2), 0.90, 0.5)]   # beta only appears in the opening: keep it there
        order = {"n1": 1, "n2": 2, "n5": 5}
        got = term_linker.select_links(found, order, budget=10, opening="n1", intro={"n1", "n2"})
        self.assertEqual(sorted((t.node_id, t.page.id) for t in got), [("n1", 2), ("n2", 1)])

    def test_intro_link_is_added(self):
        inv = self._inv(["Alpha", "Beta"])
        P, T = inv.get, term_linker.TermLink
        # alpha's best spot is in the body; it also appears in the intro (not the opening) -> moved there
        found = [T("n5", "alpha", 0, P(1), 0.95, 0.5), T("n2", "alpha", 0, P(1), 0.80, 0.5),
                 T("n6", "beta", 0, P(2), 0.90, 0.5)]
        order = {"n1": 1, "n2": 2, "n5": 5, "n6": 6}
        got = term_linker.select_links(found, order, budget=10, opening="n1", intro={"n1", "n2"})
        self.assertIn(("n2", 1), [(t.node_id, t.page.id) for t in got])
        self.assertEqual(len({t.page.id for t in got}), len(got))   # still one link per page


class CrowdingTest(unittest.TestCase):
    """A crowded spot pushes the link to the page's next mention, never stacks it."""

    W = " ".join(["word"] * 30)          # 30 words -> room for 1 link per paragraph

    def _nodes(self, html):
        return pipeline.parse_post(html).nodes

    def setUp(self):
        self._wpl = term_linker.WORDS_PER_LINK

    def tearDown(self):
        term_linker.WORDS_PER_LINK = self._wpl

    def test_link_moves_to_next_mention_when_paragraph_is_full(self):
        # with a per-paragraph limit (1 link / 20 words): paragraph 1 already has an
        # external link -> full; "alpha" moves to paragraph 3
        term_linker.WORDS_PER_LINK = 20
        nodes = self._nodes(f'<p>alpha <a href="https://ext.example/">ext</a> {self.W}</p>'
                            f'<p>{self.W}</p><p>alpha again {self.W}</p>')
        inv = TermTest._inv(self, ["Alpha"])
        T = term_linker.TermLink
        found = [T(nodes[0].node_id, "alpha", 0, inv.get(1), 0.9, 0.5),
                 T(nodes[2].node_id, "alpha", 0, inv.get(1), 0.9, 0.5)]
        order = {n.node_id: i for i, n in enumerate(nodes)}
        crowd = term_linker.Crowding(nodes, on=True)
        got = term_linker.select_links(found, order, budget=5, crowd=crowd)
        self.assertEqual([t.node_id for t in got], [nodes[2].node_id])
        self.assertEqual(crowd.skipped, [(nodes[0].node_id, 1)])
        # rule off -> the first mention, as before
        got = term_linker.select_links(found, order, budget=5, crowd=term_linker.Crowding(nodes, on=False))
        self.assertEqual([t.node_id for t in got], [nodes[0].node_id])

    def test_stacking_never_costs_a_link(self):
        # 6 consecutive 30-word paragraphs, one term each, a stretch limit of 2 links per ~90 words:
        # each page has ONE mention, so every link stays - stacked rather than dropped
        nodes = self._nodes("".join(f"<p>term{i} {self.W}</p>" for i in range(6)))
        inv = TermTest._inv(self, [f"Term{i}" for i in range(6)])
        T = term_linker.TermLink
        found = [T(n.node_id, f"term{i}", 0, inv.get(i + 1), 0.9 - i * 0.01, 0.5) for i, n in enumerate(nodes)]
        order = {n.node_id: i for i, n in enumerate(nodes)}
        old = (term_linker.CROWD_SPAN, term_linker.CROWD_MAX)
        term_linker.CROWD_SPAN, term_linker.CROWD_MAX = 90, 2
        try:
            got = term_linker.select_links(found, order, budget=10, crowd=term_linker.Crowding(nodes, on=True))
        finally:
            term_linker.CROWD_SPAN, term_linker.CROWD_MAX = old
        self.assertEqual(len(got), 6)

    def test_stacked_link_moves_to_a_calm_mention(self):
        # paragraphs 0-2 are busy; page 3 is also mentioned in calm paragraph 5 -> it moves there
        nodes = self._nodes("".join(f"<p>term{i} {self.W}</p>" for i in range(6)))
        inv = TermTest._inv(self, [f"Term{i}" for i in range(6)])
        T = term_linker.TermLink
        p = lambda i: nodes[i].node_id
        found = [T(p(0), "term0", 0, inv.get(1), 0.95, 0.5), T(p(1), "term1", 0, inv.get(2), 0.94, 0.5),
                 T(p(2), "term3", 0, inv.get(4), 0.90, 0.5), T(p(5), "term3", 0, inv.get(4), 0.70, 0.5)]
        order = {n.node_id: i for i, n in enumerate(nodes)}
        old = (term_linker.CROWD_SPAN, term_linker.CROWD_MAX)
        term_linker.CROWD_SPAN, term_linker.CROWD_MAX = 90, 2
        try:
            got = term_linker.select_links(found, order, budget=10, crowd=term_linker.Crowding(nodes, on=True))
        finally:
            term_linker.CROWD_SPAN, term_linker.CROWD_MAX = old
        where = {t.page.id: t.node_id for t in got}
        self.assertEqual(len(got), 3)
        self.assertEqual(where[4], p(5))                  # the calm mention, not the busy stretch

    def test_short_list_items_may_each_have_a_link(self):
        nodes = self._nodes("<p>Related reading:</p><ul>" + "".join(
            f"<li>What is topic{i} and how to use it</li>" for i in range(6)) + "</ul>")
        inv = TermTest._inv(self, [f"Topic{i}" for i in range(6)])
        T = term_linker.TermLink
        lis = [n for n in nodes if n.tag_name == "li"]
        found = [T(n.node_id, f"topic{i}", 8, inv.get(i + 1), 0.9, 0.5) for i, n in enumerate(lis)]
        order = {n.node_id: i for i, n in enumerate(nodes)}
        got = term_linker.select_links(found, order, budget=10, crowd=term_linker.Crowding(nodes, on=True))
        self.assertEqual(len(got), 6)


class AnchorQualityTest(unittest.TestCase):
    def test_anchor_rules(self):
        ok = term_linker.anchor_ok
        self.assertFalse(ok("tracking, monitor", 0.9))          # comma inside
        self.assertFalse(ok("AI visibility across", 0.9))       # ends on a small word
        self.assertFalse(ok("both", 0.9))                       # filler only
        self.assertFalse(ok("refresh", 0.60))                   # ordinary one word, unsure fit
        self.assertTrue(ok("refresh", 0.80))                    # ...fine when Jev is sure
        self.assertTrue(ok("CRM", 0.60))                        # acronyms / names: normal bar
        self.assertTrue(ok("OAuth", 0.60))
        self.assertFalse(ok("Decay: How to Fix", 0.9))          # a colon fragment needs Jev's check...
        self.assertTrue(ok("Decay: How to Fix", 0.9, punct_ok=True))   # ...and is fine once Jev reads it as one name
        self.assertTrue(ok("AI visibility", 0.6))

    def test_old_url_of_the_same_post_is_never_a_target(self):
        inv = Inventory("selflink_test")
        inv.sync([Page(id=1, url=f"{BASE}/what-is-geo/", title="What is GEO? 2026 Guide"),
                  Page(id=2, url=f"{BASE}/what-is-geo-and-how-to-evolve/", title="What is GEO? 2026 Guide"),
                  Page(id=3, url=f"{BASE}/geo-vs-seo/", title="GEO vs SEO")])
        self.assertEqual(jev_linker.self_ids(inv, 1), {1, 2})
        idx = term_linker.TermIndex(inv, exclude_ids=jev_linker.self_ids(inv, 1))
        node = pipeline.parse_post("<p>GEO is new. Compare GEO vs SEO.</p>").nodes[0]
        for sp in idx.find_spans(node):
            self.assertNotIn(1, sp.candidates)
            self.assertNotIn(2, sp.candidates)


class PageTypesTest(unittest.TestCase):
    """Any client site: page types come from WordPress types, sitemaps and URLs - no per-site setup."""

    def test_classify(self):
        import page_types as pt
        self.assertEqual(pt.classify("https://enfra.ai/blog/zoho-projects-integration/"), "blog")
        self.assertEqual(pt.classify("https://x.io/blog/geo-vs-seo/"), "blog")
        self.assertEqual(pt.classify("https://x.io/solutions/agencies/"), "solution")
        self.assertEqual(pt.classify("https://x.io/use-cases/reporting/"), "use_case")
        self.assertEqual(pt.classify("https://x.io/integrations/slack/"), "integration")
        self.assertEqual(pt.classify("https://x.io/seo-reporting/", wp_type="use_cases"), "use_case")
        self.assertEqual(pt.classify("https://x.io/seo-reporting/", sitemap="https://x.io/use-case-sitemap.xml"), "use_case")
        for junk in ("https://x.io/privacy-policy/", "https://x.io/blog/category/ai/", "https://x.io/careers/",
                     "https://x.io/login/", "https://x.io/blog/page/3/", "https://x.io/?s=seo"):
            self.assertEqual(pt.classify(junk), "junk", junk)
        self.assertEqual(pt.classify("https://x.io/"), "landing")
        self.assertEqual(pt.classify("https://x.io/about-us/"), "company")

    def test_old_inventory_files_still_load_and_junk_is_kept_out(self):
        import json as _json
        inv = Inventory("ptype_load_test")
        with open(inv.path, "w") as fh:            # a file written before page types existed
            _json.dump({"version": 1, "pages": {"1": {"id": 1, "url": f"{BASE}/a/", "title": "A",
                                                      "meta": "", "modified": ""}}}, fh)
        inv2 = Inventory("ptype_load_test")
        self.assertEqual(inv2.get(1).page_type, "blog")

        class WP:
            def list_inventory(self):
                return [{"id": 1, "link": f"{BASE}/blog/a/", "title": {"rendered": "A"}, "_wp_type": "post"},
                        {"id": 2, "link": f"{BASE}/privacy-policy/", "title": {"rendered": "Privacy"}, "_wp_type": "page"},
                        {"id": 3, "link": f"{BASE}/reporting/", "title": {"rendered": "Reporting"}, "_wp_type": "use_case"}]
        inv2.sync_from_wp(WP())
        self.assertEqual(sorted(inv2.pages), [1, 3])
        self.assertEqual(inv2.get(3).page_type, "use_case")

    def test_wp_client_lists_every_public_type_and_resolves_on_its_route(self):
        import wp_client as wc
        import sitemap_source

        class R:
            def __init__(self, data, status=200):
                self._d, self.status_code, self.headers = data, status, {}
            def json(self):
                return self._d
            def raise_for_status(self):
                if self.status_code >= 400:
                    raise wc.requests.HTTPError(str(self.status_code))
        data = {
            "/types": {"post": {"rest_base": "posts"}, "page": {"rest_base": "pages"},
                       "use_case": {"rest_base": "use-cases"}, "attachment": {"rest_base": "media"}},
            "/posts": [{"id": 1, "link": "https://acme.com/blog/a/", "title": {"rendered": "A"}, "status": "publish"}],
            "/pages": [{"id": 2, "link": "https://acme.com/pricing/", "title": {"rendered": "Pricing"}, "status": "publish"}],
            "/use-cases": [{"id": 3, "link": "https://acme.com/use-cases/r/", "title": {"rendered": "R"}, "status": "publish"}],
            "/pages/2": {"link": "https://acme.com/pricing/", "status": "publish"},
        }
        calls = []

        def fake_get(url, params=None, auth=None, timeout=None, headers=None):
            path = url.split("/wp-json/wp/v2", 1)[1]
            calls.append(path)
            if path == "/media":
                raise AssertionError("attachments must never be listed")
            return R(data.get(path, []), 200 if path in data else 404)
        orig = wc.requests.get
        wc.requests.get = fake_get
        orig_rows = sitemap_source.inventory_rows
        sitemap_source.inventory_rows = lambda sms, site, skip_urls=(), **k: [
            {"id": sitemap_source.stable_id("https://www.acme.com/solutions/agencies/"),
             "link": "https://www.acme.com/solutions/agencies/", "title": {"rendered": "For agencies"},
             "status": "publish", "_sitemap": sms[0], "_source": "sitemap"}]
        try:
            wp = wc.WordPressClient("https://acme.com", extra_sitemaps=["https://www.acme.com/sitemap.xml"])
            rows = wp.list_inventory()
            types = {r["link"]: r.get("_wp_type") for r in rows}
            self.assertEqual(types["https://acme.com/use-cases/r/"], "use_case")
            self.assertEqual(wp.resolve_permalink(2), "https://acme.com/pricing/")
            self.assertIn("/pages/2", calls)                        # looked up on its own route
            sid = sitemap_source.stable_id("https://www.acme.com/solutions/agencies/")
            self.assertEqual(wp.resolve_permalink(sid), "https://www.acme.com/solutions/agencies/")
            self.assertTrue(wp.post_is_valid_target(sid))
            from inventory import page_from_wp
            kinds = {page_from_wp(r).url: page_from_wp(r).page_type for r in rows}
            self.assertEqual(kinds["https://acme.com/pricing/"], "product")
            self.assertEqual(kinds["https://www.acme.com/solutions/agencies/"], "solution")
        finally:
            wc.requests.get = orig
            sitemap_source.inventory_rows = orig_rows

    def test_commercial_cap(self):
        inv = Inventory("commercial_cap_test")
        inv.sync([Page(id=i, url=f"{BASE}/p{i}/", title=f"P{i}", page_type=t)
                  for i, t in enumerate(["integration", "integration", "integration", "blog"], start=1)])
        T = term_linker.TermLink
        found = [T(f"n{i}", f"term{i}", 0, inv.get(i), 0.9, 0.5) for i in range(1, 5)]
        order = {f"n{i}": i for i in range(1, 5)}
        import site_settings
        self.assertIsNone(site_settings.SiteSettings().commercial_max)          # no cap by default
        got = term_linker.select_links(found, order, budget=10,
                                       commercial_max=site_settings.SiteSettings().commercial_max)
        self.assertEqual(sorted(t.page.id for t in got), [1, 2, 3, 4])          # every good page is linked
        got = term_linker.select_links(found, order, budget=10, commercial_max=1)
        self.assertEqual(sorted(t.page.id for t in got), [1, 4])    # only when a client asks for a cap

    def test_switched_off_types_are_never_linked(self):
        import site_settings
        wp = FakeWP(n_filler=0)
        inv = Inventory("types_off_test")
        inv.sync_from_wp(wp)
        inv.pages[5].page_type = "company"                        # "Schema markup guide" -> switched off
        parsed = pipeline.parse_post(wp.posts[1]["content"])
        crowd, term_linker.CROWD = term_linker.CROWD, False
        try:
            dec, _ = jev_linker.select_targets(parsed, 1, inv, "types_off_test",
                                               jev=jev_linker.JevClient(mock=True),
                                               settings=site_settings.SiteSettings())
        finally:
            term_linker.CROWD = crowd
        targets = {t.page.id for d in dec.values() for t in d.term_links} | \
                  {p.id for d in dec.values() for p in d.targets}
        self.assertNotIn(5, targets)
        s = site_settings.SiteSettings(link_types={"company": True}, exclude_urls=["/post-6/"])
        self.assertTrue(s.allowed(inv.get(5)))
        self.assertFalse(s.allowed(inv.get(6)))


class MultiHostAndLanguageTest(unittest.TestCase):
    """A site spread over hosts (blog.x.com + www.x.com) and language folders (/de/)."""

    def test_locale(self):
        import page_types as pt
        self.assertEqual(pt.locale("https://www.hubspot.com/products/crm"), "")
        self.assertEqual(pt.locale("https://www.hubspot.com/de/products/crm"), "de")
        self.assertEqual(pt.locale("https://www.hubspot.com/web-guide/pt-br/x"), "pt-br")
        self.assertEqual(pt.locale("https://zapier.com/apps/ai-tools"), "")

    def test_other_language_pages_are_never_targets(self):
        import site_settings
        wp = FakeWP(n_filler=0)
        inv = Inventory("lang_test")
        inv.sync_from_wp(wp)
        inv.pages[5].url = BASE + "/de/schema-markup/"            # the German version of a target
        parsed = pipeline.parse_post(wp.posts[1]["content"])
        crowd, term_linker.CROWD = term_linker.CROWD, False
        try:
            dec, _ = jev_linker.select_targets(parsed, 1, inv, "lang_test", jev=jev_linker.JevClient(mock=True),
                                               settings=site_settings.SiteSettings())
        finally:
            term_linker.CROWD = crowd
        targets = {t.page.id for d in dec.values() for t in d.term_links} | {p.id for d in dec.values() for p in d.targets}
        self.assertNotIn(5, targets)

    def test_new_link_to_another_host_of_the_site_passes_safety_but_existing_links_stay_locked(self):
        from collections import Counter
        site = "https://blog.acme.com/post/"
        before = '<p>See the CRM and <a href="https://other.com/x">a source</a>.</p>'
        after = ('<p>See the <a href="https://www.acme.com/products/crm">CRM</a> and '
                 '<a href="https://other.com/x">a source</a>.</p>')
        ok, notes = pipeline._run_safety_checks(before, after, 0, site,
                                                added_links=Counter({("https://www.acme.com/products/crm", "CRM"): 1}))
        self.assertTrue(ok, notes)
        tampered = after.replace("https://other.com/x", "https://other.com/y")
        ok, notes = pipeline._run_safety_checks(before, tampered, 0, site,
                                                added_links=Counter({("https://www.acme.com/products/crm", "CRM"): 1}))
        self.assertFalse(ok)                                      # an existing external link changed
        ok, _ = pipeline._run_safety_checks(before, after, 0, site)
        self.assertFalse(ok)                                      # an unexplained new external link


class RoundFourFixesTest(unittest.TestCase):
    def test_stage1_runs_on_small_sites_above_the_minimum(self):
        wp = FakeWP(n_filler=60)                       # 66 pages: above 40, below 254
        if os.path.exists(jev_linker.STAGE1_CACHE_PATH):
            os.remove(jev_linker.STAGE1_CACHE_PATH)    # an earlier test's shortlist would be "reused"
        res = pipeline.refresh_internal_links(1, wp, dry_run=True, inventory=Inventory("stage1_small_test"))
        self.assertGreater(res.jev_stats.calls["stage1"], 0)
        for sl in res.jev_stats.shortlists.values():
            self.assertLessEqual(len(sl), jev_linker.STAGE1_TARGET)      # a short shortlist, not all 66

    def test_same_title_pages_count_as_one(self):
        inv = Inventory("dup_title_test")
        inv.sync([Page(id=1, url=f"{BASE}/post/", title="The post"),
                  Page(id=2, url=f"{BASE}/frase-launches-ai-visibility/", title="Master AI Search Tracking"),
                  Page(id=3, url=f"{BASE}/ai-search-tracking/", title="Master AI Search Tracking"),
                  Page(id=4, url=f"{BASE}/other/", title="Other page")])
        self.assertEqual(jev_linker.duplicate_ids(inv, exclude={1}), {2})        # slug matches the title
        anchors = {"AI tracking": {f"{BASE}/frase-launches-ai-visibility/": 3}}
        self.assertEqual(jev_linker.duplicate_ids(inv, exclude={1}, site_anchors=anchors), {3})  # the site links it

    def test_anchor_never_starts_with_a_joining_word(self):
        ok = term_linker.anchor_ok
        self.assertFalse(ok("for content optimization", 0.9))
        self.assertFalse(ok("to build backlinks", 0.9))
        self.assertTrue(ok("The GEO Strategy Workbook", 0.9))
        self.assertTrue(ok("this page speed study", 0.9))

    def test_cta_buttons_never_enter_an_answer_key(self):
        import make_test_case as m
        from bs4 import BeautifulSoup
        html = ('<div><p>Want better answers? Frase finds the questions people ask and helps you structure '
                'content for citations. <a href="/pricing">Start your free trial →</a></p>'
                '<p>Read our <a href="/pricing">pricing page</a> for plan details and limits.</p></div>')
        out, gold = m.strip_internal_links(html, "https://x.io/blog/p/", {m.norm("https://x.io/pricing"): "https://x.io/pricing"})
        self.assertEqual([g["anchor_text"] for g in gold], ["pricing page"])
        self.assertIn("Start your free trial", str(BeautifulSoup(out, "html.parser").find("a")))


class VariantAndAnchorTest(unittest.TestCase):
    def test_reordered_and_inflected_terms_match(self):
        inv = Inventory("variant_test")
        inv.sync([Page(id=1, url=f"{BASE}/workflow-automation/", title="Workflow automation: what it is"),
                  Page(id=2, url=f"{BASE}/gardening/", title="Gardening tips")])
        idx = term_linker.TermIndex(inv)
        node = pipeline.parse_post("<p>Teams rely on automated workflows every day.</p>").nodes[0]
        spans = idx.find_spans(node)
        self.assertTrue(any(sp.text == "automated workflows" and 1 in sp.candidates for sp in spans),
                        [(sp.text, sp.candidates) for sp in spans])

    def test_anchor_extends_to_head_noun(self):
        ext = term_linker.extend_to_head_noun
        text = "Many RPA tools exist, and RPA is old."
        self.assertEqual(ext(text, text.find("RPA"), "RPA"), "RPA tools")
        text2 = "RPA is old, but RPA tools are new."
        self.assertEqual(ext(text2, text2.find("RPA"), "RPA"), "RPA")   # not followed by a head noun
        text3 = "We like MCP servers."
        self.assertEqual(ext(text3, text3.find("MCP"), "MCP"), "MCP servers")


class ArticleBodyTest(unittest.TestCase):
    def test_picks_rich_text_not_cta_or_related(self):
        import make_test_case as m
        from bs4 import BeautifulSoup
        html = ("<main><div class='w-richtext'><p>" + "Real text. " * 40 + "<a href='/blog/b'>x</a></p></div>"
                "<div class='blog-cta'><p>" + "cta " * 20 + "</p></div>"
                "<div class='related-posts'><a href='/blog/c'>r</a></div></main>")
        b = m.article_body(BeautifulSoup(html, "html.parser"))
        self.assertEqual([a["href"] for a in b.find_all("a")], ["/blog/b"])

    def test_leftover_underline_is_removed(self):
        import make_test_case as m
        html, gold = m.strip_internal_links('<p>See <a href="/p/"><u>data analysis</u></a>.</p><style>.x{}</style>',
                                            "https://s.com/post/", {"https://s.com/p": "https://s.com/p/"})
        self.assertEqual(html, "<p>See data analysis.</p><style>.x{}</style>")   # site CSS kept, <u> gone
        self.assertEqual(gold[0]["anchor_text"], "data analysis")


class ExternalLinksUntouchedTest(unittest.TestCase):
    POST = ('<p>Read the <a href="https://other-site.com/dead-guide">original study</a> and '
            '<a href="mailto:hi@example.com">email us</a> about crawl budget and orphan pages.</p>'
            '<p>See <a href="#faq">the FAQ</a> on <a href="https://blog.example.com/old-dead-post/">schema</a>.</p>')

    def _wp(self):
        wp = FakeWP(n_filler=0)
        wp.posts[1]["content"] = self.POST
        return wp

    def test_dead_external_link_is_never_checked_or_changed(self):
        HTTP_CHECKED.clear()
        res = pipeline.refresh_internal_links(1, self._wp(), dry_run=True, inventory=Inventory("ext_test"))
        self.assertNotIn("https://other-site.com/dead-guide", HTTP_CHECKED, "external links aren't even requested")
        for e in res.applied_edits:
            self.assertNotIn(e.match_href, ("https://other-site.com/dead-guide", "mailto:hi@example.com", "#faq"))
        self.assertIn('<a href="https://other-site.com/dead-guide">original study</a>', res.new_html)
        self.assertIn('<a href="mailto:hi@example.com">email us</a>', res.new_html)
        self.assertIn('<a href="#faq">the FAQ</a>', res.new_html)
        self.assertTrue(res.safety_check_passed, res.safety_check_notes)
        # the dead INTERNAL link is still repaired
        self.assertIn("https://blog.example.com/old-dead-post/", {e.match_href for e in res.applied_edits})

    def test_proposal_editing_an_external_link_is_refused(self):
        def evil_batch(nodes_and_candidates, all_nodes_in_order=None, return_debug=False):
            out = []
            for n, c in nodes_and_candidates:
                out.append(LinkProposal(node_id=n.node_id, operation=Operation.URL_REPLACE,
                                        existing_anchor_text="original study",
                                        existing_href="https://other-site.com/dead-guide",
                                        new_anchor_text="original study", target_post_id=c[0].target_post_id))
            return out
        orig_batch, orig_fb = pipeline.propose_edits_for_nodes_batch, jev_linker.FALLBACK_MIN
        pipeline.propose_edits_for_nodes_batch, jev_linker.FALLBACK_MIN = evil_batch, 0.0
        try:
            res = pipeline.refresh_internal_links(1, self._wp(), dry_run=True, inventory=Inventory("ext_test2"))
        finally:
            pipeline.propose_edits_for_nodes_batch, jev_linker.FALLBACK_MIN = orig_batch, orig_fb
        self.assertIn('<a href="https://other-site.com/dead-guide">original study</a>', res.new_html)
        for p, why in res.rejected:
            if p.existing_href == "https://other-site.com/dead-guide":
                self.assertIn("never modified", why)

    def test_safety_check_blocks_any_external_change(self):
        site = "https://blog.example.com/post-1/"
        before = '<p><a href="https://x.com/a">study</a> and <a href="/post-2/">crawl</a></p>'
        ok, _ = pipeline._run_safety_checks(before, before.replace('href="/post-2/"', 'href="/post-3/"'), 0, site)
        self.assertTrue(ok, "re-pointing an internal link is allowed")
        for tampered in (before.replace("https://x.com/a", "https://x.com/b"),           # re-pointed
                         before.replace(">study<", ">a study<"),                          # re-worded
                         '<p>study and <a href="/post-2/">crawl</a></p>'):                # removed
            ok, notes = pipeline._run_safety_checks(before, tampered, 1, site)
            self.assertFalse(ok, tampered)
            self.assertTrue(any("EXTERNAL" in n for n in notes))


class RewordingTest(unittest.TestCase):
    """MiniMax may reword a short loose phrase into an anchor that names the page - always for review."""

    PHRASE = "pages that lost rankings"              # real text in FakeWP post 1's last paragraph

    def setUp(self):                                 # these tests are about the rules; Jev's check has its own
        old = term_linker.REWORD_CHECK
        term_linker.REWORD_CHECK = False
        self.addCleanup(setattr, term_linker, "REWORD_CHECK", old)

    def _run(self, existing, generated):
        wp = FakeWP(n_filler=0)
        inv = Inventory("reword_test_%s" % len(existing))
        node = next(n for n in pipeline.parse_post(wp.posts[1]["content"]).nodes if self.PHRASE in n.text)

        def fake_select(parsed, post_id, inv, site_key, force_node_ids=(), jev=None, site_anchors=None, **kw):
            page = inv.get(6)
            d = jev_linker.NodeDecision(node.node_id, page, [page], 0.95, False, "stub", {6: 0.95}, 6, [6])
            return {node.node_id: d}, jev_linker.JevStats()

        def batch(nodes_and_candidates, all_nodes_in_order=None, return_debug=False):
            n, c = nodes_and_candidates[0]
            return [LinkProposal(node_id=n.node_id, operation=Operation.GENERATED_INJECTION,
                                 existing_plain_text=existing, new_anchor_text=generated,
                                 generated_text=generated, target_post_id=c[0].target_post_id,
                                 reason="stub rewording")]
        saved = (pipeline.select_targets, pipeline.propose_edits_for_nodes_batch)
        pipeline.select_targets, pipeline.propose_edits_for_nodes_batch = fake_select, batch
        try:
            return pipeline.refresh_internal_links(1, wp, dry_run=True, inventory=inv)
        finally:
            pipeline.select_targets, pipeline.propose_edits_for_nodes_batch = saved

    def test_short_rewording_is_applied_and_needs_review(self):
        res = self._run(self.PHRASE, "decaying content pages")
        gen = [e for e in res.applied_edits if e.operation == Operation.GENERATED_INJECTION]
        self.assertEqual(len(gen), 1, res.rejected)
        self.assertTrue(res.requires_review)                  # never auto-published
        self.assertIn("decaying content pages</a>", res.new_html)
        self.assertNotIn(self.PHRASE, res.new_html)
        self.assertTrue(res.safety_check_passed, res.safety_check_notes)

    def test_rewording_a_whole_sentence_is_rejected(self):
        res = self._run("Finally, plan a content refresh for pages that lost rankings", "content refresh")
        self.assertFalse([e for e in res.applied_edits if e.operation == Operation.GENERATED_INJECTION])
        self.assertTrue(any("Rewording would replace" in r for _, r in res.rejected), res.rejected)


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
