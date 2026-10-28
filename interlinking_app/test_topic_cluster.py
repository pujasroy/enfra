"""
test_topic_cluster.py - offline tests for keeping the map current and for hub-and-spoke links.
===============================================================================================
  topic_maps.place_pages        a new page joins an existing subtopic; a page nothing fits
                                gets a new subtopic, and older pages on that subject join it
  cluster_linker.plan_cluster   which cluster pages the post links, and how: an existing
                                link counts, a phrase Jev scored is enough, otherwise Jev
                                picks a paragraph for MiniMax
  llm_proposer_minimax          the MUST LINK line MiniMax gets for cluster paragraphs
A scripted fake Jev (word overlap) - no Jev, no MiniMax, no network, no cost.

    python3 -m unittest test_topic_cluster
"""
import _paths  # noqa: F401  (finds the shared core/ folder)
import os
import re
import sys
import tempfile
import unittest

TMP = tempfile.mkdtemp()
os.environ["JEV_MOCK"] = "1"
os.environ.setdefault("INVENTORY_DIR", TMP)
os.environ.setdefault("JEV_ANSWER_CACHE", os.path.join(TMP, "answers.json"))
os.environ.setdefault("JEV_STAGE1_CACHE", os.path.join(TMP, "stage1.json"))
os.environ.setdefault("JEV_QUIET", "1")
os.environ.setdefault("LINK_DENSITY", "10")
os.environ["MAPS_DIR"] = os.path.join(TMP, "maps")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cluster_linker as cl         # noqa: E402
import jev_linker as jl             # noqa: E402
import term_linker as tl            # noqa: E402

tl.ABOUT_CHECK = False   # these tests drive MiniMax directly; the "is it about it?" gate has its own test
import topic_engine as tg           # noqa: E402
import topic_maps as tm             # noqa: E402
from inventory import Page          # noqa: E402
from llm_proposer_minimax import build_batch_user_prompt  # noqa: E402
from models import Candidate, ExistingLink, LinkableNode  # noqa: E402

_W = re.compile(r"[a-z]+")
_STOP = set("the a an of to for and or in on with how what is are your you this that it by from".split())


def words(s):
    return {w for w in _W.findall(str(s).lower()) if w not in _STOP and len(w) > 2}


def text_of(obj):
    return " ".join(text_of(v) for v in obj.values()) if isinstance(obj, dict) else str(obj)


class FakeJev:
    """Choice: the option sharing most words with the question's subject; Noul: 0.9 if 2+ shared words."""

    def __init__(self, related=None):
        self.stats = jl.JevStats()
        self.related = related or {}      # page title -> Noul answer, for the "closely related" question

    def ask(self, stage, state, spec):
        out = {}
        for k, q in spec.items():
            ins = q["instructions"]
            subject = ins.get("page", ins) if isinstance(ins, dict) else ins
            if q["type"] == "noul" and isinstance(subject, dict) and subject.get("title") in self.related:
                out[k] = {"noul": self.related[subject["title"]]}
                continue
            sw = words(text_of(subject)) | (words(text_of(state.get("subtopic", ""))) if q["type"] == "noul" else set())
            if q["type"] == "noul":
                need = words(text_of(state.get("subtopic", {}).get("name", ""))) if "subtopic" in state else set()
                pw = words(text_of(subject))
                ok = (need <= pw) if need else len(sw) >= 2
                out[k] = {"noul": 0.9 if ok else 0.1}
                continue
            best, top = "none", 0
            for c, desc in q["criteria"].items():
                if c == "none":
                    continue
                n = len(words(desc) & words(text_of(subject)))
                if n > top:
                    best, top = c, n
            if best == "none" and "none" not in q["criteria"]:
                best = next(iter(q["criteria"]))
            probs = {c: (0.9 if c == best else 0.01) for c in q["criteria"]}
            out[k] = {"choice": best, "probabilities": probs, "confidence": probs[best]}
        return out


def base_map():
    return {"host": "example.com", "broad": ["Content marketing", "SEO"],
            "topics": [{"name": "Content refresh", "broad": 0, "about": "updating old posts", "not_for": ""},
                       {"name": "Keyword research", "broad": 1, "about": "finding keywords", "not_for": ""}],
            "pages": [["Content refresh guide", "https://example.com/blog/content-refresh/", "", [0], [0]],
                      ["How to refresh old posts", "https://example.com/blog/refresh-old-posts/", "", [0], [0]],
                      ["Keyword research basics", "https://example.com/blog/keyword-research/", "", [1], [1]],
                      ["Podcast marketing tips", "https://example.com/blog/podcast-tips/", "", [0], []]],
            "roles": ["intro", "howto", "intro", ""]}


class PlacePagesTest(unittest.TestCase):
    def test_new_page_joins_an_existing_subtopic(self):
        m = base_map()
        r = tm.place_pages("example.com", m, [{"url": "https://example.com/blog/refresh-checklist/",
                                               "title": "Content refresh checklist", "meta": "", "type": "blog"}],
                           FakeJev())
        self.assertEqual((r["placed"], r["new_subtopics"]), (1, []))
        row = m["pages"][-1]
        self.assertEqual((row[3], row[4]), ([0], [0]), "Content marketing > Content refresh")
        self.assertEqual(len(m["roles"]), len(m["pages"]), "a role slot for the new row")
        self.assertTrue(os.path.exists(os.path.join(tm._dir("example.com"), "map.json")), "saved")

    def test_page_nothing_fits_gets_a_new_subtopic_and_old_pages_join_it(self):
        m = base_map()
        r = tm.place_pages("example.com", m, [{"url": "https://example.com/blog/podcast-marketing/",
                                               "title": "Podcast marketing", "meta": "", "type": "blog"}],
                           FakeJev())
        self.assertEqual(len(r["new_subtopics"]), 1)
        si = len(m["topics"]) - 1
        self.assertIn(si, m["pages"][-1][4], "the new page is in the new subtopic")
        self.assertIn(si, m["pages"][3][4], "the older podcast page joined it (Jev re-check)")
        self.assertNotIn(si, m["pages"][2][4], "the keyword page did not")
        self.assertEqual(m["updates"][-1]["new_subtopics"], r["new_subtopics"])


# ---------------------------------------------------------------- cluster step
B = "https://example.com/blog"
TITLES = {1: "Content refresh guide", 2: "How to refresh old posts", 3: "Content refresh checklist",
          4: "Content decay explained", 5: "Keyword research basics", 10: "Updating your blog: a case study"}


class Inv:
    def __init__(self):
        self.pages = {i: Page(i, f"{B}/p{i}/", t) for i, t in TITLES.items()}

    def get(self, pid):
        return self.pages.get(pid)


def cluster_map():
    rows, roles = [], []
    for i, t in TITLES.items():
        subs = [1] if i == 5 else [0]
        rows.append([t, f"{B}/p{i}/", "", [0], subs])
        roles.append({1: "intro", 5: "intro"}.get(i, "howto"))
    return {"host": "example.com", "broad": ["Content"],
            "topics": [{"name": "Content refresh", "broad": 0, "about": "", "not_for": ""},
                       {"name": "Keyword research", "broad": 0, "about": "", "not_for": ""}],
            "pages": rows, "roles": roles}


def node(nid, text, tag="p", links=()):
    return LinkableNode(node_id=nid, text=text, tag_name=tag,
                        existing_links=[ExistingLink(node_id=nid, anchor_text=a, href=h) for a, h in links])


class ClusterTest(unittest.TestCase):
    def setUp(self):
        self.inv = Inv()
        self.st = tg.SiteTopics(cluster_map(), self.inv)
        self.nodes = [
            node("n0", "We updated forty old articles last quarter and traffic recovered within weeks."),
            node("n1", "Start with the posts that lost the most clicks, then rewrite their intros and titles."),
            node("n2", "A content refresh is not a rewrite: keep what still ranks and fix what decayed.",
                 links=[("old posts", f"{B}/p2/")]),
            node("n3", "Use a checklist so every refreshed post gets the same steps, from links to images."),
        ]
        self.order = {n.node_id: i for i, n in enumerate(self.nodes)}

    def plan(self, jev, trace=None, post_id=10):
        return cl.plan_cluster(jev, self.st, self.inv, post_id, TITLES[post_id], self.nodes, self.nodes, [],
                               trace or {}, self.order, tl.Crowding(self.nodes), blocked=set(), busy_nodes=set(),
                               opening="n0")

    def nocap(self):
        """The test post is tiny (~60 words); a real one gets 1 cluster link per 50 words."""
        old = cl.WORDS_PER_LINK
        cl.WORDS_PER_LINK = 1
        self.addCleanup(setattr, cl, "WORDS_PER_LINK", old)

    def test_spoke_aims_for_every_subtopic_page(self):
        self.nocap()
        jev = FakeJev({"Content refresh guide": 0.8, "How to refresh old posts": 0.9,
                       "Content refresh checklist": 0.85, "Content decay explained": 0.3,
                       "Keyword research basics": 0.3})
        # the hub's phrase was scored 0.45 in the term step - below TERM_KEEP, enough for a cluster page
        trace = {"n2": [{"term": "content refresh", "start": 2, "end": 17, "candidates": [1], "fit": {1: 0.45}}]}
        p = self.plan(jev, trace)
        got = {t.page.id: (t.kind, t.status) for t in p.targets}
        self.assertEqual(got[1], ("hub", "term"), "hub linked on the phrase Jev already scored")
        self.assertEqual(got[2], ("spoke", "already linked"), "an existing link counts")
        self.assertEqual(got[3][0], "spoke")
        self.assertIn(got[3][1], ("term", "minimax"), "no phrase: Jev picks the paragraph and the words")
        self.assertIn(4, got, "a loosely related page of the SAME subtopic is still aimed for")
        self.assertNotIn(5, got, "another subtopic, not closely related: left out")
        self.assertIn(("n2", "content refresh", 1), [(t.node_id, t.anchor, t.page.id) for t in p.term_links])

    def test_closely_related_broad_topic_page_is_aimed_for(self):
        self.nocap()
        jev = FakeJev({"Keyword research basics": 0.75, "Content decay explained": 0.3})
        p = self.plan(jev)
        got = {t.page.id: t.kind for t in p.targets}
        self.assertEqual(got.get(5), "broad")
        order = [t.page.id for t in p.targets]
        self.assertEqual(order[-1], 5, "after every subtopic page")

    def test_huge_cluster_is_capped_closest_first(self):
        # default cap: this ~60-word post gets the minimum of 3 cluster links
        jev = FakeJev({"Content refresh guide": 0.8, "How to refresh old posts": 0.5,
                       "Content refresh checklist": 0.85, "Content decay explained": 0.3})
        p = self.plan(jev)
        self.assertEqual([t.page.id for t in p.targets], [1, 2, 3],
                         "the hub, the page already linked, then the closest")
        why = {r["page"].id: r["why"] for r in p.rated}
        self.assertIn("beyond the 3 cluster links", why[4])

    def test_several_cluster_pages_may_share_a_paragraph(self):
        self.nocap()
        self.nodes = self.nodes[:3] + [node("n3", "Use a checklist so every refreshed post gets the same steps, "
                                                  "and watch for content decay as pages age.")]
        jev = FakeJev({"Content refresh guide": 0.8, "Content refresh checklist": 0.85,
                       "Content decay explained": 0.7, "Keyword research basics": 0.2})
        saved = cl._pick_paragraphs
        cl._pick_paragraphs = lambda jev, st, targets, options: {t.page.id: "n3" for t in targets}
        try:
            p = self.plan(jev)
        finally:
            cl._pick_paragraphs = saved
        in_n3 = sorted([pg.id for n, pg, _ in p.minimax if n == "n3"] + [t.page.id for t in p.term_links if t.node_id == "n3"])
        self.assertEqual(in_n3, [1, 3, 4], "every page Jev placed there is linked there (directly or via MiniMax)")

    def _place(self, phrase_fit, ranked=("n3", "n1")):
        """Page 3 (the checklist page) has no phrase in the post; Jev places it with set answers."""
        self.nocap()
        jev = FakeJev({"Content refresh guide": 0.2, "How to refresh old posts": 0.2,
                       "Content refresh checklist": 0.85, "Content decay explained": 0.2, "Keyword research basics": 0.1})
        saved = (cl._pick_paragraphs, cl._pick_phrases, cl._rate_phrases)
        cl._pick_paragraphs = lambda jev, st, targets, options: {t.page.id: list(ranked) for t in targets if t.page.id == 3}
        cl._pick_phrases = lambda jev, st, items: {(n.node_id, pg.id): (n.text.find("checklist"), "checklist")
                                                   for pg, n, _ in items if "checklist" in n.text}
        cl._rate_phrases = lambda jev, st, items: [phrase_fit] * len(items)
        self.nodes[1] = node("n1", "Start with the posts that lost the most clicks, then work down a checklist.")
        try:
            return self.plan(jev)
        finally:
            cl._pick_paragraphs, cl._pick_phrases, cl._rate_phrases = saved

    def test_good_words_are_linked_directly_without_minimax(self):
        p = self._place(0.8)
        self.assertIn(("n3", "checklist", 3), [(t.node_id, t.anchor, t.page.id) for t in p.term_links])
        self.assertNotIn(3, [pg.id for _, pg, _ in p.minimax])

    def test_weak_words_go_to_minimax_with_jevs_phrase_and_a_runner_up(self):
        p = self._place(0.3)
        self.assertIn(("n3", 3), [(n, pg.id) for n, pg, _ in p.minimax])
        self.assertEqual(p.phrases[("n3", 3)], "checklist")
        self.assertEqual(p.backups[3], ("n1", "checklist"))

    def test_phrase_options_stay_inside_a_sentence_and_off_links(self):
        text = "Use a checklist, then run the same steps on every post."
        opts = [ph for _, ph in cl.phrase_options(text, [(text.find("every post"), text.find("every post") + 10)])]
        self.assertIn("run the same steps", opts)
        self.assertFalse(any("," in o for o in opts))
        self.assertFalse(any("every post" in o for o in opts))

    def test_hub_links_its_spokes_and_not_itself(self):
        self.nocap()
        jev = FakeJev({"How to refresh old posts": 0.9, "Content refresh checklist": 0.85,
                       "Content decay explained": 0.7, "Updating your blog: a case study": 0.65,
                       "Keyword research basics": 0.2})
        p = self.plan(jev, post_id=1)
        kinds = {t.page.id: t.kind for t in p.targets}
        self.assertNotIn(1, kinds)
        self.assertEqual(set(kinds.values()), {"spoke"})
        self.assertEqual(set(kinds), {2, 3, 4, 10})
        self.assertIn("post is a hub", p.note)

    def test_post_outside_the_map(self):
        self.st.subs_of.pop(10)
        p = self.plan(FakeJev())
        self.assertEqual(p.targets, [])
        self.assertIn("no subtopic", p.note)


class ClusterPipelineTest(unittest.TestCase):
    """The whole refresh: a cluster page no phrase names reaches MiniMax as a MUST LINK and gets
    applied as a short rewording that needs review; the hub is linked on its phrase."""

    def test_end_to_end(self):
        old = tl.REWORD_CHECK
        tl.REWORD_CHECK = False                       # Jev's rewording check has its own tests
        self.addCleanup(setattr, tl, "REWORD_CHECK", old)
        import pipeline
        from models import LinkProposal, Operation
        html = ("<p>Our team updated forty old articles last quarter and traffic came back fast.</p>"
                "<h2>Where to start</h2>"
                "<p>Pick the posts that lost the most clicks first, then rewrite their intros.</p>"
                "<p>Run the same steps on every post so nothing gets missed, from links to images.</p>")
        posts = {10: ("Updating your blog: a case study", html), 1: ("Content refresh guide", ""),
                 3: ("Content refresh checklist", "")}

        class WP:
            base_url = "https://example.com"
            def url(self, pid): return f"{B}/p{pid}/"
            def list_inventory(self):
                return [{"id": i, "link": self.url(i), "title": {"rendered": t}, "excerpt": {"rendered": ""},
                         "status": "publish", "modified": ""} for i, (t, _) in posts.items()]
            def live_permalinks(self): return {self.url(i) for i in posts}
            def list_candidate_pages(self): return [{"id": i, "url": self.url(i)} for i in posts]
            def fetch_post_html(self, pid): return posts[pid][1]
            def resolve_permalink(self, pid): return self.url(pid)
            def post_is_valid_target(self, pid): return pid in posts
            def push_post_html(self, pid, h): raise AssertionError("dry run")

        m = {"host": "example.com", "broad": ["Content"],
             "topics": [{"name": "Content refresh", "broad": 0, "about": "", "not_for": ""}],
             "pages": [[t, f"{B}/p{i}/", "", [0], [0]] for i, (t, _) in posts.items()],
             "roles": ["howto", "intro", "list"]}
        seen = {}

        def stub(items, all_nodes_in_order=None, return_debug=False, must_link=None, reserved=None, **kw):
            seen["reword_first"] = set(kw.get("reword_first") or ())
            seen["must"] = set(must_link or ())
            out = []
            for n, c in items:       # one paragraph has words to link, the other needs a rewording
                if "same steps" in n.text:
                    out.append(LinkProposal(node_id=n.node_id, operation=Operation.GENERATED_INJECTION,
                                            existing_plain_text="the same steps",
                                            generated_text="a content refresh checklist",
                                            new_anchor_text="a content refresh checklist",
                                            target_post_id=c[0].target_post_id, reason="stub"))
                elif "lost the most clicks" in n.text:
                    out.append(LinkProposal(node_id=n.node_id, operation=Operation.INJECTION,
                                            new_anchor_text="lost the most clicks",
                                            target_post_id=c[0].target_post_id, reason="stub"))
            return out
        from inventory import Inventory
        saved = (tg.ON, tg.load, cl._rate, cl._pick_paragraphs, pipeline.propose_edits_for_nodes_batch)
        try:
            tg.ON = True
            tg.load = lambda inv, url, jev=None, say=print, **k: tg.SiteTopics(m, inv)
            cl._rate = lambda jev, state, pids, inv: {1: 0.8, 3: 0.9}
            nodes_seen = {}

            def pick(jev, state, targets, options):     # a stand-in for Jev's paragraph Choices
                nodes_seen.setdefault("opts", []).append([n.node_id for n in options])
                # the hub fits the "lost the most clicks" paragraph, the checklist the "same steps" one
                by = {n.node_id: n.text for n in options}
                want = {1: "lost the most clicks", 3: "same steps"}
                return {t.page.id: nid for t in targets for nid, txt in by.items() if want[t.page.id] in txt}
            cl._pick_paragraphs = pick
            pipeline.propose_edits_for_nodes_batch = stub
            inv = Inventory("cluster-e2e.test", path=os.path.join(TMP, "cluster-e2e.json"))
            res = pipeline.refresh_internal_links(10, WP(), dry_run=True, inventory=inv)
        finally:
            tg.ON, tg.load, cl._rate, cl._pick_paragraphs, pipeline.propose_edits_for_nodes_batch = saved
        targets = {t["url"]: (t["kind"], t["status"]) for t in res.jev_stats.cluster_targets}
        self.assertEqual(targets, {f"{B}/p1/": ("hub", "minimax"), f"{B}/p3/": ("spoke", "minimax")})
        self.assertEqual(len(seen["must"]), 2, "MiniMax was told to link both paragraphs")
        self.assertEqual(seen["reword_first"], seen["must"], "no phrase names them: rewording comes first")
        self.assertEqual(len(nodes_seen["opts"]), 1, "both pages placed in one Jev request")
        reworded = [e for e in res.applied_edits if e.operation.value == "GENERATED_INJECTION"]
        self.assertEqual(len(reworded), 1)
        self.assertTrue(reworded[0].requires_review, "a rewording always needs review")
        self.assertIn(">a content refresh checklist</a>", res.new_html)
        self.assertIn(">lost the most clicks</a>", res.new_html)
        self.assertTrue(res.safety_check_passed, res.safety_check_notes)


class MustLinkPromptTest(unittest.TestCase):
    def test_must_link_line_only_for_cluster_paragraphs(self):
        n1, n2 = node("n1", "Refreshing old posts keeps them ranking."), node("n2", "Other text here.")
        c = [Candidate(target_post_id=3, title="Content refresh checklist", url=f"{B}/p3/")]
        prompt = build_batch_user_prompt([(n1, c), (n2, c)], must_link={"n1"})
        self.assertEqual(prompt.count("THE WRITER POINTS HERE"), 1)
        self.assertIn("target_post_id=3", prompt.split("--- NODE n1 ---")[1].split("--- NODE n2 ---")[0])
        self.assertNotIn("THE WRITER POINTS HERE", build_batch_user_prompt([(n1, c)]), "unchanged without it")

    def test_several_pages_and_reserved_words(self):
        n1 = node("n1", "Refreshing old posts keeps them ranking as content decays.")
        c = [Candidate(target_post_id=3, title="Content refresh checklist", url=f"{B}/p3/"),
             Candidate(target_post_id=4, title="Content decay explained", url=f"{B}/p4/")]
        prompt = build_batch_user_prompt([(n1, c)], must_link={"n1"}, reserved={"n1": ["old posts"]})
        self.assertIn("each of target_post_id=3, 4", prompt)
        self.assertIn('RESERVED', prompt)
        self.assertIn('"old posts"', prompt)


if __name__ == "__main__":
    unittest.main()
