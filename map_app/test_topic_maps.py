"""
test_topic_maps.py - offline tests for topic_maps.py (map building and page scoring).
======================================================================================
Fake Jev, no MiniMax, no network, no cost.

    python3 -m unittest test_topic_maps
"""
import _paths  # noqa: F401  (finds the shared core/ folder)
import json
import os
import shutil
import sys
import tempfile
import unittest

os.environ["JEV_MOCK"] = "1"
os.environ["DEMO_MOCK"] = "1"
TMP = tempfile.mkdtemp()
os.environ["MAPS_DIR"] = os.path.join(TMP, "maps")
os.environ["JEV_ANSWER_CACHE"] = os.path.join(TMP, "cache.json")
# the same isolation test_jev_pipeline.py sets up, so either file can be loaded first
os.environ.setdefault("INVENTORY_DIR", TMP)
os.environ.setdefault("JEV_STAGE1_CACHE", os.path.join(TMP, "stage1.json"))
os.environ.setdefault("JEV_QUIET", "1")
os.environ.setdefault("LINK_DENSITY", "10")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import topic_maps as tm  # noqa: E402

SITE = "https://example.com"
PAGES = [{"url": f"{SITE}/blog/{s}/", "title": t, "meta": "", "type": "blog"} for s, t in [
    ("content-refresh", "Content refresh: what to update and what to skip -"),
    ("content-refresh-checklist", "Content refresh checklist for SEO teams"),
    ("content-brief", "How to write a content brief"),
    ("content-brief-template", "Content brief template"),
    ("keyword-research", "Keyword research for SaaS blogs"),
    ("keyword-clustering", "Keyword clustering explained"),
    ("seo-reporting", "SEO reporting for clients"),
    ("seo-dashboard", "SEO reporting dashboard"),
]] + [{"url": f"{SITE}/about/", "title": "About us", "meta": "", "type": "company"}]

POST_HTML = """<html><head><title>Content brief vs outline | Example</title></head><body><article>
<h1>Content brief vs outline</h1>
<p>A <a href="/blog/content-brief/">content brief</a> explains why a piece should exist and who it is for.</p>
<p>When old posts decay, a <a href="https://example.com/blog/content-refresh/">content refresh</a> beats a rewrite.</p>
<h2>Keyword research first</h2>
<p>Start with keyword research so the brief targets real searches. See <a href="https://other.com/x">this</a>.</p>
</article></body></html>"""


def _detect(html, url):
    from site_pages import detect_page   # the apps' own article finder (core/site_pages.py)
    return detect_page(html, url)


class TopicMapsTest(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(TMP, ignore_errors=True)

    def test_build_and_score(self):
        job = tm.MapJob("map", "example.com", "")
        data = tm.build_from_pages(job, "example.com", SITE, [dict(p) for p in PAGES], [SITE + "/sitemap.xml"])
        self.assertEqual(len(data["pages"]), len(PAGES))
        self.assertTrue(data["topics"] and data["broad"])
        self.assertFalse(any(p[0].endswith("-") for p in data["pages"]), "title leftovers stripped")
        about = next(p for p in data["pages"] if p[1].endswith("/about/"))
        self.assertEqual((about[3], about[4]), ([], []), "company pages get no topic")
        for p in data["pages"]:
            for s in p[4]:
                self.assertIn(data["topics"][s]["broad"], p[3], "a subtopic always sits in one of the page's broad topics")
        self.assertEqual(tm.list_maps()[0]["host"], "example.com")

        job = tm.MapJob("page", "example.com", "")
        out = tm.score_page(job, "example.com", f"{SITE}/blog/content-brief-vs-outline/", _detect,
                            fetch=lambda u: POST_HTML)
        self.assertEqual([l["anchor"] for l in out["links"]], ["content brief", "content refresh"],
                         "current internal links found, external ones ignored")
        self.assertTrue(all(l["page"] is not None and l["para"] is not None for l in out["links"]))
        self.assertEqual(len(out["sections"]), 2)
        self.assertEqual(len(out["paras"]), 3)
        self.assertIsNotNone(tm.load_page("example.com", out["id"]))
        self.assertIn(out["id"], tm.scored_pages("example.com"))

    def test_minimax_answer_is_streamed_and_retried(self):
        import types
        answer = '<think>hmm</think>{"topics": [{"name": "Content", "subtopics": [{"name": "Content refresh", "about": "' + "a" * 250 + '", "not_for": "b"}]}]}'
        calls = []

        def chunk(text, reasoning=None):
            d = types.SimpleNamespace(content=text, reasoning_content=reasoning)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(delta=d)])

        def create(**kw):
            calls.append(kw)
            self.assertTrue(kw["stream"])
            if len(calls) == 1:
                raise ConnectionError("dropped")
            return iter([chunk(None, "thinking...")] + [chunk(answer[i:i + 7]) for i in range(0, len(answer), 7)])
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
        client.with_options = lambda **kw: client
        mm = types.SimpleNamespace(_get_client=lambda: client, MINIMAX_MODEL="m", _MAX_OUTPUT_TOKENS=100)
        job = tm.MapJob("map", "example.com", "")
        orig = tm.time.sleep
        tm.time.sleep = lambda s: None
        try:
            text = tm._stream_minimax(mm, "prompt", job)
        finally:
            tm.time.sleep = orig
        self.assertEqual(text, json.loads(answer.split("</think>")[1]), "parsed from the streamed pieces")
        self.assertEqual(len(calls), 2)
        self.assertIn("interrupted", " ".join(job.lines))
        self.assertIn("characters written", job.stage)

    def test_fetch_failure_is_readable(self):
        tm.build_from_pages(tm.MapJob("map", "example.com", ""), "example.com", SITE, [dict(p) for p in PAGES], [])

        def boom(u):
            raise ConnectionError("blocked")
        with self.assertRaises(ValueError) as cm:
            tm.score_page(tm.MapJob("page", "example.com", ""), "example.com", f"{SITE}/x/", _detect, fetch=boom)
        self.assertIn("Couldn't fetch", str(cm.exception))

    def test_requests_stay_small(self):
        topics = [{"broad": f"B{i % 10}", "name": f"Subtopic {i}", "about": "x" * 80, "not_for": "y" * 60} for i in range(120)]
        broads = [f"B{i}" for i in range(10)]
        topics = [{**t, "broad": broads.index(t["broad"])} for t in topics]
        spec = tm._topic_spec(broads, topics, "paragraph")
        for chunk in tm._chunks({"paragraph": "p" * 2000}, spec):
            self.assertLessEqual(tm._est(chunk) + tm._est({"paragraph": "p" * 2000}), tm.REQUEST_TOKENS + 400)

    def test_api_routes(self):
        from fastapi.testclient import TestClient
        import server
        tm.build_from_pages(tm.MapJob("map", "example.com", ""), "example.com", SITE, [dict(p) for p in PAGES], [])
        c = TestClient(server.app)
        self.assertEqual(c.get("/api/maps").status_code, 200)
        m = c.get("/api/maps/example.com").json()
        self.assertEqual(len(m["ids"]), len(m["pages"]))
        self.assertEqual(c.post("/api/maps", json={"site": "example.com"}).json(), {"host": "example.com", "ready": True})
        self.assertEqual(c.post("/api/maps/example.com/pages", json={"url": "https://elsewhere.com/x"}).status_code, 400)
        self.assertEqual(c.get("/api/maps/example.com/pages/zzz").status_code, 404)

    def test_map_only_server(self):
        from fastapi.testclient import TestClient
        import server
        c = TestClient(server.app)
        home = c.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("Map any website", home.text)
        self.assertNotIn("<textarea", home.text, "no paste-HTML box in the map app")
        self.assertEqual(c.get("/app.js").status_code, 200)
        self.assertEqual(c.get("/api/config").status_code, 200)
        self.assertEqual(c.get("/api/maps").status_code, 200)
        self.assertEqual(c.post("/api/jobs", json={"html": "x"}).status_code, 405, "no link-refresh API here")


class MiniMaxReplyTest(unittest.TestCase):
    """MiniMax's reply shapes: the topic list in the answer, only in its thinking, or missing."""

    def _mm(self, replies):
        import types

        def chunk(content="", reasoning="", finish=None):
            d = types.SimpleNamespace(content=content, reasoning_content=reasoning)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(delta=d, finish_reason=finish)])
        calls = []

        class Completions:
            def create(self, **kw):
                calls.append(kw)
                r = replies[len(calls) - 1]
                if isinstance(r, Exception):
                    raise r
                return iter([chunk(reasoning=r.get("thinking", "")), chunk(content=r.get("answer", ""), finish="stop")])
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=Completions()),
                                       with_options=lambda **k: client)
        mm = types.SimpleNamespace(_get_client=lambda: client, MINIMAX_MODEL="m", _MAX_OUTPUT_TOKENS=100)
        return mm, calls

    def setUp(self):
        self._sleep, tm.time.sleep = tm.time.sleep, lambda s: None

    def tearDown(self):
        tm.time.sleep = self._sleep

    def test_list_in_the_answer(self):
        mm, calls = self._mm([{"answer": 'Sure: {"topics": [{"name": "SEO"}]}'}])
        self.assertEqual(tm._stream_minimax(mm, "p", tm.MapJob("map", "x", ""))["topics"][0]["name"], "SEO")

    def test_list_only_in_the_thinking(self):
        mm, calls = self._mm([{"thinking": 'final: {"topics": [{"name": "GEO"}]}', "answer": ""}])
        self.assertEqual(tm._stream_minimax(mm, "p", tm.MapJob("map", "x", ""))["topics"][0]["name"], "GEO")

    def test_empty_answer_is_retried_with_less_thinking(self):
        mm, calls = self._mm([{"answer": ""}, {"answer": '{"topics": []}'}])
        self.assertEqual(tm._stream_minimax(mm, "p", tm.MapJob("map", "x", "")), {"topics": []})
        self.assertEqual(calls[1].get("extra_body"), {"reasoning_effort": "low"})

    def test_never_a_list_says_what_came_back(self):
        mm, _ = self._mm([{"answer": "Sorry, I can't."}, ConnectionError("x"), {"answer": ""}])
        with self.assertRaises(ValueError) as e:
            tm._stream_minimax(mm, "p", tm.MapJob("map", "x", ""))
        self.assertIn("didn't return the list", str(e.exception))
        self.assertNotIn("Expecting value", str(e.exception))


if __name__ == "__main__":
    unittest.main()
