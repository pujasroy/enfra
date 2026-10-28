"""
test_inbound.py - links INTO a new post from older posts: which older posts (the new post's own
subtopic only, ranked by Jev's score, best first; editorial pages only), and exactly
where - through the normal pipeline, the older post's own links untouched.
    python3 -m unittest test_inbound
"""
import json
import os
import tempfile
import unittest

os.environ["ENGINE_DATA"] = tempfile.mkdtemp()
os.environ["DEMO_MOCK"] = "1"
import _paths  # noqa: E402,F401
import inbound  # noqa: E402
import server  # noqa: E402
import sitemap_source  # noqa: E402
import topic_maps as tm  # noqa: E402

H = "https://alpha.example"
NEW = f"{H}/blog/content-refresh-checklist/"
PAGES = {
    f"{H}/blog/content-refresh-guide/": ("Content refresh guide", "blog"),          # the hub
    f"{H}/blog/refresh-old-posts/": ("How to refresh old posts", "blog"),           # names the new post
    f"{H}/blog/content-decay/": ("Content decay explained", "blog"),               # already links to it
    f"{H}/blog/keyword-research/": ("Keyword research basics", "blog"),            # other subtopic
    f"{H}/pricing/": ("Content refresh pricing", "product"),                        # never edited
    NEW: ("Content refresh checklist", "blog"),
}
P = "<p>{}</p>"


def old_post(url, title):
    words = "Refreshing content keeps old posts ranking and brings traffic back over time."
    paras = {
        "Content refresh guide": [words, "A refresh starts with an audit of which posts lost clicks and why.",
                                  "Then work through every content refresh step in order, the same way each time."],
        "How to refresh old posts": [words, "Use our content refresh checklist so nothing gets missed on any post.",
                                     "Update the intro, the title and the internal links of each refreshed post."],
        "Content decay explained": [words, f'Decaying posts need a plan: see the <a href="{NEW}">refresh checklist</a>.',
                                    "Content decay shows up as a slow slide in clicks over many months."],
        "Keyword research basics": [words, "Keyword research finds the terms readers use for a topic.",
                                    "Group keywords by intent before writing anything new for the content refresh."],
        "Content refresh pricing": [words, "Our content refresh service is priced per post refreshed.", "Plans."],
    }[title]
    body = "".join(P.format(p) for p in paras)
    return (f'<html><head><title>{title}</title><link rel="canonical" href="{url}"></head><body><article>'
            f'<h1>{title}</h1>{body}<p>Also see <a href="https://other.example/x">an outside guide</a>.</p>'
            f"</article></body></html>")


NEW_HTML = (f'<html><head><title>Content refresh checklist</title><link rel="canonical" href="{NEW}"></head>'
            "<body><article><h1>Content refresh checklist</h1>"
            + "".join(P.format(t) for t in [
                "This content refresh checklist walks through every step of refreshing an old post.",
                "Start with the posts that lost the most clicks, then update the intro and title.",
                "Finish by checking the internal links and the images of each refreshed post."])
            + "</article></body></html>")


def site_map():
    rows, roles = [], []
    for url, (title, kind) in PAGES.items():
        sub = [1] if "keyword" in url else [0]
        rows.append([title, url, "" if kind == "blog" else kind, [0], sub])
        roles.append("intro" if "guide" in url else "howto")
    return {"host": "alpha.example", "broad": ["Content"], "pages": rows, "roles": roles,
            "topics": [{"name": "Content refresh", "broad": 0, "about": "", "not_for": ""},
                       {"name": "Keyword research", "broad": 0, "about": "", "not_for": ""}]}


class InboundTest(unittest.TestCase):
    def setUp(self):
        self.saved = (server.find_sitemaps, server.mtc.site_inventory, sitemap_source.fetch_metas,
                      sitemap_source.fetch, tm.load_map)
        server.find_sitemaps = lambda site, given="": ["sm"]
        server.mtc.site_inventory = lambda sms, url, **k: [(u, k2) for u, (_, k2) in PAGES.items()]
        sitemap_source.fetch_metas = lambda urls, key, **k: {u: {"title": PAGES[u][0], "meta": "", "outline": ""}
                                                             for u in urls if u in PAGES}
        self.searched = []

        def fetch(url, timeout=20):
            if "/wp-json/wp/v2/search" in url:
                self.searched.append(url)
                return json.dumps([{"url": f"{H}/blog/keyword-research/"}])
            title = PAGES[url][0]
            return old_post(url, title)
        sitemap_source.fetch = fetch
        tm.load_map = lambda host: site_map()
        # the demo Jev scores by word overlap, which can't answer "do these words say what it's about?":
        # stand in with the title-word rule, and leave the paragraph check to its own test
        import term_linker
        self.tl_saved = (term_linker.judge_naming, term_linker.ABOUT_CHECK)
        term_linker.judge_naming = lambda jev, items, stage="anchors": [
            0.9 if inbound.names_page(a, p.title) else 0.1 for _, a, p in items]
        term_linker.ABOUT_CHECK = False

    def tearDown(self):
        import term_linker
        term_linker.judge_naming, term_linker.ABOUT_CHECK = self.tl_saved
        (server.find_sitemaps, server.mtc.site_inventory, sitemap_source.fetch_metas,
         sitemap_source.fetch, tm.load_map) = self.saved

    def run_job(self, html, page_url=""):
        job = server.Job(html, page_url, "", "alpha.example")
        server.JOBS[job.id] = job
        server.run_job(job)
        self.assertEqual(job.status, "done", (job.error, job.lines[-6:]))
        return job

    def test_older_posts_get_the_new_posts_link(self):
        job = self.run_job(NEW_HTML)
        ib = job.result["inbound"]
        self.assertEqual(ib["status"], "done", ib)
        by_url = {s["url"]: s for s in ib["sources"]}
        fits = [s["fit"] for s in ib["sources"]]
        self.assertEqual(fits, sorted(fits, reverse=True), "highest Jev score first")
        self.assertTrue(all(s["kind"] == "same subtopic" for s in ib["sources"]))
        self.assertNotIn(f"{H}/pricing/", by_url, "product pages are never edited")
        named = by_url[f"{H}/blog/refresh-old-posts/"]
        self.assertEqual(named["status"], "linked", named)
        self.assertIn(f'href="{NEW}"', named["after_html_clean"])
        self.assertIn("content refresh checklist", named["anchor"].lower())
        self.assertIn('href="https://other.example/x"', named["after_html_clean"], "its own links stay")
        self.assertIn("The new post", named["paragraph_after"])
        self.assertIn("content refresh checklist", named["paragraph_before"].lower())
        already = by_url.get(f"{H}/blog/content-decay/")
        if already is not None:
            self.assertEqual(already["status"], "not linked")
            self.assertIn("already links", already["why"])
            self.assertEqual(already["after_html_clean"].count(f'href="{NEW}"'), 1, "no second link")
        self.assertNotIn(f"{H}/blog/keyword-research/", by_url, "only the new post's own subtopic")

    def test_every_case_with_the_bar_lowered(self):
        old = inbound.MIN_FIT
        inbound.MIN_FIT = 0.0                       # demo Jev rates by word overlap: let everything through
        self.addCleanup(setattr, inbound, "MIN_FIT", old)
        job = self.run_job(NEW_HTML)
        by_url = {s["url"]: s for s in job.result["inbound"]["sources"]}
        already = by_url[f"{H}/blog/content-decay/"]
        self.assertEqual(already["status"], "not linked")
        self.assertIn("already links", already["why"])
        self.assertEqual(already["after_html_clean"].count(f'href="{NEW}"'), 1, "no second link")
        self.assertNotIn(f"{H}/blog/keyword-research/", by_url, "another subtopic is never suggested")
        self.assertNotIn(f"{H}/pricing/", by_url)
        for s in by_url.values():
            if s["status"] == "linked":
                self.assertEqual(s["after_html_clean"].count(f'href="{NEW}"'), 1, s["url"])
                self.assertIn('href="https://other.example/x"', s["after_html_clean"])

    def test_a_draft_without_a_url_asks_for_one(self):
        draft = NEW_HTML.replace(f'<link rel="canonical" href="{NEW}">', "").replace(
            "Content refresh checklist</title>", "A brand new draft</title>").replace(
            "<h1>Content refresh checklist</h1>", "<h1>A brand new draft</h1>")
        job = self.run_job(draft)
        self.assertEqual(job.result["inbound"]["status"], "needs_url")
        self.assertIn("Post URL", job.result["inbound"]["note"])

    def test_only_the_top_scores_are_suggested(self):
        old = inbound.MIN_FIT, inbound.TOP
        inbound.MIN_FIT, inbound.TOP = 0.0, 1
        self.addCleanup(lambda: (setattr(inbound, "MIN_FIT", old[0]), setattr(inbound, "TOP", old[1])))
        job = self.run_job(NEW_HTML)
        ib = job.result["inbound"]
        self.assertEqual(len(ib["sources"]), 1, "INBOUND_TOP caps the list")
        self.assertTrue(all(c["fit"] <= ib["sources"][0]["fit"] for c in ib["considered"]))

    def test_words_that_dont_name_the_new_post_get_reworded(self):
        from types import SimpleNamespace as NS
        import llm_proposer_minimax as mm
        page = NS(title="Can I Detox From Alcohol at Home?", meta="", page_type="blog", outline="")
        self.assertFalse(inbound.names_page("stopping without medical supervision", page.title))
        self.assertTrue(inbound.names_page("alcohol detox", page.title))
        html = ('<p>For heavy drinkers, simply <a href="https://x/detox/">stopping without medical supervision</a> '
                "isn't just uncomfortable, it can be life-threatening.</p>")
        answer = ('<think>...</think>{"old": "simply stopping without medical supervision", '
                  '"new": "simply detoxing from alcohol without medical supervision", '
                  '"anchor": "detoxing from alcohol without medical supervision"}')
        old = mm._call_with_retry
        mm._call_with_retry = lambda *a, **k: NS(choices=[NS(message=NS(content=answer))])
        self.addCleanup(setattr, mm, "_call_with_retry", old)
        def jev_answer(naming, reword):
            # Jev's naming question ("do these words say what the page is about?") vs its rewording check
            return NS(ask=lambda stage, state, spec: {"q0": {"noul": naming if "say what" in state["task"] else reword}})
        jev = jev_answer(0.1, 0.9)
        r, why = inbound.name_the_page(jev, html, "https://x/detox/", "stopping without medical supervision", page,
                                       "For heavy drinkers, simply stopping without medical supervision isn't just ...")
        self.assertIn('simply <a href="https://x/detox/">detoxing from alcohol without medical supervision</a> isn',
                      r["html"])
        asked = []

        def jev_says_no(stage, state, spec):
            if "say what" not in state["task"]:
                asked.append(1)
            return {"q0": {"noul": 0.1}}
        r, why = inbound.name_the_page(NS(ask=jev_says_no), html, "https://x/detox/",
                                       "stopping without medical supervision", page,
                                       "For heavy drinkers, simply stopping without medical supervision isn't just ...")
        self.assertIsNone(r)
        self.assertIn("Jev", why, "a failed rewording says why - the weak link must not stay")
        self.assertEqual(len(asked), 2, "a second try")
        self.assertEqual(inbound.name_the_page(jev_answer(0.9, 0.9), html, "https://x/detox/", "alcohol detox", page,
                                               "..."), (None, ""), "words Jev says name it are left alone")

    def test_words_every_post_in_the_subtopic_shares_dont_name_it(self):
        titles = ["What is a deepfake?", "Deepfake detection tools", "How deepfakes work", "Deepfake bank fraud",
                  "Why Digital Onboarding in India is Blind to Modern Deepfakes: Deepfake API vs SDK"]
        common = inbound.common_words(titles)
        self.assertIn("deepfake", common)
        new = titles[-1]
        self.assertFalse(inbound.names_page("injected deepfake", new, common))
        self.assertTrue(inbound.names_page("deepfake SDK", new, common))
        self.assertTrue(inbound.names_page("digital onboarding", new, common))
        self.assertTrue(inbound.names_page("injected deepfake", new), "without the subtopic it would pass")

    def test_one_target_selector_only_links_the_new_post(self):
        self.assertEqual(inbound.key_phrases("Content refresh checklist: 25 steps")[0], "content refresh checklist")


if __name__ == "__main__":
    unittest.main()
