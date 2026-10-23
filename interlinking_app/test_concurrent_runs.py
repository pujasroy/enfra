"""
test_concurrent_runs.py - several people at once: 2 refreshes run side by side (each log shows only
its own lines, even from worker threads), a 3rd waits and shows its place in the queue, and two
refreshes of the same site build its topical map once.
    python3 -m unittest test_concurrent_runs
"""
import os
import sys
import tempfile
import threading
import time
import unittest

os.environ["ENGINE_DATA"] = tempfile.mkdtemp()
os.environ["DEMO_MOCK"] = "1"
os.environ["MAX_RUNS"] = "2"
import _paths  # noqa: E402,F401
import server  # noqa: E402
import sitemap_source  # noqa: E402
import topic_maps as tm  # noqa: E402

SITES = {"alpha.example": ["Content refresh checklist", "Content decay explained", "Keyword research basics"],
         "beta.example": ["Opioid withdrawal timeline", "Medication for alcohol cravings", "Vivitrol vs naltrexone"]}


def page_html(host, title):
    body = " ".join(f"<p>{title} matters here. " + " ".join(t.lower() for t in SITES[host]) + " are covered.</p>"
                    for _ in range(3))
    return (f'<html><head><title>{title}</title><link rel="canonical" href="https://{host}/blog/my-post/">'
            f"</head><body><article><h1>{title}</h1>{body}</article></body></html>")


class ConcurrentRunsTest(unittest.TestCase):
    def setUp(self):
        self.saved = (server.find_sitemaps, server.mtc.site_inventory, sitemap_source.fetch_metas,
                      server.pipeline.refresh_internal_links, tm.build_from_pages)
        server.find_sitemaps = lambda site, given="": ["sm"]
        server.mtc.site_inventory = lambda sms, url, **k: [
            (f"https://{url.split('/')[2]}/blog/{t.lower().replace(' ', '-')}/", "blog") for t in SITES[url.split("/")[2]]]
        sitemap_source.fetch_metas = lambda urls, key, **k: {
            u: {"title": u.rstrip("/").rsplit("/", 1)[-1].replace("-", " ").title(), "meta": "", "outline": ""}
            for u in urls}
        self.builds = []
        real_build, real_refresh = tm.build_from_pages, server.pipeline.refresh_internal_links

        def slow_build(job, host, *a, **k):
            self.builds.append(host)
            time.sleep(0.4)
            return real_build(job, host, *a, **k)

        def slow_refresh(post_id, wp, *a, **k):
            from concurrent.futures import ThreadPoolExecutor
            host = wp.base_url.split("/")[2]
            for _ in range(4):                          # prints from worker threads must reach the right job
                with ThreadPoolExecutor(2) as ex:
                    list(ex.map(lambda i: print(f"worker line from {host} #{i}"), range(2)))
                time.sleep(0.15)
            return real_refresh(post_id, wp, *a, **k)
        tm.build_from_pages, server.pipeline.refresh_internal_links = slow_build, slow_refresh

    def tearDown(self):
        (server.find_sitemaps, server.mtc.site_inventory, sitemap_source.fetch_metas,
         server.pipeline.refresh_internal_links, tm.build_from_pages) = self.saved

    def test_two_run_at_once_and_a_third_waits(self):
        jobs = [server.Job(page_html("alpha.example", "Refreshing old posts"), "", "", "alpha.example"),
                server.Job(page_html("alpha.example", "Content decay fixes"), "", "", "alpha.example"),
                server.Job(page_html("beta.example", "Vivitrol shot basics"), "", "", "beta.example")]
        full = {j.id: [] for j in jobs}            # every line (the screen keeps only the last 60)
        for j in jobs:
            real_log = j.log
            j.log = (lambda rl, jid: (lambda line: (full[jid].append(line), rl(line))))(real_log, j.id)
        threads = []
        for j in jobs:
            server.JOBS[j.id] = j
            t = threading.Thread(target=server.run_job, args=(j,), daemon=True)
            t.start()
            threads.append(t)
            time.sleep(0.05)
        time.sleep(0.2)
        waiting = [j for j in jobs if j.status == "queued"]
        self.assertEqual(len(waiting), 1, [j.status for j in jobs])
        self.assertIn("Waiting for a free slot", waiting[0].stage)
        for t in threads:
            t.join(60)
        for j in jobs:
            self.assertEqual(j.status, "done", (j.status, j.error, j.lines[-5:]))
        self.assertEqual(self.builds.count("alpha.example"), 1, "one map build for the shared site")
        for j in jobs:
            mine = j.domain
            worker = [line for line in full[j.id] if "worker line from" in line]
            self.assertEqual(len(worker), 8, "every worker-thread line reaches its own run")
            self.assertTrue(all(mine in line for line in worker), f"another run's lines leaked into {mine}'s log")
        run_dirs = os.listdir(server.RUNS_DIR)
        self.assertEqual(len(run_dirs), 3, run_dirs)


if __name__ == "__main__":
    unittest.main()
