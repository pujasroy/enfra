"""
run_case.py - refresh a test page and score it against its real links, in one go.
==================================================================================

WHERE IT SITS
  The main testing tool. A test case (tests/<case>/, made by make_test_case.py) holds a
  real post with its internal links stripped, the site's pages, and the links the
  editors actually wrote (the answer key). This runs pipeline.py on it and calls
  score_against_gold.py.

    python3 run_case.py tests/zapier-ai-orchestration              # report + score
    python3 run_case.py tests/zapier-ai-orchestration --label v3   # name this run
    python3 run_case.py tests/enfra-seo-client-reporting --compare v2 v3
    python3 run_case.py --all tests --label v4                     # every case + summary
    python3 run_case.py --all tests --label v4 --only backlinko,frase
    python3 run_case.py --sweep v4                                 # best thresholds, free

WRITES (into the case folder)
  report_<label>.html        before / after view
  report_<label>.json        everything about the run (edits, Jev picks, costs)
  report_<label>_score.csv   every real link: hit / miss and why, every extra link

Always a dry run: the case's seed.json is served in memory (CaseWP), nothing is written
anywhere else. Needs TYPESAFE_API_KEY and MINIMAX_API_KEY (environment or .env);
JEV_MOCK=1 runs offline (free, meaningless picks).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time


def _load_dotenv(path=".env"):
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))


class CaseWP:
    """A test case's seed.json, behaving like WordPressClient (read-only)."""

    def __init__(self, case_dir: str, case: dict):
        seed = json.load(open(os.path.join(case_dir, "seed.json"), encoding="utf-8"))
        self.posts = {int(p["id"]): p for p in seed}
        # inventory + caches are keyed by this host, so each case keeps its own
        self.base_url = f"https://{case['name']}.testcase"

    def fetch_post_html(self, post_id: int) -> str:
        return self.posts[post_id].get("content_raw", "")

    def resolve_permalink(self, post_id: int) -> str:
        return self.posts[post_id]["url"]

    def post_is_valid_target(self, post_id: int) -> bool:
        p = self.posts.get(post_id)
        return bool(p) and p.get("status", "publish") == "publish"

    def push_post_html(self, post_id: int, new_html: str):
        raise RuntimeError("test cases are dry-run only")

    def list_inventory(self):
        return [{"id": pid, "link": p["url"], "title": {"rendered": p["title"]},
                 "excerpt": {"rendered": p.get("excerpt", "")}, "modified": p.get("modified", ""),
                 "status": p.get("status", "publish"), "meta_description": p.get("meta_description", ""),
                 **({"_page_type": p["page_type"]} if p.get("page_type") else {})}
                for pid, p in self.posts.items()]

    def live_permalinks(self):
        return {p["url"] for p in self.posts.values()}

    def list_candidate_pages(self):
        return [{"id": pid, "url": p["url"], "excerpt": p.get("excerpt", ""), "content": p.get("content_raw", "")}
                for pid, p in self.posts.items()]


def run_one(case_dir: str, label: str, no_anchors: bool = False, verbose: bool = True) -> dict:
    import pipeline
    import site_anchors
    import score_against_gold as sg
    from render_report import render_html_report

    case = json.load(open(os.path.join(case_dir, "case.json"), encoding="utf-8"))
    wp = CaseWP(case_dir, case)
    site_key = wp.base_url.split("//", 1)[1]
    if not no_anchors:
        path, n_posts, n_links = site_anchors.build_from_seed(os.path.join(case_dir, "seed.json"), site_key)
        if verbose:
            print(f"site anchors: {n_links} existing internal links learned from {n_posts} pages "
                  f"(links from the test post itself are excluded)")

    print(f"\nrefreshing {case['name']}: post {case['post_id']} {case['title']!r} - dry run")
    t0 = time.time()
    res = pipeline.refresh_internal_links(case["post_id"], wp, dry_run=True)
    for n in res.notes:
        print(f"!! {n}")
    if res.jev_stats and verbose:
        print(f"\n--- Jev (inventory: {res.inventory_delta}) ---")
        for line in res.jev_stats.lines():
            print(f"  {line}")
    print(f"edits: {len(res.applied_edits)} accepted, {len(res.rejected)} rejected, "
          f"safety {'PASSED' if res.safety_check_passed else 'FAILED'}, {time.time() - t0:.0f}s")

    report = os.path.join(case_dir, f"report_{label}.html")
    render_html_report(res, case["title"], f"TEST CASE {case['name']} - dry run", report)
    run_json = os.path.splitext(report)[0] + ".json"
    with open(run_json, "w", encoding="utf-8") as fh:
        json.dump(res.to_json(), fh, indent=1)
    if verbose:
        print(f"report: {report}")
    m = sg.score(run_json, case_dir=case_dir, verbose=verbose)
    m["case"] = case["name"]
    m["jev_cost"] = res.jev_stats.cost if res.jev_stats else 0.0
    m["jev_tokens"] = res.jev_stats.total_tokens if res.jev_stats else 0
    m["fallback_links"] = res.jev_stats.fallback_links if res.jev_stats else 0
    m["notes"] = res.notes
    return m


def run_all(root: str, label: str, only=None, no_anchors=False):
    import csv
    from collections import Counter
    cases = sorted(d for d in (os.path.join(root, x) for x in os.listdir(root))
                   if os.path.exists(os.path.join(d, "case.json")))
    if only:
        cases = [c for c in cases if any(os.path.basename(c).startswith(o) for o in only.split(","))]
    rows, reasons = [], Counter()
    for c in cases:
        try:
            m = run_one(c, label, no_anchors, verbose=False)
        except Exception as exc:
            print(f"!! {c}: {type(exc).__name__}: {exc}")
            continue
        rows.append(m)
        reasons.update(m.get("miss_reasons", {}))

    print("\n" + "=" * 100)
    print(f"{'case':42}{'theirs':>7}{'ours':>6}{'recall':>8}{'prec.':>7}{'place':>7}{'dens.':>12}{'jev $':>8}")
    for m in rows:
        print(f"{m['case'][:41]:42}{m['gold_links']:>7}{m['pred_links']:>6}{m['page_recall']:>8.0%}"
              f"{m['page_precision']:>7.0%}{m['placement']:>7.0%}"
              f"{m['density_pred']:>6.2f}/{m['density_gold']:<5.2f}{m['jev_cost']:>8.3f}"
              + ("  !! " + m["notes"][0][:40] if m.get("notes") else ""))
    if rows:
        g = sum(m["gold_links"] for m in rows) or 1
        print(f"{'ALL (weighted by real links)':42}{sum(m['gold_links'] for m in rows):>7}"
              f"{sum(m['pred_links'] for m in rows):>6}"
              f"{sum(m['page_recall'] * m['gold_links'] for m in rows) / g:>8.0%}"
              f"{sum(m['page_precision'] * m['pred_links'] for m in rows) / max(1, sum(m['pred_links'] for m in rows)):>7.0%}"
              f"{sum(m['exact_hits'] for m in rows) / g:>7.0%}{'':>12}{sum(m['jev_cost'] for m in rows):>8.3f}")
        print("\nwhy real links were missed, all cases:")
        for why, c in reasons.most_common():
            print(f"  {c:>4}  {why}")
        out = os.path.join(root, f"summary_{label}.csv")
        keys = ["case", "gold_links", "pred_links", "page_recall", "page_precision", "placement",
                "near_placement", "exact_hits", "anchor_exact", "density_pred", "density_gold",
                "anchor_len_pred", "anchor_len_gold", "fallback_links", "jev_tokens", "jev_cost"]
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(keys + ["miss_reasons"])
            for m in rows:
                w.writerow([m.get(k) for k in keys] + [json.dumps(m.get("miss_reasons", {}))])
        print(f"\nper-case reports: tests/<case>/report_{label}.html   summary: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?", help="tests/<name>")
    ap.add_argument("--all", metavar="DIR", help="run every case under DIR (e.g. tests)")
    ap.add_argument("--only", help="with --all: comma-separated case-name prefixes")
    ap.add_argument("--label", default=time.strftime("run_%m%d_%H%M"))
    ap.add_argument("--no-anchors", action="store_true", help="don't learn anchors from the site's other posts")
    ap.add_argument("--compare", nargs="+", metavar="LABEL", help="only score these earlier runs side by side")
    ap.add_argument("--sweep", metavar="LABEL", help="replay run LABEL of every case at several thresholds (free)")
    ap.add_argument("--root", default="tests", help="with --sweep: where the cases are")
    a = ap.parse_args()
    if a.sweep:
        import score_against_gold as sg
        runs = []
        for d in sorted(os.listdir(a.root)):
            rj = os.path.join(a.root, d, f"report_{a.sweep}.json")
            if os.path.exists(rj):
                runs.append((rj, os.path.join(a.root, d)))
        if not runs:
            ap.error(f"no tests/*/report_{a.sweep}.json found")
        sg.sweep(runs)
        return
    if a.all:
        run_all(a.all, a.label, a.only, a.no_anchors)
        return
    if not a.case:
        ap.error("give a case folder or --all tests")
    case_dir = a.case.rstrip("/")
    if a.compare:
        import score_against_gold as sg
        sg.compare([os.path.join(case_dir, f"report_{l}.json") for l in a.compare], case_dir)
        return
    run_one(case_dir, a.label, a.no_anchors)


if __name__ == "__main__":
    main()
