"""
run_new_posts.py - does a refresh wire a NEWLY PUBLISHED page into its cluster?
================================================================================

WHAT IT TESTS
  The core job of a refresh: a page is published, the user refreshes an older post of the
  same cluster, and the older post should now link to it (and to its hub).

  For every test case (tests/<case>/, see TESTING.md):
    1  take the editors' real links from the post to pages in the post's OWN subtopic(s)
       of the topic map - those are the cluster links an editor actually made
    2  pretend those pages were just published: remove them from a copy of the map
    3  refresh the post (TOPIC_PIPELINE=1): the engine places the "new" pages back into the
       map (topic_maps.place_pages) and runs the cluster step (cluster_linker.py)
    4  score: was each page placed back in the post's cluster? did the post link it? in the
       same paragraph as the editor?

    python3 topic_engine.py import-test-maps     # once, if the test maps aren't there yet
    python3 run_new_posts.py                     # every case
    python3 run_new_posts.py --only frase,zapier

WRITES
  tests/<case>/report_newpost.html / .json / _score.csv   (like run_case.py, label "newpost")
  tests/summary_newpost.csv                               one row per (case, page)
The real map is never changed: the run uses a copy in a temporary folder.
Costs a normal run per case (Jev + MiniMax), plus a little for placing the pages again.
"""
from __future__ import annotations

import _paths  # noqa: F401  (finds the shared core/ folder)
import argparse
import copy
import csv
import json
import os
import shutil
import tempfile
from urllib.parse import urlparse

import run_case                    # loads .env
import score_against_gold as sg
import topic_engine as tg
import topic_maps as tm
from parser import parse_post


def cluster_gold(case_dir: str, m: dict):
    """(post's subtopics, [(gold node, anchor, page url, page's subtopics)]) for links into the post's own subtopics."""
    case = sg.Case(case_dir)
    meta = json.load(open(os.path.join(case_dir, "case.json"), encoding="utf-8"))
    row_of = {tg.norm_url(r[1]): i for i, r in enumerate(m["pages"])}
    seed = json.load(open(os.path.join(case_dir, "seed.json"), encoding="utf-8"))
    post_url = next(p["url"] for p in seed if int(p["id"]) == int(meta["post_id"]))
    pi = row_of.get(tg.norm_url(post_url))
    if pi is None:
        return None, []
    subs = set(m["pages"][pi][4])
    gold, _ = sg.gold_links(parse_post(case.before_html).nodes, case.gold, case.pool)
    out, seen = [], set()
    for nid, anchor, key in gold:
        url = (case.pool.get(key) or {}).get("url") or key
        ri = row_of.get(tg.norm_url(url))
        if ri is None or ri == pi or key in seen:
            continue
        if subs & set(m["pages"][ri][4]):
            seen.add(key)
            out.append((nid, anchor, url, sorted(m["pages"][ri][4])))
    return subs, out


def pretend_new(m: dict, urls) -> dict:
    """A copy of the map without these pages (as if they were published after it was built)."""
    gone = {tg.norm_url(u) for u in urls}
    keep = [i for i, r in enumerate(m["pages"]) if tg.norm_url(r[1]) not in gone]
    out = copy.deepcopy(m)
    out["pages"] = [m["pages"][i] for i in keep]
    if m.get("roles"):
        out["roles"] = [m["roles"][i] for i in keep]
    out.pop("updates", None)
    return out


def run(root: str, only=None):
    cases = sorted(d for d in (os.path.join(root, x) for x in os.listdir(root))
                   if os.path.exists(os.path.join(d, "case.json")))
    if only:
        cases = [c for c in cases if any(os.path.basename(c).startswith(o) for o in only.split(","))]
    real_dir = tm.MAPS_DIR
    tmp = tempfile.mkdtemp(prefix="newpost_maps_")
    tg.ON = True                                   # the same as TOPIC_PIPELINE=1
    rows = []
    try:
        for case_dir in cases:
            meta = json.load(open(os.path.join(case_dir, "case.json"), encoding="utf-8"))
            host = urlparse(meta["site_url"]).netloc.lower()
            tm.MAPS_DIR = real_dir
            m = tm.load_map(host)
            if m is None:
                print(f"-- {meta['name']}: no topic map for {host} (python3 topic_engine.py import-test-maps)")
                continue
            subs, targets = cluster_gold(case_dir, m)
            if subs is None:
                print(f"-- {meta['name']}: the post isn't in the map")
                continue
            if not targets:
                print(f"-- {meta['name']}: the editors made no links into the post's own subtopic(s)")
                continue
            names = ", ".join(m["topics"][s]["name"] for s in sorted(subs))
            print(f"\n== {meta['name']}: post in [{names}]; {len(targets)} editor link(s) into it, "
                  f"pretending those pages are new")
            tm.MAPS_DIR = tmp
            tm._save(os.path.join(tm._dir(host), "map.json"), pretend_new(m, [t[2] for t in targets]))
            run_case.run_one(case_dir, "newpost", verbose=False)
            placed = tm.load_map(host)
            row_of = {tg.norm_url(r[1]): r for r in placed["pages"]}
            res = json.load(open(os.path.join(case_dir, "report_newpost.json"), encoding="utf-8"))
            case = sg.Case(case_dir)
            pred = sg.predicted_links(res["new_html"], case.pool, case.before_html)
            pred_nodes = {}
            for nid, anchor, key in pred:
                url = (case.pool.get(key) or {}).get("url") or key
                pred_nodes.setdefault(tg.norm_url(url), []).append((nid, anchor))
            status = {tg.norm_url(t["url"]): t for t in res.get("cluster", {}).get("targets", [])}
            for nid, anchor, url, orig_subs in targets:
                r = row_of.get(tg.norm_url(url))
                new_subs = set(r[4]) if r else set()
                got = pred_nodes.get(tg.norm_url(url), [])
                st = status.get(tg.norm_url(url), {})
                rows.append({"case": meta["name"], "page": url, "editor_anchor": anchor,
                             "placed_in_cluster": bool(new_subs & subs),
                             "placed_in": "; ".join(placed["topics"][s]["name"] for s in sorted(new_subs)),
                             "cluster_status": st.get("status", "not chosen"), "fit": st.get("fit", ""),
                             "linked": bool(got), "same_paragraph": any(n == nid for n, _ in got),
                             "our_anchor": "; ".join(a for _, a in got)})
                x = rows[-1]
                print(f"   {'PLACED' if x['placed_in_cluster'] else 'moved '} {'LINKED' if x['linked'] else 'missed'}"
                      f"{' same para' if x['same_paragraph'] else ''}  [{x['cluster_status']}]  {url}"
                      + (f"  -> '{x['our_anchor']}'" if x["our_anchor"] else ""))
            print(f"   cluster: {res.get('cluster', {}).get('note', '')}")
    finally:
        tm.MAPS_DIR = real_dir
        shutil.rmtree(tmp, ignore_errors=True)
    if not rows:
        return
    n = len(rows)
    print("\n" + "=" * 80)
    print(f"{n} newly published cluster pages across {len({r['case'] for r in rows})} posts")
    print(f"  placed back in the post's cluster  {sum(r['placed_in_cluster'] for r in rows):>3} / {n}")
    print(f"  linked from the post               {sum(r['linked'] for r in rows):>3} / {n}")
    print(f"  ... in the editor's paragraph      {sum(r['same_paragraph'] for r in rows):>3} / {n}")
    by = {}
    for r in rows:
        by[r["cluster_status"]] = by.get(r["cluster_status"], 0) + 1
    print("  cluster step said: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
    out = os.path.join(root, "summary_newpost.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nper page: {out}    reports: tests/<case>/report_newpost.html "
          f"(label the extra links in report_newpost_labels.csv for true precision)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="tests")
    ap.add_argument("--only", help="comma-separated case-name prefixes")
    a = ap.parse_args()
    run(a.root, a.only)
