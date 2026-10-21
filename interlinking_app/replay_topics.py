"""
replay_topics.py - measure topic order on saved test runs, for free.
====================================================================

WHERE IT SITS
  A test tool for topic_engine.py. It re-runs link selection from the Jev scores saved
  in each case's report (no new term calls) twice - today's word links vs. topic order
  (first plain mention of a subtopic -> its introduction page) - and compares both with
  the editors' links. Page roles cost one cheap Jev question per page, once per site.

    python3 topic_engine.py import-test-maps   # once: the topic test's maps -> the engine
    python3 replay_topics.py                   # the comparison
"""
from __future__ import annotations

import _paths  # noqa: F401  (finds the shared core/ folder)
import data_dir
import json
import os
from collections import defaultdict
from urllib.parse import urlparse

import jev_linker as jl
import score_against_gold as sg
import term_linker as tl
import topic_engine as tg
import topic_experiment as te
import topic_maps as tm
from inventory import Page
from parser import parse_post

RUNS = [  # (case, run with saved Jev scores, labels file)
    ("tests/zapier-ai-orchestration", "report_v4b.json", "report_v4b_labels.csv"),
    ("tests/frase-at-is-generative-engine-optimization-geo", "report_v1.json", "report_v1_labels.csv"),
    ("tests/frase-blog-mcp-servers-for-seo", "report_v1.json", "report_v1_labels.csv"),
    ("tests/backlinko-advanced-seo", "report_v6.json", None),
    ("tests/backlinko-ecommerce-seo-audit", "report_v6.json", None),
    ("tests/enfra-seo-client-reporting", "report_v5.json", None),
    (data_dir.path("runs", "20261020-161501_enfra-ai_blog-content-brief-vs-content-outline"), "report_web.json", None),
    (data_dir.path("runs", "20261020-160745_www-frase-io_blog-what-is-webmcp"), "report_web.json", None),
]


class _Inv:
    def __init__(self, pages):
        self.pages = pages

    def get(self, pid):
        return self.pages.get(pid)


def _roles(host: str, jev) -> dict:
    m = tm.load_map(host)
    if m is None:
        raise SystemExit(f"no topic map for {host}: run  python3 topic_engine.py import-test-maps  first")
    if not m.get("roles"):
        print(f"  giving {len(m['pages']):,} {host} pages a role (once, Jev)...")
        m["roles"] = tg.assign_roles(m, jev)
        tm._save(os.path.join(tm._dir(host), "map.json"), m)
    return m


def run_case(cd, rj, lab, m, on: bool):
    run = json.load(open(os.path.join(cd, rj), encoding="utf-8"))
    case = sg.Case(cd)
    nodes = parse_post(case.before_html).nodes
    keys = list(case.pool)
    idx = {k: i for i, k in enumerate(keys)}
    inv = _Inv({i: Page(i, case.pool[k]["url"], case.pool[k]["title"]) for i, k in enumerate(keys)})
    st = tg.SiteTopics(m, inv)
    order = {n.node_id: i for i, n in enumerate(nodes)}
    found = []
    for nid, terms in run.get("term_trace", {}).items():
        for t in terms:
            fits = {}
            for u, f in t["fit"].items():
                if u:
                    k = sg.canon(case.pool, sg.norm(u))
                    if k in idx:
                        fits[idx[k]] = max(f, fits.get(idx[k], 0))
            if t.get("choice") == "none" and t.get("choice_conf", 0) >= 0.6:
                fits = {p: f for p, f in fits.items() if f >= 0.85}
            if not fits:
                continue
            pid, f = max(fits.items(), key=lambda kv: kv[1])
            if f < tl.TERM_KEEP:
                continue
            found.append(tl.TermLink(nid, t["term"], t["start"], inv.get(pid), f, 0.0, dict(fits)))
    before = {id(t): t.page.id for t in found}
    moved = tg.topic_order(found, st, order, inv) if on else 0
    words = sum(len(n.text.split()) for n in nodes if n.tag_name not in jl.HEADING_TAGS)
    opening, intro = tl.post_layout([n for n in nodes if jl.is_linkable(n) or n.tag_name in jl.HEADING_TAGS])
    chosen = tl.select_links(found, order, max(1, -(-int(words) // 100)), crowd=tl.Crowding(nodes, on=None),
                             opening=opening, intro=intro, layout=tl.block_layout(nodes))
    gold, _ = sg.gold_links(nodes, case.gold, case.pool)
    gold_pages = {idx[g[2]] for g in gold if g[2] in idx}
    gold_at = {(g[0], idx[g[2]]) for g in gold if g[2] in idx}
    labels = {}
    if lab and os.path.exists(os.path.join(cd, lab)):
        labels = {(r["node"], idx.get(ck)): r["label"] for r, ck in te.labelled_links(cd, lab, case)}
    good = bad = 0
    for c in chosen if labels else ():          # true precision: only posts with labelled links
        if c.page.id in gold_pages or labels.get((c.node_id, c.page.id)) == "good":
            good += 1
        elif labels.get((c.node_id, c.page.id)) == "bad":
            bad += 1
    switches = []
    for t in chosen:
        if before.get(id(t), t.page.id) != t.page.id:
            switches.append((t.anchor, inv.get(before[id(t)]).title, t.page.title,
                             "editor's page" if t.page.id in gold_pages else
                             ("was the editor's page" if before[id(t)] in gold_pages else "")))
    return {"links": len(chosen), "hit": len({c.page.id for c in chosen} & gold_pages), "gold": len(gold_pages),
            "exact": len({(c.node_id, c.page.id) for c in chosen} & gold_at), "good": good, "bad": bad,
            "moved": moved, "switches": switches}


def main():
    jev = jl.JevClient()
    maps = {}
    for cd, _, _ in RUNS:
        host = urlparse(json.load(open(os.path.join(cd, "case.json")))["site_url"]).netloc.lower()
        if host not in maps:
            maps[host] = _roles(host, jev)
    jev.close()
    print(f"\n{'':24}{'links':>6}{'recall':>8}{'exact spot':>12}{'true precision':>17}")
    tot = {}
    for on in (False, True):
        T = defaultdict(int)
        sw = []
        for cd, rj, lab in RUNS:
            host = urlparse(json.load(open(os.path.join(cd, "case.json")))["site_url"]).netloc.lower()
            r = run_case(cd, rj, lab, maps[host], on)
            for k in ("links", "hit", "gold", "exact", "good", "bad"):
                T[k] += r[k]
            sw += [(os.path.basename(cd)[:30],) + s for s in r["switches"]]
        tot[on] = T
        print(f"{'topic order ' + ('ON' if on else 'off (today)'):24}{T['links']:>6}{T['hit'] / T['gold']:>8.0%}"
              f"{T['exact']:>12}{T['good']:>8}/{T['good'] + T['bad']} = {T['good'] / max(1, T['good'] + T['bad']):.0%}")
    print(f"\nfirst mentions moved to the topic's introduction page ({len(sw)}):")
    for post, anchor, was, now, note in sw:
        print(f"  {post:30} \"{anchor}\": {was[:40]}  ->  {now[:40]}  {note}")


if __name__ == "__main__":
    main()
