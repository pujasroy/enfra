"""
build_topic_map.py - turn the topic test's results into data for the map viewer.
=================================================================================

Reads topic_test/ (from topic_experiment.py) and writes topic_map/data.js, which
topic_map/index.html draws. Free: reads files only.

    python3 build_topic_map.py     # then open topic_map/index.html
"""
from __future__ import annotations

import _paths  # noqa: F401  (finds the shared core/ folder)
import glob
import json
import os

import jev_linker as jl
import page_types
import score_against_gold as sg
import topic_experiment as te
from parser import parse_post

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "topic_map", "data.js")
MIN_SCORE = 0.5   # scores below this (close to "absent") are left out to keep the file small


def _scores(sc):
    """{'S12': 2.1, 'B3': 1.4} -> {'s': {12: 2.1}, 'b': {3: 1.4}}"""
    out = {"s": {}, "b": {}}
    for q, v in (sc or {}).items():
        if v >= MIN_SCORE:
            out["s" if q.startswith("S") else "b"][int(q[1:])] = round(v, 2)
    return out


def build():
    sites, posts = {}, []
    for case_dir, labels_file in te.POSTS:
        name = os.path.basename(case_dir.rstrip("/"))
        post = te.load(os.path.join(te.OUT, "posts", f"{name}.json"))
        if not post:
            continue
        site = te.site_of(case_dir)
        if site not in sites:
            topics = te.load(os.path.join(te.OUT, site, "topics.json"))
            pages = te.load(os.path.join(te.OUT, site, "pages.json"))["pages"]
            meta = te.site_pages(site)
            bidx = {b: i for i, b in enumerate(topics["broad"])}
            plist, pindex = [], {}
            for k, p in pages.items():
                pindex[k] = len(plist)
                m = meta.get(k, {})
                plist.append([p["title"], m.get("url", "https://" + k), page_types.label(m.get("type")) or "",
                              [bidx[b] for b in p["broad"] if b in bidx], p["subs"]])
            sites[site] = {
                "name": site,
                "broad": topics["broad"],
                "topics": [{"name": t["name"], "broad": bidx[t["broad"]], "about": t.get("about", ""),
                            "not_for": t.get("not_for", "")} for t in topics["topics"]],
                "pages": plist,
                "_index": pindex,
            }
        S = sites[site]
        case = sg.Case(os.path.join(HERE, case_dir))
        nodes = parse_post(case.before_html).nodes
        sections = jl.build_sections(nodes)

        def page_of(canon_key):
            for k, p in case.pool.items():
                if p.get("canon", k) == canon_key and k in S["_index"]:
                    return S["_index"][k]
            return S["_index"].get(canon_key)

        paras, para_of = [], {}
        for si, s in enumerate(sections):
            for n in s["nodes"]:
                if n.node_id in post["scores"]["paragraph"]:
                    para_of[n.node_id] = len(paras)
                    paras.append({"id": n.node_id, "sec": si, "tag": n.tag_name, "text": n.text[:320],
                                  **_scores(post["scores"]["paragraph"][n.node_id])})
        gold, _ = sg.gold_links(nodes, case.gold, case.pool)
        node_sec = post["node_section"]

        def where(nid):
            return {"node": nid, "para": para_of.get(nid), "sec": node_sec.get(nid)}

        g = [{"anchor": a, "page": page_of(ck), **where(nid)} for nid, a, ck in gold]

        labs = []
        if labels_file and os.path.exists(os.path.join(HERE, case_dir, labels_file)):
            for r, ck in te.labelled_links(case_dir, labels_file, case):
                labs.append({"label": r["label"], "anchor": r["our_anchor"], "page": page_of(ck),
                             "note": r.get("note", ""), **where(r["node"])})

        ours, ours_from = [], ""
        reports = sorted(glob.glob(os.path.join(HERE, case_dir, "report_v*.json"))) + \
            sorted(glob.glob(os.path.join(HERE, case_dir, "report_web.json")))
        if reports:
            ours_from = os.path.basename(reports[-1])
            for e in te.load(reports[-1], {}).get("edits", []):
                if e.get("operation") == "INJECTION" and e.get("href"):
                    k = te.key(e["href"])
                    ck = case.pool.get(k, {}).get("canon", k)
                    ours.append({"anchor": e["anchor"], "page": page_of(ck), **where(e["node_id"])})

        seed = te.load(os.path.join(HERE, case_dir, "seed.json"), [])
        meta = te.load(os.path.join(HERE, case_dir, "case.json"))
        me = next((p for p in seed if int(p["id"]) == int(meta["post_id"])), {})
        posts.append({
            "id": name, "site": site, "title": post["title"], "url": me.get("url", ""),
            "post": _scores(post["scores"]["post"]["post"]),
            "sections": [{"h": s["heading"], **_scores(post["scores"]["section"].get(f"s{si}"))}
                         for si, s in enumerate(sections)],
            "paras": paras, "gold": g, "labels": labs, "ours": ours, "ours_from": ours_from,
            "labels_from": labels_file or "",
        })
    for s in sites.values():
        s.pop("_index")
    data = {"sites": sites, "posts": posts,
            "cost": "Jev $0.91 for the whole test (sorting $0.37, scoring $0.54)"}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("// built by build_topic_map.py from topic_test/ - rebuild after a new run\n")
        f.write("window.TOPIC_DATA = ")
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")
    print(f"wrote {OUT}: {len(sites)} sites, {len(posts)} posts, {os.path.getsize(OUT) / 1e6:.1f} MB")


if __name__ == "__main__":
    build()
