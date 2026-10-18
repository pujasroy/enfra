"""
score_against_gold.py - how close is our linked post to the real one?

Compares the links our pipeline produced on the Zapier "What is AI
orchestration?" post with the 45 links Zapier's own editors placed
(zapier_ground_truth_links.json, stripped out before the run).

Works on any test case (make_test_case.py / run_case.py):
    python3 score_against_gold.py --case tests/enfra-12 tests/enfra-12/report_v3.json
Without --case it uses the original Zapier files in this folder.

Input: either
  * the HTML report from run_live_demo.py  (report_zapier_jev.html), or
  * the JSON run_live_demo.py now writes next to it (report_zapier_jev.json),
    which also lets this script explain WHY each real link was missed.

    python3 score_against_gold.py report_zapier_jev.html
    python3 score_against_gold.py report_zapier_jev_v2.json
    python3 score_against_gold.py report_a.json report_b.json      # side by side

Metrics (all on internal blog links only - CTAs, #anchors, external links ignored)
  page recall       real target pages we also linked somewhere in the post
  page precision    our linked pages that are among the real targets
  placement         same page AND same paragraph as the editor
  near placement    same page, same section (H2) as the editor
  anchor match      for placement hits: exact anchor / overlapping words
  density           links per 100 words, ours vs theirs
  anchor length     average words per anchor, ours vs theirs

Precision is a floor: an editor not linking a page doesn't make our link wrong.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urldefrag, urlparse

from bs4 import BeautifulSoup

from parser import parse_post

GOLD_PATH = "zapier_ground_truth_links.json"
POOL_PATH = "zapier_full_candidate_pool.json"
LIVE_PATH = "zapier_live_content.json"
SITE = "https://zapier.com"


class Case:
    """Answer key, page titles and the stripped post - from a test case folder or the legacy Zapier files."""

    def __init__(self, case_dir: Optional[str] = None):
        global SITE
        if case_dir:
            meta = json.load(open(os.path.join(case_dir, "case.json"), encoding="utf-8"))
            seed = json.load(open(os.path.join(case_dir, "seed.json"), encoding="utf-8"))
            SITE = meta["site_url"]
            post = next(p for p in seed if int(p["id"]) == int(meta["post_id"]))
            self.before_html = post.get("content_raw", "")
            self.pool = {norm(p["url"]): {"id": int(p["id"]), "title": p["title"], "url": p["url"]}
                         for p in seed if int(p["id"]) != int(meta["post_id"])}
            self.gold = json.load(open(os.path.join(case_dir, "gold.json"), encoding="utf-8"))["original_links"]
            self.name = meta["name"]
        else:
            SITE = "https://zapier.com"
            self.before_html = json.load(open(LIVE_PATH, encoding="utf-8"))["content_html"]
            self.pool = load_pool()
            self.gold = json.load(open(GOLD_PATH, encoding="utf-8"))["original_links"]
            self.name = "zapier (legacy files)"


def norm(url: str) -> str:
    url = urldefrag(urljoin(SITE + "/", (url or "").strip()))[0]
    p = urlparse(url)
    return f"{p.netloc.lower()}{p.path.rstrip('/').lower()}"


def words(s: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9]+", (s or "").lower()))


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_pool() -> Dict[str, Dict]:
    pool = json.load(open(POOL_PATH, encoding="utf-8"))
    return {norm(p["url"]): {"id": int(p["post_id"]), "title": p["title"], "url": p["url"]} for p in pool}


def after_html_from(path: str) -> Tuple[str, Optional[Dict]]:
    if path.endswith(".json"):
        data = json.load(open(path, encoding="utf-8"))
        return data["new_html"], data
    soup = BeautifulSoup(open(path, encoding="utf-8").read(), "html.parser")
    for head in soup.select(".panel-header"):
        if head.get_text(strip=True) == "After":
            body = head.find_next_sibling(class_="panel-body")
            return body.decode_contents(), None
    sys.exit(f"{path}: couldn't find the 'After' panel - is this a run_live_demo report?")


def sections_of(nodes) -> Dict[str, int]:
    sec, out = 0, {}
    for n in nodes:
        if n.tag_name == "h2":
            sec += 1
        out[n.node_id] = sec
    return out


def predicted_links(after_html: str, pool: Dict[str, Dict], before_html: str):
    """(node_id, anchor, page_url_key) for every internal post link ADDED by the run."""
    before = {(norm(a.get("href")), a.get_text(" ", strip=True))
              for a in BeautifulSoup(before_html, "html.parser").find_all("a", href=True)}
    out = []
    for n in parse_post(after_html).nodes:
        for link in n.existing_links:
            key = norm(link.href)
            page = pool.get(key)
            if page is None or (key, link.anchor_text.strip()) in before:
                continue
            out.append((n.node_id, link.anchor_text.strip(), key))
    return out


def gold_links(nodes, gold: List[Dict], pool: Dict[str, Dict]):
    """(node_id, anchor, page_url_key) for each real link, located by its anchor text in order."""
    out, missing, cursor = [], [], 0
    for g in gold:
        key = norm(g.get("resolved_url") or g.get("href"))
        page = pool.get(key)
        if page is None:
            missing.append(g["anchor_text"])
            continue
        anchor = g["anchor_text"].strip()
        low = anchor.lower()
        hit = next((i for i in list(range(cursor, len(nodes))) + list(range(0, cursor))
                    if low and low in nodes[i].text.lower()), None)
        if hit is None:
            missing.append(anchor)
            continue
        cursor = hit
        out.append((nodes[hit].node_id, anchor, key))
    return out, missing


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def reason_group(r: str) -> str:
    return re.sub(r"'[^']*'", "<term>", re.sub(r"\d\.\d\d", "x", r.split(": ")[0]))


def score(path: str, verbose: bool = True, case_dir: Optional[str] = None) -> Dict:
    case = Case(case_dir)
    pool = case.pool

    def title(key):
        return pool.get(key, {}).get("title", key)
    before_html = case.before_html
    nodes = parse_post(before_html).nodes
    node_text = {n.node_id: n.text for n in nodes}
    node_tag = {n.node_id: n.tag_name for n in nodes}
    sec = sections_of(nodes)
    total_words = sum(len(n.text.split()) for n in nodes)

    gold, gold_missing = gold_links(nodes, case.gold, pool)
    after_html, run = after_html_from(path)
    pred = predicted_links(after_html, pool, before_html)

    gold_pages = {g[2] for g in gold}
    pred_pages = {p[2] for p in pred}
    gold_by_node_page = {(g[0], g[2]): g for g in gold}
    pred_by_node_page = {(p[0], p[2]): p for p in pred}
    exact = set(gold_by_node_page) & set(pred_by_node_page)
    near = {(gn, gp) for (gn, gp) in gold_by_node_page
            if any(pp == gp and sec[pn] == sec[gn] for (pn, pp) in pred_by_node_page)}

    anchor_exact = sum(1 for k in exact if gold_by_node_page[k][1].lower() == pred_by_node_page[k][1].lower())
    anchor_overlap = sum(1 for k in exact if words(gold_by_node_page[k][1]) & words(pred_by_node_page[k][1]))

    def avg_len(rows):
        return sum(len(r[1].split()) for r in rows) / len(rows) if rows else 0.0

    m = {
        "file": os.path.basename(path),
        "gold_links": len(gold), "pred_links": len(pred),
        "gold_unplaced": len(gold_missing),
        "page_recall": len(gold_pages & pred_pages) / len(gold_pages) if gold_pages else 0,
        "page_precision": len(gold_pages & pred_pages) / len(pred_pages) if pred_pages else 0,
        "placement": len(exact) / len(gold) if gold else 0,
        "near_placement": len(near) / len(gold) if gold else 0,
        "anchor_exact": anchor_exact, "anchor_overlap": anchor_overlap, "placement_hits": len(exact),
        "density_gold": 100 * len(gold) / total_words, "density_pred": 100 * len(pred) / total_words,
        "anchor_len_gold": avg_len(gold), "anchor_len_pred": avg_len(pred),
        "gold_on_headings": sum(1 for g in gold if node_tag[g[0]] in ("h2", "h3", "h4", "h5", "h6")),
    }

    # Why was each real link missed? Full funnel - needs the .json run file.
    KEEP = float(os.environ.get("JEV_KEEP", "0.70"))
    TERM_KEEP = float(os.environ.get("TERM_KEEP", "0.70"))
    reasons: Dict[Tuple[str, str], str] = {}
    if run and ("jev" in run):
        jev = run.get("jev", {})
        trace = run.get("term_trace", {})
        linked_elsewhere = {norm(u) for u in run.get("linked_term_urls", [])}
        shortlists = {k: {norm(u) for u in v if u} for k, v in run.get("shortlists", {}).items()}
        rejected = {(r["node_id"], norm(r.get("target_url") or "")): r["reason"] for r in run.get("rejected", [])}
        gold_anchor = {(g[0], g[2]): g[1] for g in gold}
        for (gn, gp) in gold_by_node_page:
            if (gn, gp) in exact:
                continue
            if node_tag[gn] in ("h2", "h3", "h4", "h5", "h6"):
                reasons[(gn, gp)] = "heading - not linked (JEV_LINK_HEADINGS=1 to allow)"
                continue
            anchor = gold_anchor[(gn, gp)].lower()
            terms = trace.get(gn, [])
            pos = node_text[gn].lower().find(anchor)
            over = [t for t in terms if pos >= 0 and not (t["end"] <= pos or t["start"] >= pos + len(anchor))]
            with_page = [t for t in over if gp in {norm(u) for u in t["candidates"] if u}]
            d = jev.get(gn)
            if with_page:
                fit = max({norm(k): v for k, v in t["fit"].items() if k}.get(gp, 0.0) for t in with_page)
                if fit < TERM_KEEP:
                    why = f"term - real page scored {fit:.2f} (below {TERM_KEEP:.2f})"
                elif gp in linked_elsewhere:
                    why = "term - real page passed but was linked from another paragraph"
                else:
                    why = "term - real page passed but lost to a better-scoring page / budget"
            elif over:
                why = f"term - '{over[0]['term']}' found, real page not among its candidates"
            elif d is not None and d.get("source") == "fallback":
                if shortlists and gp not in shortlists.get(str(d["section"]), set()):
                    why = "fallback - lost in Stage 1"
                elif gp not in {norm(u) for u in d["finalist_urls"] if u}:
                    why = "fallback - lost in Stage 2"
                elif (gn, gp) in rejected:
                    why = f"fallback - validator rejected MiniMax's edit: {rejected[(gn, gp)][:60]}"
                else:
                    why = "fallback - another page chosen, or MiniMax made no edit"
            else:
                why = "no term match - anchor isn't a known term for that page"
            reasons[(gn, gp)] = why

    if verbose:
        print(f"\n=== {m['file']} ===")
        print(f"links            ours {m['pred_links']:>3}   theirs {m['gold_links']:>3}"
              f"   ({m['gold_on_headings']} of theirs are on headings, which we never link)")
        print(f"page recall      {m['page_recall']:.0%}   we linked {len(gold_pages & pred_pages)} of their "
              f"{len(gold_pages)} target pages somewhere in the post")
        print(f"page precision   {m['page_precision']:.0%}   of our {len(pred_pages)} pages, that many are theirs too")
        print(f"placement        {m['placement']:.0%}   same page + same paragraph ({len(exact)})")
        print(f"near placement   {m['near_placement']:.0%}   same page + same section")
        print(f"anchor match     {anchor_exact}/{len(exact)} exact, {anchor_overlap}/{len(exact)} overlapping words")
        print(f"density          ours {m['density_pred']:.2f} vs theirs {m['density_gold']:.2f} links per 100 words")
        print(f"anchor length    ours {m['anchor_len_pred']:.1f} vs theirs {m['anchor_len_gold']:.1f} words")

    rows = []
    for (gn, gp), g in sorted(gold_by_node_page.items(), key=lambda kv: int(kv[0][0][1:])):
        p = pred_by_node_page.get((gn, gp))
        rows.append({"type": "HIT" if p else "MISS", "node": gn, "section": sec[gn],
                     "gold_anchor": g[1], "our_anchor": p[1] if p else "",
                     "page": title(gp), "why_missed": reasons.get((gn, gp), "") if not p else "",
                     "paragraph": node_text[gn][:140]})
    for (pn, pp), p in sorted(pred_by_node_page.items(), key=lambda kv: int(kv[0][0][1:])):
        if (pn, pp) in gold_by_node_page:
            continue
        kind = "EXTRA (page is theirs, other paragraph)" if pp in gold_pages else "EXTRA"
        rows.append({"type": kind, "node": pn, "section": sec[pn], "gold_anchor": "",
                     "our_anchor": p[1], "page": title(pp), "why_missed": "",
                     "paragraph": node_text[pn][:140]})
    out_csv = os.path.splitext(path)[0] + "_score.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["type"])
        w.writeheader()
        w.writerows(rows)
    if verbose:
        if reasons:
            from collections import Counter
            print(f"why real links were missed ({len(reasons)}):")
            for why, c in Counter(reason_group(r) for r in reasons.values()).most_common():
                print(f"  {c:>3}  {why}")
        print(f"row-by-row detail: {out_csv}")
    m["csv"] = out_csv
    from collections import Counter as _C
    m["miss_reasons"] = dict(_C(reason_group(r) for r in reasons.values()))
    m["exact_hits"] = len(exact)
    return m


def compare(paths: List[str], case_dir: Optional[str] = None) -> List[Dict]:
    results = [score(p, case_dir=case_dir) for p in paths]
    if len(results) > 1:
        keys = [("page_recall", "page recall", "%"), ("page_precision", "page precision", "%"),
                ("placement", "placement", "%"), ("near_placement", "near placement", "%"),
                ("anchor_exact", "exact anchors", "n"),
                ("pred_links", "links", "n"), ("density_pred", "links/100 words", "f"),
                ("anchor_len_pred", "anchor words", "f")]
        print("\n=== side by side ===")
        print(f"{'':18}" + "".join(f"{r['file'][:24]:>26}" for r in results))
        for k, label, fmt in keys:
            cells = []
            for r in results:
                v = r[k]
                cells.append(f"{v:.0%}" if fmt == "%" else f"{v:.2f}" if fmt == "f" else str(v))
            print(f"{label:18}" + "".join(f"{c:>26}" for c in cells))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="report .html or run .json")
    ap.add_argument("--case", help="test case folder (default: the original Zapier files)")
    a = ap.parse_args()
    compare(a.runs, a.case)


if __name__ == "__main__":
    main()
