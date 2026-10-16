"""
eval_jev_zapier.py - does Jev beat the cosine cutoff on REAL ground truth?

Uses the Zapier "What is AI orchestration?" test you already built:
  zapier_live_content.json        the article with its /blog/ links stripped
  zapier_ground_truth_links.py    (JSON) the links that were stripped
  zapier_full_candidate_pool.json the 4,227-post Zapier blog inventory

For every node that originally carried a link, we know which page it
pointed to. So we can measure, per node:
  * baseline   - candidates.py as configured today (score >= 0.30, top 15)
  * loose      - wider retrieval handed to Jev (score >= 0.15, top 30)
  * jev        - survivors of Jev's Noul pass (keep + review), and Jev's
                 single chosen target from the Choice pass

Metrics
  recall   share of ground-truth targets still present in the list
  size     average list length (smaller = less noise for the LLM)
  top-1    is the #1 pick (baseline: highest score, jev: chosen target)
           one of the node's real targets?

Precision here is a LOWER BOUND: the original author linked one page per
phrase, but other candidates can be perfectly good links too.

Candidate pages are scored on their slug-derived titles only (no LLM page
summaries), so this doesn't fire thousands of Groq/Gemini summary calls.
Both baseline and Jev see exactly the same candidates, so the comparison
is fair.

Run (from this folder, in your normal terminal):
    python3 eval_jev_zapier.py --mock --limit 5   # plumbing check, no key
    python3 eval_jev_zapier.py                    # real Jev (TYPESAFE_API_KEY in env or .env)

First real run embeds all 4,227 titles once (a minute or two); they're
cached in embedding_cache.json after that.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import time
from typing import Dict, List, Set


def _load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

import candidates  # noqa: E402  (after .env so env-driven settings apply)
import jev_rerank as jr  # noqa: E402
from parser import parse_post  # noqa: E402

BASELINE_MIN = candidates.MIN_SIMILARITY  # 0.30 unless overridden by env
BASELINE_TOP_K = candidates.DEFAULT_TOP_K  # 15 unless overridden by env

LIVE_PATH = "zapier_live_content.json"
GT_PATH = "zapier_ground_truth_links.py"  # JSON despite the extension
POOL_PATH = "zapier_full_candidate_pool.json"


def _norm(url: str) -> str:
    return (url or "").strip().lower().rstrip("/")


class PoolWP:
    """Just enough of WordPressClient for candidates._score_all_pages."""

    def __init__(self, pages: List[Dict]):
        self._pages = pages

    def list_candidate_pages(self) -> List[Dict]:
        return self._pages


def load_data():
    live = json.load(open(LIVE_PATH, encoding="utf-8"))
    gt = json.load(open(GT_PATH, encoding="utf-8"))
    pool = json.load(open(POOL_PATH, encoding="utf-8"))

    pages, titles, by_url = [], {}, {}
    for p in pool:
        pid = int(p["post_id"])
        # content/excerpt left empty on purpose: title-only scoring, no summaries
        pages.append({"id": pid, "url": p["url"], "content": "", "excerpt": ""})
        titles[pid] = p["title"]
        by_url[_norm(p["url"])] = pid
    return live, gt, PoolWP(pages), titles, by_url


def map_ground_truth(nodes, gt_links, by_url):
    """node_id -> set of target post ids, walking links in document order."""
    targets: Dict[str, Set[int]] = {}
    unmatched_anchor, not_in_pool = [], []
    cursor = 0
    for link in gt_links:
        pid = by_url.get(_norm(link.get("resolved_url") or link.get("href")))
        if pid is None:
            not_in_pool.append(link["anchor_text"])
            continue
        anchor = link["anchor_text"].strip().lower()
        hit = None
        for i in list(range(cursor, len(nodes))) + list(range(0, cursor)):
            if anchor and anchor in nodes[i].text.lower():
                hit = i
                break
        if hit is None:
            unmatched_anchor.append(link["anchor_text"])
            continue
        cursor = hit
        targets.setdefault(nodes[hit].node_id, set()).add(pid)
    return targets, unmatched_anchor, not_in_pool


# --------------------------------------------------------------------------
# Offline stand-ins (only with --fake-embed / --mock)
# --------------------------------------------------------------------------
def _fake_embed(text: str) -> tuple:
    vec = [0.0] * 256
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        vec[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1.0
    n = sum(v * v for v in vec) ** 0.5 or 1.0
    return tuple(v / n for v in vec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="fake Jev (offline plumbing check)")
    ap.add_argument("--fake-embed", action="store_true", help="fake embeddings (offline plumbing check)")
    ap.add_argument("--limit", type=int, default=0, help="only evaluate the first N linked nodes")
    ap.add_argument("--loose-min", type=float, default=0.15, help="retrieval floor for Jev's input")
    ap.add_argument("--recall-k", type=int, default=30, help="how many candidates Jev sees per node")
    ap.add_argument("--out", default="jev_eval_zapier.json")
    a = ap.parse_args()

    # Title-only scoring: never call the page summarizer LLM in this eval.
    candidates.get_or_generate_summary = (
        lambda post_id, title, content_html, wp_fallback_excerpt="": wp_fallback_excerpt
    )
    if a.fake_embed:
        candidates._embed_cached = _fake_embed

    client = factory = None
    if a.mock:
        import ab_compare
        client, factory = ab_compare.MockClient(), ab_compare._mock_factory()
    elif not os.getenv("TYPESAFE_API_KEY"):
        raise SystemExit("TYPESAFE_API_KEY not set (put it in .env), or use --mock")

    live, gt, wp, titles, by_url = load_data()
    nodes = parse_post(live["content_html"]).nodes
    targets, unmatched, not_in_pool = map_ground_truth(nodes, gt["original_links"], by_url)
    node_by_id = {n.node_id: n for n in nodes}
    eval_ids = [n.node_id for n in nodes if n.node_id in targets]
    if a.limit:
        eval_ids = eval_ids[: a.limit]

    print(f"article: {live.get('title')}   nodes: {len(nodes)}")
    print(f"ground-truth links: {len(gt['original_links'])}   in pool: "
          f"{len(gt['original_links']) - len(not_in_pool)}   anchor not found: {len(unmatched)}")
    print(f"evaluating {len(eval_ids)} linked nodes against {len(titles)} candidate pages")
    print(f"baseline = score >= {BASELINE_MIN}, top {BASELINE_TOP_K}   |   "
          f"jev input = score >= {a.loose_min}, top {a.recall_k}   |   "
          f"mode: {'MOCK' if a.mock else 'JEV ' + jr.JEV_MODEL}{' + fake embeddings' if a.fake_embed else ''}\n")

    agg = {k: [] for k in ("gt", "base_hit", "loose_hit", "jev_hit", "keep_hit",
                           "base_size", "loose_size", "jev_size", "keep_size",
                           "base_top1", "jev_top1", "jev_none", "latency")}
    per_node = []
    t_start = time.perf_counter()

    for nid in eval_ids:
        node = node_by_id[nid]
        gold = targets[nid]
        scored = candidates._score_all_pages(node, wp, titles, all_nodes_in_order=nodes)
        scored.sort(reverse=True, key=lambda s: s[0])

        base = [s for s in scored if s[0] >= BASELINE_MIN][:BASELINE_TOP_K]
        loose = [s for s in scored if s[0] >= a.loose_min][: a.recall_k]
        loose_cands = [
            {"target_post_id": pid, "title": title, "url": url, "excerpt": "", "score": round(sc, 4)}
            for sc, pid, title, url, _ in loose
        ]

        res = jr.rerank_candidates(
            node.text, loose_cands,
            context=candidates._context_window_text(node, nodes),
            post_title=live.get("title"),
            client=client, question_factory=factory, use_cache=False,
        )
        if res.target.source == "fallback":
            raise SystemExit("Jev call failed and fell back to cosine - see the warning above.")

        base_ids = [s[1] for s in base]
        loose_ids = [c["target_post_id"] for c in loose_cands]
        jev_ids = [r.post_id for r in res.survivors]
        keep_ids = [r.post_id for r in res.ranked if r.decision == "keep"]
        tgt = res.target.candidate.post_id if res.target.candidate else None

        def hits(ids):
            return len(gold & set(ids))

        agg["gt"].append(len(gold))
        agg["base_hit"].append(hits(base_ids))
        agg["loose_hit"].append(hits(loose_ids))
        agg["jev_hit"].append(hits(jev_ids))
        agg["keep_hit"].append(hits(keep_ids))
        agg["base_size"].append(len(base_ids))
        agg["loose_size"].append(len(loose_ids))
        agg["jev_size"].append(len(jev_ids))
        agg["keep_size"].append(len(keep_ids))
        agg["base_top1"].append(int(bool(base_ids) and base_ids[0] in gold))
        agg["jev_top1"].append(int(tgt in gold))
        agg["jev_none"].append(int(tgt is None))
        agg["latency"].append(res.latency_ms)

        gold_titles = [titles[g] for g in gold]
        gold_rel = {r.post_id: (round(r.relevance, 2), r.decision) for r in res.ranked if r.post_id in gold}
        print(f"[{nid}] {node.text[:80]!r}")
        print(f"    gold: {gold_titles}")
        print(f"    baseline: {hits(base_ids)}/{len(gold)} in list of {len(base_ids)}, "
              f"top1={'HIT' if agg['base_top1'][-1] else titles.get(base_ids[0], '-') if base_ids else '-'}")
        print(f"    jev:      {hits(jev_ids)}/{len(gold)} survive of {len(loose_ids)} -> {len(jev_ids)}, "
              f"gold scored {gold_rel or 'not retrieved'}, "
              f"target={'HIT' if agg['jev_top1'][-1] else (titles.get(tgt) if tgt else 'NONE')} "
              f"(conf {res.target.confidence:.2f}{', review' if res.target.requires_review else ''})")

        per_node.append({
            "node_id": nid, "text": node.text, "gold": sorted(gold), "gold_titles": gold_titles,
            "baseline": base_ids, "loose": loose_ids, "jev_survivors": jev_ids, "jev_keep": keep_ids,
            "jev_target": tgt, "jev_target_confidence": res.target.confidence,
            "jev_requires_review": res.target.requires_review,
            "jev_scores": [{"post_id": r.post_id, "title": r.title, "sim": r.similarity,
                            "relevance": r.relevance, "pick": r.pick_probability,
                            "decision": r.decision} for r in res.ranked],
        })

    gt_total = sum(agg["gt"]) or 1
    n = len(eval_ids) or 1

    def rec(k):
        return sum(agg[k]) / gt_total

    def prec(hit_k, size_k):
        size = sum(agg[size_k])
        return sum(agg[hit_k]) / size if size else float("nan")

    def avg(k):
        return sum(agg[k]) / n

    print("\n=================== RESULTS ===================")
    print(f"{'':22}{'recall':>8}{'avg size':>10}{'precision*':>12}")
    print(f"{'baseline (today)':22}{rec('base_hit'):>8.2f}{avg('base_size'):>10.1f}{prec('base_hit','base_size'):>12.2f}")
    print(f"{'loose (jev input)':22}{rec('loose_hit'):>8.2f}{avg('loose_size'):>10.1f}{prec('loose_hit','loose_size'):>12.2f}")
    print(f"{'jev keep+review':22}{rec('jev_hit'):>8.2f}{avg('jev_size'):>10.1f}{prec('jev_hit','jev_size'):>12.2f}")
    print(f"{'jev keep only':22}{rec('keep_hit'):>8.2f}{avg('keep_size'):>10.1f}{prec('keep_hit','keep_size'):>12.2f}")
    print(f"\ntop-1 accuracy   baseline #1 score: {avg('base_top1'):.2f}   jev chosen target: {avg('jev_top1'):.2f}"
          f"   (jev said none on {sum(agg['jev_none'])}/{len(eval_ids)} nodes)")
    if agg["latency"]:
        print(f"jev latency per node: median {statistics.median(agg['latency']):.0f} ms, "
              f"max {max(agg['latency']):.0f} ms   total run {time.perf_counter() - t_start:.0f}s")
    print("* precision is a lower bound - other candidates may also be valid links")

    json.dump({"settings": vars(a) | {"baseline_min": BASELINE_MIN, "baseline_top_k": BASELINE_TOP_K,
                                      "jev_model": jr.JEV_MODEL},
               "unmatched_anchors": unmatched, "not_in_pool": not_in_pool,
               "nodes": per_node},
              open(a.out, "w", encoding="utf-8"), indent=2, default=str)
    print(f"details written to {a.out}")
    jr.close_client()


if __name__ == "__main__":
    main()
