"""
ab_compare.py - compare the current cosine cutoff vs Jev on real nodes.

Usage
-----
    # offline smoke test, no API key needed (fake Jev based on word overlap)
    python ab_compare.py sample_fixture.json --mock

    # real run
    export TYPESAFE_API_KEY=...        (Windows PowerShell: $env:TYPESAFE_API_KEY="...")
    python ab_compare.py fixtures.json

Output: a console summary + ab_results.csv. The CSV has an empty
`human_label` column. Mark each row 1 (good link) / 0 (bad link), then run
    python ab_compare.py --score ab_results.csv
to get precision for baseline vs Jev.

Building a fixture from real posts
----------------------------------
Temporarily call `record_fixture(...)` from pipeline.py right after
get_candidates() (see JEV_INTEGRATION.md, step 4). It appends one JSON
line per node to fixtures.jsonl; this script reads .json and .jsonl.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import jev_rerank as jr

BASELINE_THRESHOLD = 0.35


# --------------------------------------------------------------------------
# Fixture helpers
# --------------------------------------------------------------------------
def record_fixture(path: str, node_id: Any, node_text: str, candidates: List[Any],
                   context: Optional[str] = None, post_title: Optional[str] = None) -> None:
    """Append one node + its candidate list to a .jsonl fixture file."""
    rec = {
        "node_id": node_id,
        "post_title": post_title,
        "node_text": node_text,
        "context": context,
        "candidates": [
            {k: v for k, v in jr._cand_fields(c).items() if k != "path"} for c in candidates
        ],
    }
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def load_fixture(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        if path.endswith(".jsonl"):
            return [json.loads(line) for line in fh if line.strip()]
        return json.load(fh)


# --------------------------------------------------------------------------
# Offline mock so the script runs without a key
# --------------------------------------------------------------------------
class _Q:
    def __init__(self, kind, instructions, criteria=None):
        self.kind, self.instructions, self.criteria = kind, instructions, criteria


def _mock_factory():
    choice = lambda instructions, criteria: _Q("choice", instructions, criteria)
    noul = lambda instructions, criteria=None: _Q("noul", instructions, criteria)
    crit = lambda true, false: {"true": true, "false": false}
    return choice, noul, crit


_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("the a an of to for and or in on with how what is are your you best guide vs".split())


def _words(s: str) -> set:
    return {w for w in _WORD.findall(s.lower()) if w not in _STOP and len(w) > 2}


class MockClient:
    """Fakes Jev with word overlap. Only for checking the plumbing works."""

    def system_one(self, state, questions, model=None):
        para = _words(state["paragraph"] + " " + state.get("surrounding_text", ""))
        answers = {}
        for qid, q in questions.items():
            if q.kind == "noul":
                title = _words(q.instructions["candidate_page"]["title"])
                overlap = len(para & title) / max(1, len(title))
                answers[qid] = SimpleNamespace(noul=round(min(0.98, 0.05 + overlap), 2))
            else:
                scores = {}
                for key, desc in q.criteria.items():
                    if key == jr.NONE_KEY:
                        continue
                    t = _words(desc)
                    scores[key] = len(para & t) / max(1, len(t))
                best = max(scores.values(), default=0)
                scores[jr.NONE_KEY] = 0.6 if best < 0.34 else 0.05
                total = sum(scores.values()) or 1
                probs = {k: round(v / total, 3) for k, v in scores.items()}
                top = max(probs, key=probs.get)
                answers[qid] = SimpleNamespace(choice=top, probabilities=probs,
                                               confidence=round(probs[top], 2))
        return SimpleNamespace(answers=answers, usage=SimpleNamespace(input_tokens=0))


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------
def run(fixture_path: str, mock: bool, out_csv: str) -> None:
    records = load_fixture(fixture_path)
    client = MockClient() if mock else None
    factory = _mock_factory() if mock else None

    rows, latencies = [], []
    agree = only_base = only_jev = 0
    targets_auto = targets_review = targets_none = fallbacks = 0

    for rec in records:
        res = jr.rerank_candidates(
            rec["node_text"], rec["candidates"], context=rec.get("context"),
            post_title=rec.get("post_title"), client=client, question_factory=factory,
            use_cache=False,
        )
        latencies.append(res.latency_ms)
        t = res.target
        if t.source == "fallback":
            fallbacks += 1
        if t.candidate is None:
            targets_none += 1
        elif t.requires_review:
            targets_review += 1
        else:
            targets_auto += 1

        print(f"\n[{rec.get('node_id')}] {rec['node_text'][:90]}...")
        print(f"   target -> {t.candidate.title if t.candidate else 'NONE'} "
              f"(conf {t.confidence:.2f}, none_p {t.none_probability:.2f}, "
              f"{'REVIEW: ' + t.reason if t.requires_review else 'auto'})")

        for r in res.ranked:
            sim = float(r.similarity) if r.similarity is not None else 0.0
            base_keep = sim >= BASELINE_THRESHOLD
            jev_keep = r.decision != "drop"
            if base_keep and jev_keep:
                agree += 1
            elif base_keep:
                only_base += 1
            elif jev_keep:
                only_jev += 1
            flag = "" if base_keep == jev_keep else ("  <- baseline only" if base_keep else "  <- jev only")
            print(f"   sim {sim:.2f} | jev {r.relevance:.2f} {r.decision:<6} | "
                  f"pick {r.pick_probability:.2f} | {r.title[:60]}{flag}")
            rows.append({
                "node_id": rec.get("node_id"), "node_text": rec["node_text"][:200],
                "candidate_title": r.title, "candidate_url": r.url,
                "similarity": round(sim, 3), "baseline_keep": int(base_keep),
                "jev_relevance": round(r.relevance, 3), "jev_decision": r.decision,
                "jev_pick_prob": round(r.pick_probability, 3),
                "is_jev_target": int(t.candidate is not None and t.candidate is r),
                "human_label": "",
            })

    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["empty"])
        w.writeheader()
        w.writerows(rows)

    n = len(records)
    print("\n================ SUMMARY ================")
    print(f"nodes: {n}   candidate rows: {len(rows)}   mode: {'MOCK' if mock else 'JEV ' + jr.JEV_MODEL}")
    print(f"kept by both: {agree}   baseline only: {only_base}   jev only: {only_jev}")
    print(f"targets  auto: {targets_auto}   review: {targets_review}   none: {targets_none}")
    if fallbacks:
        print(f"WARNING: {fallbacks}/{n} nodes used the cosine fallback (Jev call failed)")
    if latencies:
        print(f"latency per node  median {statistics.median(latencies):.0f} ms   max {max(latencies):.0f} ms")
    print(f"wrote {out_csv}. Fill in human_label (1/0) then run: python ab_compare.py --score {out_csv}")
    jr.close_client()


def score(csv_path: str) -> None:
    with open(csv_path, encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["human_label"].strip() in ("0", "1")]
    if not rows:
        sys.exit("no labelled rows yet (human_label must be 0 or 1)")

    def precision(selected):
        return (sum(int(r["human_label"]) for r in selected) / len(selected)) if selected else float("nan")

    good = sum(int(r["human_label"]) for r in rows)
    base = [r for r in rows if r["baseline_keep"] == "1"]
    jev = [r for r in rows if r["jev_decision"] != "drop"]
    jev_keep = [r for r in rows if r["jev_decision"] == "keep"]
    tgt = [r for r in rows if r["is_jev_target"] == "1"]

    def recall(selected):
        return (sum(int(r["human_label"]) for r in selected) / good) if good else float("nan")

    print(f"labelled rows: {len(rows)}   good links: {good}")
    print(f"baseline (sim>={BASELINE_THRESHOLD})  kept {len(base):>4}  precision {precision(base):.2f}  recall {recall(base):.2f}")
    print(f"jev keep+review          kept {len(jev):>4}  precision {precision(jev):.2f}  recall {recall(jev):.2f}")
    print(f"jev keep only            kept {len(jev_keep):>4}  precision {precision(jev_keep):.2f}  recall {recall(jev_keep):.2f}")
    print(f"jev chosen targets       n    {len(tgt):>4}  precision {precision(tgt):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture", nargs="?", help=".json or .jsonl fixture")
    ap.add_argument("--mock", action="store_true", help="run offline with a fake Jev")
    ap.add_argument("--out", default="ab_results.csv")
    ap.add_argument("--score", metavar="CSV", help="score a labelled results CSV")
    a = ap.parse_args()
    if a.score:
        score(a.score)
    elif a.fixture:
        run(a.fixture, a.mock, a.out)
    else:
        ap.print_help()
