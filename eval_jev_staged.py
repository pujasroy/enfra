"""
eval_jev_staged.py - Jev-only candidate narrowing, tested on the Zapier set.

No embeddings, no MiniLM. Jev narrows the full inventory per node in stages:

  Stage 1  per SECTION (each H2 starts one; text before the first H2 is the
           intro section): the section text vs the WHOLE inventory, split
           into groups of <=250 pages (one Choice question per group).
           Keep the top pages of each group -> section shortlist (~150).
  Stage 2  per LINKABLE NODE: one Choice over its section's shortlist
           -> top ~10 finalists.
  Stage 3  per LINKABLE NODE: one Noul (yes/no relevance) per finalist +
           one Choice over finalists + "none" -> final target or none.

Linkable = every parsed node except headings and CTAs (intros ARE linkable).

What it reports
  * recall at each stage, against the real links Zapier's editors placed
    (zapier_ground_truth_links.json): did the real target survive?
  * final-pick accuracy on linked nodes
  * REAL input tokens per stage from Jev's `usage`, cost per post, and a
    projection of cost per post / per month across inventory sizes.

Usage (from this folder):
    python3 eval_jev_staged.py --mock           # offline plumbing check, free
    python3 eval_jev_staged.py                  # real Jev; shows an estimate and asks first
    python3 eval_jev_staged.py --linked-only    # only nodes that had a real link (cheaper)

Every Jev answer is cached in jev_staged_cache.json, so a crash or a rerun
never pays twice for the same question. Delete it to force fresh calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time
from typing import Dict, List, Optional, Set, Tuple


def _load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

from parser import parse_post  # noqa: E402

JEV_MODEL = os.getenv("JEV_MODEL", "jev-latest")
PRICE_PER_M = float(os.getenv("JEV_PRICE_PER_M_INPUT", "0.042"))  # $ / 1M input tokens; output is free

LIVE_PATH = "zapier_live_content.json"
GT_PATH = "zapier_ground_truth_links.json"
POOL_PATH = "zapier_full_candidate_pool.json"
CACHE_PATH = "jev_staged_cache.json"

HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
MAX_OPTIONS = 254  # Choice allows 255 options; one is reserved for "none"
NONE_KEY = "none"

CTA_RE = re.compile(
    r"\b(sign up|signup|get started|start (your )?free|try \w+( \w+)? (for )?free|"
    r"book a (demo|call)|request a demo|get a demo|contact (sales|us)|talk to sales|"
    r"subscribe( now)?|download (the|our|your)|join (now|free|today)|create (a )?free account)\b",
    re.I,
)

STAGE1_Q = ("Which ONE of these pages would be the most useful internal link from this "
            "section of the article? Choose none if no page is relevant to the section.")
STAGE2_Q = ("Which ONE of these pages would be the most useful internal link from this "
            "paragraph? Choose none if no page is relevant to the paragraph.")
STAGE3_REL_Q = ("Would a reader of this paragraph genuinely benefit from an internal link to "
                "`candidate_page`, because the page covers the specific topic the paragraph "
                "is discussing?")
STAGE3_REL_TRUE = "The page directly expands on, defines, or is the main resource for something the paragraph discusses"
STAGE3_REL_FALSE = "The page is only loosely related, shares a keyword but a different topic, or would distract the reader"
STAGE3_PICK_Q = ("Which ONE page is the best internal link to add to this paragraph? "
                 "Choose none if no page is a genuinely relevant link.")


def _norm(url: str) -> str:
    return (url or "").strip().lower().rstrip("/")


# --------------------------------------------------------------------------
# Jev access: one function, cached, mockable, token-counted
# --------------------------------------------------------------------------
class Jev:
    def __init__(self, mock: bool):
        self.mock = mock
        self.tokens = {"stage1": 0, "stage2": 0, "stage3": 0}
        self.calls = {"stage1": 0, "stage2": 0, "stage3": 0}
        self.latency: List[float] = []
        self._client = None
        self._cache: Dict[str, Dict] = {}
        self._cache_dirty = False
        if not mock and os.path.exists(CACHE_PATH):
            try:
                self._cache = json.load(open(CACHE_PATH, encoding="utf-8"))
            except Exception:
                self._cache = {}

    def _sdk(self):
        if self._client is None:
            from typesafe_sdk import TypeSafeClient
            self._client = TypeSafeClient(model=JEV_MODEL)
        return self._client

    def close(self):
        self.flush()
        if self._client is not None and hasattr(self._client, "close"):
            self._client.close()

    def flush(self):
        if self._cache_dirty and not self.mock:
            tmp = CACHE_PATH + ".tmp"
            json.dump(self._cache, open(tmp, "w", encoding="utf-8"))
            os.replace(tmp, CACHE_PATH)
            self._cache_dirty = False

    def ask(self, stage: str, state: Dict, spec: Dict[str, Dict]) -> Dict[str, Dict]:
        """
        spec: {qid: {"type": "choice"|"noul", "instructions": ..., "criteria": ...}}
        returns {qid: {"choice", "probabilities", "confidence"} | {"noul"}}
        """
        payload = json.dumps({"m": JEV_MODEL, "s": state, "q": spec}, sort_keys=True)
        key = hashlib.sha1(payload.encode()).hexdigest()
        if key in self._cache:
            hit = self._cache[key]
            self.tokens[stage] += hit["tokens"]
            self.calls[stage] += 1
            return hit["answers"]

        t0 = time.perf_counter()
        if self.mock:
            answers, tokens = _mock_answer(state, spec), len(payload) // 4
        else:
            answers, tokens = self._real(state, spec)
        self.latency.append((time.perf_counter() - t0) * 1000)
        self.tokens[stage] += tokens
        self.calls[stage] += 1
        self._cache[key] = {"answers": answers, "tokens": tokens}
        self._cache_dirty = True
        if len(self._cache) % 20 == 0:
            self.flush()
        return answers

    def _real(self, state, spec):
        from typesafe_sdk import Choice, Noul, NoulCriteria
        qs = {}
        for qid, q in spec.items():
            if q["type"] == "choice":
                qs[qid] = Choice(instructions=q["instructions"], criteria=q["criteria"])
            else:
                crit = q.get("criteria")
                qs[qid] = Noul(instructions=q["instructions"],
                               criteria=NoulCriteria(true=crit["true"], false=crit["false"]) if crit else None) \
                    if crit else Noul(instructions=q["instructions"])
        resp = self._sdk().system_one(state=state, questions=qs, model=JEV_MODEL)
        out = {}
        for qid, a in dict(resp.answers).items():
            if hasattr(a, "noul") and getattr(a, "noul") is not None:
                out[qid] = {"noul": float(a.noul)}
            else:
                out[qid] = {"choice": a.choice, "confidence": float(a.confidence),
                            "probabilities": {k: float(v) for k, v in dict(a.probabilities).items()}}
        usage = getattr(resp, "usage", None)
        tokens = int(getattr(usage, "input_tokens", 0) or 0) if usage else 0
        return out, tokens


_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("the a an of to for and or in on with how what is are your you best guide vs this that".split())


def _words(s: str) -> set:
    return {w for w in _WORD.findall(str(s).lower()) if w not in _STOP and len(w) > 2}


def _mock_answer(state: Dict, spec: Dict) -> Dict:
    """Word-overlap stand-in for Jev. Only proves the plumbing works."""
    ctx = _words(" ".join(str(v) for v in state.values()))
    out = {}
    for qid, q in spec.items():
        if q["type"] == "noul":
            title = _words(q["instructions"]["candidate_page"]["title"])
            out[qid] = {"noul": round(min(0.98, 0.05 + len(ctx & title) / max(1, len(title))), 2)}
            continue
        scores = {k: len(ctx & _words(v)) / max(1, len(_words(v)))
                  for k, v in q["criteria"].items() if k != NONE_KEY}
        best = max(scores.values(), default=0)
        scores[NONE_KEY] = 0.6 if best < 0.34 else 0.02
        total = sum(scores.values()) or 1
        probs = {k: round(v / total, 3) for k, v in scores.items()}
        top = max(probs, key=probs.get)
        out[qid] = {"choice": top, "probabilities": probs, "confidence": probs[top]}
    return out


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_data():
    live = json.load(open(LIVE_PATH, encoding="utf-8"))
    gt = json.load(open(GT_PATH, encoding="utf-8"))
    pool_raw = json.load(open(POOL_PATH, encoding="utf-8"))
    pool = []
    for p in pool_raw:
        meta = (p.get("meta_description") or p.get("excerpt") or "").strip()
        if meta == p["title"]:  # Zapier pool: slug-derived "excerpt" is just the title again
            meta = ""
        pool.append({"id": int(p["post_id"]), "title": p["title"], "url": p["url"], "meta": meta})
    return live, gt, pool


def build_sections(nodes) -> List[Dict]:
    sections: List[Dict] = [{"heading": "(intro)", "nodes": []}]
    for n in nodes:
        if n.tag_name == "h2":
            sections.append({"heading": n.text, "nodes": [n]})
        else:
            sections[-1]["nodes"].append(n)
    return [s for s in sections if s["nodes"]]


def is_linkable(node) -> bool:
    if node.tag_name in HEADING_TAGS:
        return False
    text = node.text.strip()
    if not text:
        return False
    if CTA_RE.search(text) and len(text.split()) <= 30:
        return False
    return True


def map_ground_truth(nodes, gt_links, by_url):
    targets: Dict[str, Set[int]] = {}
    unmatched, cursor = [], 0
    for link in gt_links:
        pid = by_url.get(_norm(link.get("resolved_url") or link.get("href")))
        if pid is None:
            continue
        anchor = link["anchor_text"].strip().lower()
        hit = next((i for i in list(range(cursor, len(nodes))) + list(range(0, cursor))
                    if anchor and anchor in nodes[i].text.lower()), None)
        if hit is None:
            unmatched.append(link["anchor_text"])
            continue
        cursor = hit
        targets.setdefault(nodes[hit].node_id, set()).add(pid)
    return targets, unmatched


def _label(page: Dict, with_meta: bool) -> str:
    if with_meta and page["meta"]:
        return f"{page['title']} — {page['meta'][:300]}"
    return page["title"]


def _neighbors_text(node, section_nodes, max_chars=1500) -> str:
    ids = [n.node_id for n in section_nodes]
    i = ids.index(node.node_id) if node.node_id in ids else 0
    window = section_nodes[max(0, i - 2): i + 3]
    return " ".join(n.text for n in window)[:max_chars]


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def stage1_section(jev: Jev, article_title: str, section: Dict, groups: List[List[Dict]],
                   per_group: int, groups_per_call: int, meta_in_stage1: bool) -> Tuple[List[int], Dict[int, float]]:
    text = " ".join(n.text for n in section["nodes"])
    state = {"article_title": article_title, "section_heading": section["heading"],
             "section_text": text[:6000]}
    probs_all: Dict[int, float] = {}
    shortlist: List[int] = []

    def run(group_idx: List[int]):
        spec = {}
        for gi in group_idx:
            crit = {f"p{p['id']}": _label(p, meta_in_stage1) for p in groups[gi]}
            crit[NONE_KEY] = "None of these pages is relevant to this section"
            spec[f"g{gi}"] = {"type": "choice", "instructions": STAGE1_Q, "criteria": crit}
        try:
            return jev.ask("stage1", state, spec)
        except Exception as exc:
            if "max_tokens" in str(exc).lower() and len(group_idx) > 1:
                half = len(group_idx) // 2
                return {**run(group_idx[:half]), **run(group_idx[half:])}
            raise

    all_idx = list(range(len(groups)))
    for start in range(0, len(all_idx), groups_per_call):
        answers = run(all_idx[start:start + groups_per_call])
        for qid, a in answers.items():
            ranked = sorted(((k, v) for k, v in a["probabilities"].items() if k != NONE_KEY and v > 0),
                            key=lambda kv: kv[1], reverse=True)[:per_group]
            for k, v in ranked:
                pid = int(k[1:])
                probs_all[pid] = v
                shortlist.append(pid)
    return shortlist, probs_all


def stage2_node(jev: Jev, article_title: str, node, context: str, shortlist: List[int],
                pages: Dict[int, Dict], top_k: int) -> List[int]:
    if not shortlist:
        return []
    state = {"article_title": article_title, "paragraph": node.text, "surrounding_text": context}
    crit = {f"p{pid}": _label(pages[pid], True) for pid in shortlist[:MAX_OPTIONS]}
    crit[NONE_KEY] = "None of these pages is relevant to this paragraph"
    a = jev.ask("stage2", state, {"pick": {"type": "choice", "instructions": STAGE2_Q, "criteria": crit}})["pick"]
    ranked = sorted(((k, v) for k, v in a["probabilities"].items() if k != NONE_KEY and v > 0),
                    key=lambda kv: kv[1], reverse=True)[:top_k]
    return [int(k[1:]) for k, _ in ranked]


def stage3_node(jev: Jev, article_title: str, node, context: str, finalists: List[int],
                pages: Dict[int, Dict], keep_t: float, drop_t: float, min_conf: float) -> Dict:
    if not finalists:
        return {"target": None, "confidence": 1.0, "review": False, "rel": {}, "survivors": []}
    state = {"article_title": article_title, "paragraph": node.text, "surrounding_text": context}
    spec = {}
    for pid in finalists:
        p = pages[pid]
        cp = {"title": p["title"], "url_path": re.sub(r"^https?://[^/]+", "", p["url"])}
        if p["meta"]:
            cp["summary"] = p["meta"][:300]
        spec[f"rel_{pid}"] = {"type": "noul",
                              "instructions": {"candidate_page": cp, "question": STAGE3_REL_Q},
                              "criteria": {"true": STAGE3_REL_TRUE, "false": STAGE3_REL_FALSE}}
    crit = {f"p{pid}": _label(pages[pid], True) for pid in finalists}
    crit[NONE_KEY] = "None of these pages is a genuinely relevant link for this paragraph"
    spec["pick"] = {"type": "choice", "instructions": STAGE3_PICK_Q, "criteria": crit}
    ans = jev.ask("stage3", state, spec)

    rel = {pid: ans[f"rel_{pid}"]["noul"] for pid in finalists}
    survivors = [pid for pid in finalists if rel[pid] > drop_t]
    pick = ans["pick"]
    chosen = None if pick["choice"] == NONE_KEY else int(pick["choice"][1:])
    conf = pick["confidence"]
    if chosen is not None and rel.get(chosen, 0) <= drop_t:
        review = True  # Choice and Noul disagree
    else:
        review = conf < min_conf or (chosen is not None and rel.get(chosen, 0) < keep_t)
    return {"target": chosen, "confidence": conf, "review": review, "rel": rel, "survivors": survivors}


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def estimate_tokens(sections, linkable, pool, groups, per_group, stage2_k, meta_in_stage1) -> int:
    opt = sum(len(_label(p, meta_in_stage1)) for p in pool) / 4 + 6 * len(pool)
    s1 = len(sections) * (opt + 40 * len(groups) + 1500 * math.ceil(len(groups) / 4))
    short = min(per_group * len(groups), MAX_OPTIONS)
    avg_opt = sum(len(_label(p, True)) for p in pool) / len(pool) / 4 + 6
    s2 = len(linkable) * (short * avg_opt + 600)
    s3 = len(linkable) * (stage2_k * 120 + stage2_k * avg_opt + 600)
    return int(s1 + s2 + s3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="offline word-overlap stand-in for Jev (free)")
    ap.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    ap.add_argument("--linked-only", action="store_true", help="stages 2-3 only on nodes that had a real link")
    ap.add_argument("--group-size", type=int, default=250, help="pages per Stage 1 Choice (max 254)")
    ap.add_argument("--per-group", type=int, default=9, help="pages kept from each Stage 1 group")
    ap.add_argument("--groups-per-call", type=int, default=4, help="Stage 1 groups per request")
    ap.add_argument("--stage2-k", type=int, default=10, help="finalists from Stage 2")
    ap.add_argument("--meta-in-stage1", action="store_true", help="send meta descriptions in Stage 1 too")
    ap.add_argument("--keep", type=float, default=0.70)
    ap.add_argument("--drop", type=float, default=0.30)
    ap.add_argument("--min-conf", type=float, default=0.50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--posts-per-month", type=int, default=100)
    ap.add_argument("--out", default="jev_staged_eval.json")
    a = ap.parse_args()
    a.group_size = min(a.group_size, MAX_OPTIONS)

    if not a.mock and not os.getenv("TYPESAFE_API_KEY"):
        sys.exit("TYPESAFE_API_KEY not set (put it in .env), or use --mock")

    live, gt, pool = load_data()
    pages = {p["id"]: p for p in pool}
    by_url = {_norm(p["url"]): p["id"] for p in pool}
    title = live.get("title", "")
    nodes = parse_post(live["content_html"]).nodes
    sections = build_sections(nodes)
    section_of = {n.node_id: si for si, s in enumerate(sections) for n in s["nodes"]}
    targets, unmatched = map_ground_truth(nodes, gt["original_links"], by_url)

    linkable = [n for n in nodes if is_linkable(n)]
    gold_unlinkable = [nid for nid in targets if nid not in {n.node_id for n in linkable}]
    run_nodes = [n for n in linkable if n.node_id in targets] if a.linked_only else linkable

    shuffled = pool[:]
    random.Random(a.seed).shuffle(shuffled)
    groups = [shuffled[i:i + a.group_size] for i in range(0, len(shuffled), a.group_size)]
    has_meta = sum(1 for p in pool if p["meta"])

    print(f"article: {title}")
    print(f"nodes: {len(nodes)}   linkable: {len(linkable)} (headings/CTAs excluded)   sections: {len(sections)}")
    print(f"inventory: {len(pool)} pages ({has_meta} with meta descriptions)   "
          f"Stage 1 groups: {len(groups)} x <={a.group_size}, keep {a.per_group}/group")
    print(f"ground-truth nodes: {len(targets)}   anchors not found: {len(unmatched)}   "
          f"gold on non-linkable nodes: {len(gold_unlinkable)}")
    print(f"running Stages 2-3 on {len(run_nodes)} nodes   mode: {'MOCK' if a.mock else 'JEV ' + JEV_MODEL}")

    est = estimate_tokens(sections, run_nodes, pool, groups, a.per_group, a.stage2_k, a.meta_in_stage1)
    print(f"estimated input tokens: ~{est / 1e6:.2f}M  ->  ~${est / 1e6 * PRICE_PER_M:.3f} "
          f"at ${PRICE_PER_M}/1M (cached answers are free)")
    if not a.mock and not a.yes:
        if input("proceed? [y/N] ").strip().lower() != "y":
            sys.exit("aborted")

    jev = Jev(a.mock)
    t0 = time.perf_counter()

    # Stage 1 - only for sections that contain nodes we're going to run
    needed = sorted({section_of[n.node_id] for n in run_nodes})
    shortlists: Dict[int, List[int]] = {}
    for si in needed:
        sl, _ = stage1_section(jev, title, sections[si], groups, a.per_group, a.groups_per_call, a.meta_in_stage1)
        shortlists[si] = sl
        print(f"  stage 1  section {si:>2} {sections[si]['heading'][:50]!r:<54} -> {len(sl)} pages")

    # Stages 2-3
    per_node = []
    m = {"gold": 0, "s1": 0, "s2": 0, "s3": 0, "top1": 0, "linked_nodes": 0, "none": 0, "review": 0, "auto": 0}
    for n in run_nodes:
        si = section_of[n.node_id]
        ctx = _neighbors_text(n, sections[si]["nodes"])
        finalists = stage2_node(jev, title, n, ctx, shortlists[si], pages, a.stage2_k)
        r3 = stage3_node(jev, title, n, ctx, finalists, pages, a.keep, a.drop, a.min_conf)
        if r3["target"] is None:
            m["none"] += 1
        elif r3["review"]:
            m["review"] += 1
        else:
            m["auto"] += 1

        gold = targets.get(n.node_id, set())
        rec = {"node_id": n.node_id, "section": si, "text": n.text, "gold": sorted(gold),
               "gold_titles": [pages[g]["title"] for g in gold],
               "stage1_has_gold": sorted(gold & set(shortlists[si])),
               "finalists": finalists, "relevance": r3["rel"], "survivors": r3["survivors"],
               "target": r3["target"], "target_title": pages[r3["target"]]["title"] if r3["target"] else None,
               "confidence": r3["confidence"], "requires_review": r3["review"]}
        per_node.append(rec)

        if gold:
            m["linked_nodes"] += 1
            m["gold"] += len(gold)
            m["s1"] += len(gold & set(shortlists[si]))
            m["s2"] += len(gold & set(finalists))
            m["s3"] += len(gold & set(r3["survivors"]))
            m["top1"] += int(r3["target"] in gold)
            print(f"  [{n.node_id}] {n.text[:70]!r}")
            print(f"       gold {rec['gold_titles']}  s1 {len(rec['stage1_has_gold'])}/{len(gold)}  "
                  f"s2 {len(gold & set(finalists))}/{len(gold)}  s3 {len(gold & set(r3['survivors']))}/{len(gold)}  "
                  f"pick={'HIT' if r3['target'] in gold else (rec['target_title'] or 'NONE')} "
                  f"(conf {r3['confidence']:.2f}{', review' if r3['review'] else ''})")
    jev.close()

    # ------------------------------------------------------------------ report
    g = m["gold"] or 1
    tok = jev.tokens
    total_tok = sum(tok.values())
    cost = total_tok / 1e6 * PRICE_PER_M
    print("\n======================= QUALITY (real links) =======================")
    print(f"linked nodes: {m['linked_nodes']}   real links: {m['gold']}")
    print(f"Stage 1 section shortlist kept the real link : {m['s1'] / g:.2f}")
    print(f"Stage 2 top {a.stage2_k} kept the real link          : {m['s2'] / g:.2f}")
    print(f"Stage 3 survivors (keep+review) kept it       : {m['s3'] / g:.2f}")
    print(f"final pick == real link (per linked node)     : {m['top1'] / max(1, m['linked_nodes']):.2f}")
    print(f"all run nodes -> auto: {m['auto']}  review: {m['review']}  none: {m['none']}")

    print("\n======================= COST (measured) =======================")
    for st in ("stage1", "stage2", "stage3"):
        print(f"{st}: {jev.calls[st]:>4} calls  {tok[st]:>10,} input tokens  ${tok[st] / 1e6 * PRICE_PER_M:.4f}")
    print(f"total : {sum(jev.calls.values()):>4} calls  {total_tok:>10,} input tokens  ${cost:.4f}  (output tokens are free)")
    if jev.latency:
        print(f"latency per call: median {statistics.median(jev.latency):.0f} ms   wall time {time.perf_counter() - t0:.0f}s")

    # Projection: Stage 1 scales with sections x inventory; Stages 2-3 with linkable nodes.
    if needed and run_nodes:
        s1_per_section_page = tok["stage1"] / (len(needed) * len(pool))
        s23_per_node = (tok["stage2"] + tok["stage3"]) / len(run_nodes)
        print("\n================ COST PER POST, PROJECTED (from measured tokens) ================")
        print(f"Stage 1: {s1_per_section_page:.1f} tokens per section per inventory page   "
              f"Stages 2-3: {s23_per_node:,.0f} tokens per linkable node")
        shapes = [("this post", len(sections), len(linkable)), ("typical post", 8, 60)]
        print(f"{'inventory':>10} | " + " | ".join(f"{name} ({s} sec, {k} nodes)" for name, s, k in shapes)
              + f" | {a.posts_per_month} posts/mo (typical)")
        for inv in (100, 500, 1000, 4227, 10000, 50000):
            cells, typical = [], 0.0
            for name, s, k in shapes:
                c = (s * inv * s1_per_section_page + k * s23_per_node) / 1e6 * PRICE_PER_M
                cells.append(f"${c:.4f}".rjust(len(f"{name} ({s} sec, {k} nodes)")))
                typical = c
            print(f"{inv:>10} | " + " | ".join(cells) + f" | ${typical * a.posts_per_month:.2f}")
        print("Jev only. Add the MiniMax proposer separately; it now sees only each node's final pick.")

    json.dump({"settings": vars(a), "model": JEV_MODEL, "price_per_m": PRICE_PER_M,
               "tokens": tok, "calls": jev.calls, "cost": cost, "metrics": m,
               "unmatched_anchors": unmatched, "gold_on_unlinkable_nodes": gold_unlinkable,
               "shortlist_sizes": {str(k): len(v) for k, v in shortlists.items()},
               "nodes": per_node}, open(a.out, "w", encoding="utf-8"), indent=2, default=str)
    print(f"\ndetails: {a.out}")


if __name__ == "__main__":
    main()
