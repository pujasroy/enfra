"""
topic_experiment.py - the topic test (research script, not part of the live engine).
=====================================================================================

QUESTION IT ANSWERED
  Does scoring a post against the site's topics at three levels (whole post, each
  section, each paragraph) catch the pages editors link, and keep out links we
  labelled bad? Answer: 88% of editor links fall inside a matched topic, but topics
  don't separate good links from bad - so topics are used for ORDER (topic_engine.py),
  not as a filter.

STEPS (each saves its result under topic_test/ and is skipped when the file exists)
  names   MiniMax proposes broad topics + subtopics from page titles -> <site>/topics.json
  sort    Jev puts every page in a broad topic, then subtopic(s)    -> <site>/pages.json
  score   Jev rates every topic against post / section / paragraph  -> posts/<post>.json
  report  free: coverage of editor links, labelled links, cost       -> report.json

    python3 topic_experiment.py           # all steps
    python3 topic_experiment.py report    # just the free report

Jev answers are cached in topic_test/jev_cache.json, so a rerun costs nothing.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "topic_test")
os.makedirs(os.path.join(OUT, "posts"), exist_ok=True)
os.environ.setdefault("JEV_ANSWER_CACHE", os.path.join(OUT, "jev_cache.json"))
os.environ.setdefault("JEV_QUIET", "1")

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(HERE, ".env"))
except Exception:
    if os.path.exists(os.path.join(HERE, ".env")):
        for line in open(os.path.join(HERE, ".env"), encoding="utf-8"):
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

import jev_linker as jl            # noqa: E402
import page_types                  # noqa: E402
import score_against_gold as sg    # noqa: E402
from parser import parse_post      # noqa: E402

POSTS = [  # (case folder, labels file or None)
    ("tests/zapier-ai-orchestration", "report_v4b_labels.csv"),
    ("tests/frase-at-is-generative-engine-optimization-geo", "report_v1_labels.csv"),
    ("tests/frase-blog-mcp-servers-for-seo", "report_v1_labels.csv"),
    ("tests/backlinko-advanced-seo", None),
    ("tests/backlinko-ecommerce-seo-audit", None),
    ("tests/enfra-seo-client-reporting", None),
    ("tests/enfra-content-optimization-tools", None),
]
for _d in sorted(os.listdir(os.path.join(HERE, "webapp", "runs"))) if os.path.isdir(os.path.join(HERE, "webapp", "runs")) else []:
    if os.path.exists(os.path.join(HERE, "webapp", "runs", _d, "gold.json")):
        POSTS.append((f"webapp/runs/{_d}", None))

MAX_SUBTOPICS = 120     # per site
NAMING_SAMPLE = 1500     # titles MiniMax reads when naming (Jev still sorts every page)
SECOND_BROAD = 0.30      # a page also joins its 2nd broad topic at this Choice probability
SUB_KEEP = 0.25          # ... and each subtopic at this probability (the top one always)
WORKERS = 8
SKIP_TYPES = {"company", "junk"}   # about pages, legal, login: no topic


def key(url: str) -> str:
    p = urlparse((url or "").strip())
    return f"{p.netloc.lower()}{p.path.rstrip('/').lower()}"


def site_of(case_dir: str) -> str:
    host = urlparse(json.load(open(os.path.join(HERE, case_dir, "case.json")))["site_url"]).netloc.lower()
    return host.replace("www.", "").split(".")[0]


def load(path, default=None):
    try:
        return json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save(path, data):
    tmp = path + ".tmp"
    json.dump(data, open(tmp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def site_pages(site: str):
    """Every page any of this site's test cases knows, by URL key."""
    pages = {}
    for d, _ in POSTS:
        if site_of(d) != site:
            continue
        for p in load(os.path.join(HERE, d, "seed.json"), []):
            k = key(p["url"])
            old = pages.get(k)
            if old is None or (p.get("meta_description") and not old.get("meta")):
                pages[k] = {"url": p["url"], "title": p.get("title") or "", "meta": p.get("meta_description") or "",
                            "type": p.get("page_type") or page_types.classify(p["url"])}
    return pages


def page_line(p) -> str:
    kind = page_types.label(p.get("type"))
    return (f"[{kind}] " if kind else "") + p["title"] + (f" — {p['meta'][:200]}" if p.get("meta") else "")


def page_obj(p) -> dict:
    kind = page_types.label(p.get("type"))
    return {"title": p["title"], **({"summary": p["meta"][:200]} if p.get("meta") else {}),
            **({"page_type": kind} if kind else {})}


def topic_obj(t) -> dict:
    return {"subtopic": t["name"], "what": t.get("about", ""), "not_for": t.get("not_for", ""),
            "part_of": t["broad"]}


def topic_label(t) -> str:
    return f"{t['broad']} › {t['name']}" + (f": {t['about']}" if t.get("about") else "")


# ==========================================================================
# 1. names (MiniMax)
# ==========================================================================
NAMING_SYSTEM = """You organise a website's pages into topical clusters for internal linking.
Return JSON only: {"topics": [{"name": "...", "subtopics": [{"name": "...", "about": "...", "not_for": "..."}]}]}
Rules:
- Broad topics are the site's main subject areas (usually 4-15).
- Subtopics are narrower subjects a reader would search for, e.g. "Content refresh",
  "Content briefs", "Keyword clustering" - specific enough that each covers roughly 2-15 pages.
- Name subjects, never page formats: not "Guides", "Templates", "Comparisons", "Tools list".
- "about" is one short line saying what belongs in the subtopic.
- "not_for" is one short line naming what belongs in a neighbouring subtopic instead, to keep
  similar subtopics apart (e.g. Content refresh: "not_for": "writing new posts (Content briefs)").
- Every page about a real subject should fit at least one subtopic. Company, legal, login,
  careers and pricing pages need no topic.
- Use the site's own wording for its subjects."""


def name_topics(site: str, pages) -> dict:
    path = os.path.join(OUT, site, "topics.json")
    have = load(path)
    n_sub = max(8, min(MAX_SUBTOPICS, round(len(pages) / 6)))
    if have and len(have["topics"]) <= n_sub * 1.3:
        return have
    import llm_proposer_minimax as mm
    rows = [p for p in pages.values() if p.get("type") not in SKIP_TYPES and p["title"]]
    random.Random(7).shuffle(rows)
    rows = rows[:NAMING_SAMPLE]
    user = (f"Website: {site}\nUse at most {n_sub} subtopics in total (a hard limit).\n\nPage titles:\n"
            + "\n".join(f"- {page_line(p)[:160]}" for p in rows))
    t0 = time.time()
    def ask(prompt):
        r = mm._call_with_retry(prompt, NAMING_SYSTEM)
        text = re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S)
        return r, json.loads(text[text.find("{"): text.rfind("}") + 1])

    def flat(data):
        return [{"broad": b["name"].strip(), "name": s["name"].strip(), "about": (s.get("about") or "").strip(),
                 "not_for": (s.get("not_for") or "").strip()}
                for b in data.get("topics", []) for s in b.get("subtopics", [])]
    resp, data = ask(user)
    topics = flat(data)
    if len(topics) > n_sub * 1.3:   # too fine-grained: one pass merging the closest subtopics
        print(f"  {site}: {len(topics)} subtopics proposed, asking to merge to {n_sub}")
        resp, data = ask(f"Website: {site}\nThis topic list has {len(topics)} subtopics. Merge the closest ones "
                         f"so there are at most {n_sub} subtopics in total, keeping the same JSON format.\n\n"
                         + json.dumps(data, ensure_ascii=False))
        topics = flat(data)
    out = {"site": site, "pages_read": len(rows), "broad": sorted({t["broad"] for t in topics}), "topics": topics,
           "minimax_seconds": round(time.time() - t0, 1),
           "minimax_tokens": getattr(getattr(resp, "usage", None), "total_tokens", None)}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save(path, out)
    print(f"  {site}: {len(out['broad'])} broad topics, {len(topics)} subtopics")
    return out


# ==========================================================================
# 2. sort pages (Jev)
# ==========================================================================
REQUEST_TOKENS = int(os.environ.get("TOPIC_REQUEST_TOKENS", "9000"))  # Jev rejects requests that are too long


def _est(obj) -> int:
    return len(json.dumps(obj, ensure_ascii=False)) // 3   # pessimistic chars-per-token


def _chunks(state, spec):
    """Requests sized by length (not question count), each within REQUEST_TOKENS."""
    budget = max(1000, REQUEST_TOKENS - _est(state))
    out, cur, size = [], {}, 0
    for k, q in spec.items():
        n = _est(q)
        if cur and (size + n > budget or len(cur) >= jl.NOULS_PER_CALL):
            out.append(cur)
            cur, size = {}, 0
        cur[k] = q
        size += n
    if cur:
        out.append(cur)
    return out


def _ask(jev, stage, state, chunk):
    """jev.ask, halving the request whenever Jev says it is too long."""
    try:
        return jev.ask(stage, state, chunk)
    except Exception as e:
        if "max_tokens_exceeded" not in str(e) or len(chunk) == 1:
            raise
        keys = list(chunk)
        half = len(keys) // 2
        out = _ask(jev, stage, state, {k: chunk[k] for k in keys[:half]})
        out.update(_ask(jev, stage, state, {k: chunk[k] for k in keys[half:]}))
        return out


def _batched(jev, stage, state, spec):
    """Ask in length-limited requests, in parallel."""
    out = {}
    with ThreadPoolExecutor(WORKERS) as ex:
        for ans in ex.map(lambda c: _ask(jev, stage, state, c), _chunks(state, spec)):
            out.update(ans)
    return out


def sort_pages(site: str, pages, topics, jev) -> dict:
    path = os.path.join(OUT, site, "pages.json")
    have = load(path)
    if have:
        return have
    broads = topics["broad"]
    by_broad = defaultdict(list)
    for i, t in enumerate(topics["topics"]):
        by_broad[t["broad"]].append(i)
    # contrastive criteria (Jev docs): each option says what it covers, with the same fields throughout
    bcrit = {f"b{i}": {"subject": b, "covers": [topics["topics"][ti]["name"] for ti in by_broad[b]][:8]}
             for i, b in enumerate(broads)}
    bcrit["none"] = {"subject": "None of these",
                     "covers": ["company, legal, careers, login or pricing pages", "pages about none of these subjects"]}
    state = {"website": site}
    todo = {k: p for k, p in pages.items() if p.get("type") not in SKIP_TYPES and p["title"]}
    spec = {f"p{i}": {"type": "choice", "criteria": bcrit,
                      "instructions": {"page": page_obj(p), "question": "Which subject is `page` mainly about?"}}
            for i, (k, p) in enumerate(todo.items())}
    a1 = _batched(jev, "sort", state, spec)
    spec2, picked = {}, {}
    for i, (k, p) in enumerate(todo.items()):
        probs = a1.get(f"p{i}", {}).get("probabilities", {})
        ranked = sorted(((v, c) for c, v in probs.items() if c != "none"), reverse=True)
        bs = [broads[int(c[1:])] for v, c in ranked[:2] if v >= SECOND_BROAD or c == ranked[0][1]] if ranked else []
        if a1.get(f"p{i}", {}).get("choice") == "none" or not bs:
            picked[k] = {"broad": [], "subs": []}
            continue
        picked[k] = {"broad": bs, "subs": []}
        crit = {f"s{ti}": topic_obj(topics["topics"][ti]) for b in bs for ti in by_broad[b]}
        crit["none"] = {"subtopic": "None of these", "what": "The page is about none of these subtopics", "not_for": ""}
        spec2[f"q{i}"] = {"type": "choice", "criteria": crit,
                          "instructions": {"page": page_obj(p), "question": "Which subtopic is `page` mainly about?"}}
    a2 = _batched(jev, "sort", state, spec2)
    for i, (k, p) in enumerate(todo.items()):
        ans = a2.get(f"q{i}")
        if not ans or ans.get("choice") == "none":
            continue
        probs = ans.get("probabilities", {})
        subs = [int(c[1:]) for c, v in probs.items() if c != "none" and (v >= SUB_KEEP or c == ans["choice"])]
        picked[k]["subs"] = sorted(subs)
    out = {"site": site, "pages": {k: {"title": pages[k]["title"], **picked.get(k, {"broad": [], "subs": []})}
                                   for k in pages}}
    save(path, out)
    n_sub = sum(1 for v in out["pages"].values() if v["subs"])
    print(f"  {site}: {len(todo)} pages sorted, {n_sub} with a subtopic")
    return out


# ==========================================================================
# 3. score posts (Jev)
# ==========================================================================
UNIT = {"post": "article", "section": "section of the article", "paragraph": "paragraph"}


# One atomic question per topic (Jev docs: ask "how much is X discussed", leave "is it a
# good link" to the page-level questions). A 0-3 rubric instead of yes/no keeps "named in
# passing" apart from "one of the points" - the line between a narrow candidate and noise.
RUBRIC = ["Absent", "Named in passing only", "Discussed in at least a sentence", "The main subject"]
TEXT = {"post": "the article (`article_title`, `headings`, `intro`)",
        "section": "`section_text`", "paragraph": "`paragraph`"}


def _topic_spec(topics, unit):
    spec = {}
    for i, b in enumerate(topics["broad"]):
        spec[f"B{i}"] = {"subject": b, "covers": [t["name"] for t in topics["topics"] if t["broad"] == b][:8]}
    for i, t in enumerate(topics["topics"]):
        spec[f"S{i}"] = {"subtopic": t["name"], "what": t.get("about", ""), "part_of": t["broad"]}
    return {qid: {"type": "score", "criteria": RUBRIC,
                  "instructions": {"topic": obj, "question": f"How much does {TEXT[unit]} discuss `topic`?"}}
            for qid, obj in spec.items()}


def _scores(ans):
    return {qid: round(a.get("score", 0.0), 3) for qid, a in ans.items()}


def score_post(case_dir: str, topics, jev) -> dict:
    name = os.path.basename(case_dir.rstrip("/"))
    path = os.path.join(OUT, "posts", f"{name}.json")
    have = load(path)
    if have:
        return have
    case = sg.Case(os.path.join(HERE, case_dir))
    nodes = parse_post(case.before_html).nodes
    seed = load(os.path.join(HERE, case_dir, "seed.json"), [])
    meta = load(os.path.join(HERE, case_dir, "case.json"))
    title = next((p.get("title") for p in seed if int(p["id"]) == int(meta["post_id"])), "") or meta.get("name", "")
    sections = jl.build_sections(nodes)
    heads = [n.text for n in nodes if n.tag_name in ("h2", "h3")]
    intro = " ".join(n.text for n in sections[0]["nodes"])[:1500] if sections else ""

    units = [("post", "post", {"article_title": title, "headings": " | ".join(heads)[:2500], "intro": intro})]
    for si, s in enumerate(sections):
        units.append(("section", f"s{si}", {"article_title": title, "section_heading": s["heading"],
                                            "section_text": " ".join(n.text for n in s["nodes"])[:3000]}))
    node_sec = {}
    for si, s in enumerate(sections):
        for n in s["nodes"]:
            node_sec[n.node_id] = si
            if jl.is_linkable(n):
                units.append(("paragraph", n.node_id, {"article_title": title, "section_heading": s["heading"],
                                                       "paragraph": n.text[:2000]}))
    specs = {u: _topic_spec(topics, u) for u in UNIT}
    t0 = time.time()
    res = {"post": {}, "section": {}, "paragraph": {}}

    def run(u):
        level, uid, state = u
        return level, uid, _scores(_batched_serial(jev, state, specs[level]))
    with ThreadPoolExecutor(WORKERS) as ex:
        for level, uid, sc in ex.map(run, units):
            res[level][uid] = sc
    out = {"case": case_dir, "title": title, "node_section": node_sec, "scores": res,
           "units": {lvl: sum(1 for u in units if u[0] == lvl) for lvl in UNIT},
           "seconds": round(time.time() - t0, 1)}
    save(path, out)
    jev.flush()
    print(f"  {name}: {out['units']} scored in {out['seconds']}s")
    return out


def _batched_serial(jev, state, spec):
    out = {}
    for c in _chunks(state, spec):
        out.update(_ask(jev, "score", state, c))
    return out


# ==========================================================================
# 4. report (free)
# ==========================================================================
def matched(sc, topics, t):
    subs = {int(q[1:]) for q, v in sc.items() if q.startswith("S") and v >= t}
    broads = {topics["broad"][int(q[1:])] for q, v in sc.items() if q.startswith("B") and v >= t}
    return subs, broads


def labelled_links(case_dir, labels_file, case):
    """(row, page canon key) for each good/bad labelled link. The page is found through the
    labelled report's own edit (same paragraph + anchor), since older label files name the
    page by a title made from its URL slug."""
    import csv
    rep = load(os.path.join(HERE, case_dir, labels_file.replace("_labels.csv", ".json")), {})
    href = {(e.get("node_id"), (e.get("anchor") or "").strip().lower()): e.get("href")
            for e in rep.get("edits", []) if e.get("operation") == "INJECTION"}
    by_title = {}
    for k, p in case.pool.items():
        by_title.setdefault(p["title"].strip(), p.get("canon", k))
    out = []
    for r in csv.DictReader(open(os.path.join(HERE, case_dir, labels_file), encoding="utf-8")):
        if r["label"] not in ("good", "bad"):
            continue
        h = href.get((r["node"], r["our_anchor"].strip().lower()))
        ck = None
        if h:
            k = key(h)
            ck = case.pool.get(k, {}).get("canon", k)
        ck = ck or by_title.get(r["page"].strip())
        if ck:
            out.append((r, ck))
    return out


def report(thresholds=(1.0, 1.5, 2.0)):
    sites = {}
    rows = {}
    for case_dir, labels in POSTS:
        site = site_of(case_dir)
        name = os.path.basename(case_dir.rstrip("/"))
        post = load(os.path.join(OUT, "posts", f"{name}.json"))
        if not post:
            continue
        if site not in sites:
            sites[site] = (load(os.path.join(OUT, site, "topics.json")), load(os.path.join(OUT, site, "pages.json")))
        topics, pages = sites[site]
        pt = pages["pages"]
        case = sg.Case(os.path.join(HERE, case_dir))
        nodes = parse_post(case.before_html).nodes
        gold, _ = sg.gold_links(nodes, case.gold, case.pool)

        def page_topics(canon_key):
            subs, broads = set(), set()
            for k, p in case.pool.items():
                if p.get("canon", k) == canon_key and k in pt:
                    subs |= set(pt[k]["subs"])
                    broads |= set(pt[k]["broad"])
            return subs, broads

        def levels(nid, t):
            sc = post["scores"]
            ps, pb = matched(sc["post"]["post"], topics, t)
            si = post["node_section"].get(nid)
            ss, _ = matched(sc["section"].get(f"s{si}", {}), topics, t) if si is not None else (set(), set())
            qs, _ = matched(sc["paragraph"].get(nid, {}), topics, t)
            return ps, pb, ss, qs

        per_t = {}
        for t in thresholds:
            c = defaultdict(int)
            misses = []
            for nid, anchor, ck in gold:
                psub, pbroad = page_topics(ck)
                ps, pb, ss, qs = levels(nid, t)
                hit = {"post": bool(psub & ps), "post_broad": bool(pbroad & pb), "section": bool(psub & ss),
                       "paragraph": bool(psub & qs)}
                hit["any_subtopic"] = hit["post"] or hit["section"] or hit["paragraph"]
                hit["any"] = hit["any_subtopic"] or hit["post_broad"]
                hit["only_section_or_paragraph"] = (hit["section"] or hit["paragraph"]) and not hit["post"]
                c["gold"] += 1
                c["no_topic"] += int(not psub and not pbroad)
                for h, v in hit.items():
                    c[h] += int(v)
                if not hit["any"]:
                    misses.append({"anchor": anchor, "page": case.pool.get(ck, {}).get("title", ck),
                                   "page_topics": [topic_label(topics["topics"][i]) for i in sorted(psub)] or sorted(pbroad)})
            # candidate list size per paragraph (pages in the union of matched subtopics / + post broad)
            sizes, sizes_b = [], []
            for nid in post["scores"]["paragraph"]:
                ps, pb, ss, qs = levels(nid, t)
                u = ps | ss | qs
                sizes.append(sum(1 for v in pt.values() if set(v["subs"]) & u))
                sizes_b.append(sum(1 for v in pt.values() if set(v["subs"]) & u or set(v["broad"]) & pb))
            lab = defaultdict(int)
            if labels and os.path.exists(os.path.join(HERE, case_dir, labels)):
                for r, ck in labelled_links(case_dir, labels, case):
                    psub, pbroad = page_topics(ck)
                    ps, pb, ss, qs = levels(r["node"], t)
                    inside = bool(psub & (ps | ss | qs))
                    lab[f"{r['label']}_{'inside' if inside else 'outside'}"] += 1
            per_t[str(t)] = {"gold": dict(c), "misses": misses, "labels": dict(lab),
                             "candidates_avg": round(sum(sizes) / max(1, len(sizes)), 1),
                             "candidates_max": max(sizes, default=0),
                             "candidates_with_post_broad_avg": round(sum(sizes_b) / max(1, len(sizes_b)), 1)}
        rows[name] = {"site": site, "title": post["title"], "units": post["units"], "by_threshold": per_t,
                      "post_topics_1.5": [topic_label(topics["topics"][i])
                                          for i in sorted(matched(post["scores"]["post"]["post"], topics, 1.5)[0])]}
    save(os.path.join(OUT, "report.json"), rows)

    for t in thresholds:
        T = defaultdict(int)
        L = defaultdict(int)
        print(f"\n=== a topic counts as matched when Jev rates it >= {t} on the 0-3 scale (1 passing mention, 2 one of the points, 3 main subject)")
        print(f"{'post':44} {'links':>5} {'post':>5} {'+broad':>6} {'sect':>5} {'para':>5} {'any':>5} {'narrow-only':>11} {'no topic':>8} {'cands':>6}")
        for name, r in rows.items():
            g = r["by_threshold"][str(t)]["gold"]
            for k, v in g.items():
                T[k] += v
            for k, v in r["by_threshold"][str(t)]["labels"].items():
                L[k] += v
            print(f"{name[:44]:44} {g.get('gold',0):5} {g.get('post',0):5} {g.get('post_broad',0):6} {g.get('section',0):5} "
                  f"{g.get('paragraph',0):5} {g.get('any',0):5} {g.get('only_section_or_paragraph',0):11} {g.get('no_topic',0):8} "
                  f"{r['by_threshold'][str(t)]['candidates_avg']:6}")
        n = max(1, T["gold"])
        print(f"{'ALL':44} {T['gold']:5} {T['post']/n:5.0%} {T['post_broad']/n:6.0%} {T['section']/n:5.0%} "
              f"{T['paragraph']/n:5.0%} {T['any']/n:5.0%} {T['only_section_or_paragraph']/n:11.0%} {T['no_topic']/n:8.0%}")
        print(f"labelled links: {dict(L)}")


def main():
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("all", "names", "sort", "score"):
        stats = jl.JevStats()
        for s in ("sort", "score"):
            stats.tokens[s] = 0
            stats.calls[s] = 0
        jev = jl.JevClient(stats=stats)
        try:
            for site in sorted({site_of(d) for d, _ in POSTS}):
                pages = site_pages(site)
                print(f"{site}: {len(pages)} pages")
                topics = name_topics(site, pages)
                if step == "names":
                    continue
                sort_pages(site, pages, topics, jev)
                jev.flush()
                if step == "sort":
                    continue
                for d, _ in POSTS:
                    if site_of(d) == site:
                        score_post(d, topics, jev)
        finally:
            jev.close()
            for s in ("sort", "score"):
                print(f"Jev {s:6} {stats.calls[s]:5} calls {stats.tokens[s]:>10,} tokens "
                      f"${stats.tokens[s] / 1e6 * jl.PRICE_PER_M:.4f}")
            print(f"Jev total ${stats.cost:.4f}   ({stats.cached_answers} answers from cache)")
    if step in ("all", "report"):
        report()


if __name__ == "__main__":
    main()
