"""
topic_engine.py - the site's topic map, used inside the engine (topic ORDER).
=============================================================================

WHERE IT SITS
  Called by jev_linker.select_targets after term links are chosen, only when
  TOPIC_PIPELINE=1. Topics work at POST level only; sections and paragraphs keep
  the normal routes. The map comes from topic_maps.py (built once per site); load()
  places pages published since then (topic_maps.place_pages). The hub-and-spoke links
  that use the map live in cluster_linker.py.

PAGE ROLES
  One cheap Jev Choice per page, once per site, saved in the map:
  intro (explains a topic) / howto / list (checklist, template, examples) /
  compare / product / news / other.

MAIN NAMES
  load(inv, post_url) -> SiteTopics the map + page roles for this site (None if no map);
                                    new pages are placed into it first
  assign_roles(...)                 the page-role question
  topic_order(found, st, order, inv) move first plain mentions to intro pages; returns how many moved
  post_cluster / meaning_candidates the TOPIC_MEANING experiment (off)
  import_test_maps()                CLI: copy topic_test/ maps into the engine

  TOPIC_PIPELINE=1   topic ORDER: walk the post's word links in reading order; the first
                     plain mention of a subtopic ("content refresh") links the page that
                     INTRODUCES it (page roles: introduction / how-to / checklist-template-
                     examples / comparison / product / news), when Jev rated that page a fair
                     fit for the phrase. Later mentions keep the deeper pages. A specific
                     phrase ("content refresh checklist") keeps the page it names.
                     Needs the site's map (topic_maps.py, built once per site) and page roles
                     (one cheap Jev question per page, once per site).

  TOPIC_MEANING=1    (off - measured worse) replaces the fallback's section shortlists with
                     pages from the subtopics each paragraph discusses, inside the post's
                     broad cluster. On 8 test posts, for the 81 editor links the word route
                     missed, today's section shortlist held the editor's page 70% of the time,
                     topic candidates 10% (17% with 30 per paragraph); as an addition to the
                     shortlist they found 1 more page in 81 for ~4 extra candidates per paragraph.

Settings (environment):
  TOPIC_PIPELINE        0     1 = topic order (above)
  TOPIC_INTRO_MIN       0.40  fit the introduction page needs to take a topic's first mention
  TOPIC_PLACE_MAX       300   pages newer than the map are placed one by one up to this many (else: rebuild)
  TOPIC_MEANING         0     1 = the topic-based meaning route (measured worse; kept for tests)
  TOPIC_POST_MIN        1.0   a broad topic is in the post's cluster from this whole-post rating
  TOPIC_PARA_MIN        1.5   a subtopic counts for a paragraph from this rating ...
  TOPIC_SECTION_MIN     2.0   ... or for its whole section from this one
  TOPIC_MEANING_CAP     15    meaning candidates per paragraph
  TOPIC_MEANING_MIN     0.80  Jev relevance a meaning link needs (old fallback: 0.85)
  TOPIC_MEANING_SHARE   0.40  most of the link budget meaning links may take (old: 0.30)
"""
from __future__ import annotations

import _paths  # noqa: F401  (finds the shared core/ folder)
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterable, List, Optional, Set
from urllib.parse import urlparse


# page roles moved to the map app (map_app/topic_maps.py); re-exported for older callers
from topic_maps import COMMERCIAL_TYPES, ROLES, assign_roles  # noqa: E402,F401


def _f(name, d):
    return float(os.environ.get(name, d))


ON = os.environ.get("TOPIC_PIPELINE", "0") == "1"
MEANING = os.environ.get("TOPIC_MEANING", "0") == "1"
POST_MIN = _f("TOPIC_POST_MIN", "1.0")
PARA_MIN = _f("TOPIC_PARA_MIN", "1.5")
SECTION_MIN = _f("TOPIC_SECTION_MIN", "2.0")
MEANING_CAP = int(_f("TOPIC_MEANING_CAP", "15"))
MEANING_MIN = _f("TOPIC_MEANING_MIN", "0.80")
MEANING_SHARE = _f("TOPIC_MEANING_SHARE", "0.40")
INTRO_MIN = _f("TOPIC_INTRO_MIN", "0.40")
PLACE_MAX = int(_f("TOPIC_PLACE_MAX", "300"))



def norm_url(u: str) -> str:
    p = urlparse((u or "").strip())
    return f"{p.netloc.lower()}{p.path.rstrip('/').lower()}"


# ==========================================================================
# 1. the site's map, joined to the engine's inventory
# ==========================================================================
class SiteTopics:
    """The map (topic_maps format) with page ids from the engine's inventory."""

    def __init__(self, m: Dict, inv):
        self.map = m
        self.broad: List[str] = m["broad"]
        self.topics: List[Dict] = m["topics"]
        by_url = {norm_url(p.url): pid for pid, p in inv.pages.items()}
        self.subs_of: Dict[int, List[int]] = {}
        self.broads_of: Dict[int, List[int]] = {}
        self.role: Dict[int, str] = {}
        self.pages_in: Dict[int, List[int]] = defaultdict(list)
        roles = m.get("roles") or []
        for i, row in enumerate(m["pages"]):
            pid = by_url.get(norm_url(row[1]))
            if pid is None:
                continue
            self.subs_of[pid] = list(row[4])
            self.broads_of[pid] = list(row[3])
            if i < len(roles) and roles[i]:
                self.role[pid] = roles[i]
            for s in row[4]:
                self.pages_in[s].append(pid)
        self.intro_of: Dict[int, Set[int]] = {s: {p for p in ps if self.role.get(p) == "intro"}
                                              for s, ps in self.pages_in.items()}

    @property
    def coverage(self) -> float:
        return len(self.subs_of) / max(1, len(self.map["pages"]))


def map_host(inv, post_url: str) -> str:
    return urlparse(post_url).netloc.lower()


def load(inv, post_url: str, jev=None, build: bool = True, say=print) -> Optional[SiteTopics]:
    """The site's map (built once if missing, roles added once if missing)."""
    import topic_maps as tm
    host = map_host(inv, post_url)
    with tm.host_lock(host):              # another refresh of this site may be updating the map
        return _load(tm, inv, host, post_url, jev, build, say)


def _load(tm, inv, host: str, post_url: str, jev, build: bool, say) -> Optional["SiteTopics"]:
    m = tm.load_map(host)
    if m is None and build:
        say(f"topic map: none for {host} yet, building it from the inventory (once per site)...")
        pages = [{"url": p.url, "title": p.title, "meta": p.meta or "", "type": getattr(p, "page_type", "blog") or "blog",
                  "outline": getattr(p, "outline", "")} for p in inv.pages.values()]
        job = tm.MapJob("map", host, "")
        m = tm.build_from_pages(job, host, f"https://{host}", pages, [])
        say(f"topic map: {job.lines[-1] if job.lines else 'built'}")
    if m is None:
        return None
    # pages published since the map was built: place them now (no rebuild)
    known = {norm_url(row[1]) for row in m["pages"]}
    new = [{"url": p.url, "title": p.title, "meta": p.meta or "", "type": getattr(p, "page_type", "blog") or "blog",
            "outline": getattr(p, "outline", "")}
           for p in inv.pages.values() if norm_url(p.url) not in known and urlparse(p.url).netloc.lower() == host]
    import page_types
    lang = page_types.locale(post_url)            # the map covers one language version of the site
    new = [p for p in new if p["type"] not in tm.SKIP_TYPES and p["title"] and page_types.locale(p["url"]) == lang]
    if new and len(new) <= PLACE_MAX:
        say(f"topic map: placing {len(new)} page(s) the map doesn't know yet...")
        r = tm.place_pages(host, m, new, jev or __import__("jev_linker").JevClient())
        say(f"topic map: {r['placed']} placed in existing subtopics, {len(r['new_subtopics'])} new subtopic(s)"
            + (f" ({', '.join(r['new_subtopics'])})" if r["new_subtopics"] else "")
            + f", {r['joined']} older page(s) joined them, {r['unplaced']} left without a subtopic")
    elif new:
        say(f"topic map: {len(new)} pages are newer than the map - too many to place one by one "
            f"(TOPIC_PLACE_MAX={PLACE_MAX}); rebuild the map for this site")
    if not m.get("roles"):
        say(f"topic map: giving {len(m['pages']):,} pages a role in their subtopic (once per site)...")
        m["roles"] = assign_roles(m, jev, outlines={p.url: p.outline for p in inv.pages.values()
                                                    if getattr(p, "outline", "")})
        tm._save(os.path.join(tm._dir(host), "map.json"), m)
    return SiteTopics(m, inv)




# ==========================================================================
# 2. the post's topic profile
# ==========================================================================
def profile(jev, st: SiteTopics, post_title: str, nodes, sections, para_ids: Iterable[str]) -> Dict:
    """{"post": {qid: score}, "section": {si: {...}}, "paragraph": {node_id: {...}}} (0-3 per topic)."""
    import topic_maps as tm
    heads = [n.text for n in nodes if n.tag_name in ("h2", "h3")]
    intro = " ".join(n.text for n in sections[0]["nodes"])[:1500] if sections else ""
    units = [("post", "post", {"article_title": post_title, "headings": " | ".join(heads)[:2500], "intro": intro})]
    for si, s in enumerate(sections):
        units.append(("section", si, {"article_title": post_title, "section_heading": s["heading"],
                                      "section_text": " ".join(n.text for n in s["nodes"])[:3000]}))
    want = set(para_ids)
    sec_of = {n.node_id: si for si, s in enumerate(sections) for n in s["nodes"]}
    for n in nodes:
        if n.node_id in want:
            units.append(("paragraph", n.node_id, {"article_title": post_title,
                                                   "section_heading": sections[sec_of[n.node_id]]["heading"],
                                                   "paragraph": n.text[:2000]}))
    specs = {u: tm._topic_spec(st.broad, st.topics, u) for u in tm.TEXT}
    stage = "topics" if "topics" in jev.stats.tokens else "stage3"

    def run(u):
        level, uid, state = u
        out = {}
        for c in tm._chunks(state, specs[level]):
            out.update(tm._ask(jev, stage, state, c))
        return level, uid, {q: a.get("score", 0.0) for q, a in out.items()}
    res = {"post": {}, "section": {}, "paragraph": {}}
    with ThreadPoolExecutor(8) as ex:
        for level, uid, sc in ex.map(run, units):
            if level == "post":
                res["post"] = sc
            else:
                res[level][uid] = sc
    return res


def _over(sc: Dict[str, float], prefix: str, t: float) -> Dict[int, float]:
    return {int(q[1:]): v for q, v in (sc or {}).items() if q.startswith(prefix) and v >= t}


def post_cluster(st: SiteTopics, prof: Dict) -> Set[int]:
    """Broad topics the whole post belongs to (falls back to its subtopics' broads)."""
    b = set(_over(prof["post"], "B", POST_MIN))
    b |= {st.topics[s]["broad"] for s in _over(prof["post"], "S", POST_MIN)}
    return b


# ==========================================================================
# 3. candidates by meaning
# ==========================================================================
def meaning_candidates(st: SiteTopics, prof: Dict, node_id: str, section: int, cluster: Set[int],
                       blocked: Set[int]) -> List[int]:
    """Pages in the subtopics this paragraph (or its section) discusses, inside the post's cluster."""
    rated: Dict[int, float] = {}
    for s, v in _over(prof["paragraph"].get(node_id, {}), "S", PARA_MIN).items():
        rated[s] = max(rated.get(s, 0), v)
    for s, v in _over(prof["section"].get(section, {}), "S", SECTION_MIN).items():
        rated[s] = max(rated.get(s, 0), v - 0.25)      # the paragraph's own topics first
    out, seen = [], set()
    for s, _ in sorted(rated.items(), key=lambda kv: -kv[1]):
        if st.topics[s]["broad"] not in cluster:
            continue
        # the subtopic's introduction first, then the rest
        for pid in sorted(st.pages_in.get(s, []), key=lambda p: st.role.get(p) != "intro"):
            if pid in blocked or pid in seen:
                continue
            seen.add(pid)
            out.append(pid)
            if len(out) >= MEANING_CAP:
                return out
    return out


# ==========================================================================
# 5. topic order: a topic's first plain mention links its introduction
# ==========================================================================
_W = re.compile(r"[a-z0-9]+")
_STOP = set("the a an of to for and or in on with how what is are your you best guide vs this that do does "
            "can it its by from at as be".split())


def _words(s: str) -> Set[str]:
    return {w for w in _W.findall((s or "").lower()) if w not in _STOP}


def topic_order(found: List, st: SiteTopics, order: Dict[str, int], inv) -> int:
    """
    Walk the post's word links in reading order. For each subtopic, the first link into it
    goes to the subtopic's introduction page instead, when Jev rated that page a fair fit for
    the same phrase (TOPIC_INTRO_MIN) and the phrase is plain - "content refresh", not
    "content refresh checklist" (a word the introduction's title doesn't have means the writer
    meant that specific page). Returns how many links were moved.
    """
    introduced: Set[int] = set()
    moved = 0
    for t in sorted(found, key=lambda t: (order.get(t.node_id, 0), t.start)):
        subs = st.subs_of.get(t.page.id, [])
        fresh = [s for s in subs if s not in introduced]
        introduced.update(subs)
        if not fresh or st.role.get(t.page.id) == "intro" or len(t.anchor.split()) < 2 or getattr(t, "strong", False):
            continue
        alts = getattr(t, "alts", {}) or {}
        best = None
        for s in fresh:
            for pid in st.intro_of.get(s, ()):
                f = alts.get(pid, 0.0)
                if f >= INTRO_MIN and (best is None or f > best[1]):
                    best = (pid, f, s)
        if best is None:
            continue
        pid, f, s = best
        page = inv.get(pid)
        if page is None or not (_words(t.anchor) <= (_words(page.title) | _words(st.topics[s]["name"]))):
            continue                     # a specific phrase: keep the page it names
        t.page, t.score = page, f
        introduced.update(st.subs_of.get(pid, []))
        moved += 1
    return moved


# ==========================================================================
# reuse the topic test's results (python3 topic_engine.py import-test-maps)
# ==========================================================================
def import_test_maps() -> None:
    """
    topic_test/<site>/topics.json + pages.json -> the engine's map files (topic_maps format),
    and topic_test's saved Jev answers -> the engine's answer cache, so a TOPIC_PIPELINE run on
    the test cases doesn't pay again for what the topic test already asked.
    """
    import jev_linker as jl
    import page_types
    import topic_experiment as te
    import topic_maps as tm
    hosts = {}
    for case_dir, _ in te.POSTS:
        meta = json.load(open(os.path.join(case_dir, "case.json"), encoding="utf-8"))
        hosts.setdefault(te.site_of(case_dir), urlparse(meta["site_url"]).netloc.lower())
    for site, host in sorted(hosts.items()):
        tp = te.load(os.path.join(te.OUT, site, "topics.json"))
        pp = te.load(os.path.join(te.OUT, site, "pages.json"))
        if not tp or not pp:
            print(f"  {site}: no topic test results, skipped")
            continue
        broads = tp["broad"]
        bidx = {b: i for i, b in enumerate(broads)}
        info = te.site_pages(site)
        rows = []
        for k, p in pp["pages"].items():
            m = info.get(k, {})
            rows.append([p["title"], m.get("url") or ("https://" + k), page_types.label(m.get("type")) or "",
                         [bidx[b] for b in p["broad"] if b in bidx], p["subs"]])
        data = {"host": host, "site": f"https://{host}", "sitemaps": [], "created": "from topic_test",
                "broad": broads,
                "topics": [{"name": t["name"], "broad": bidx[t["broad"]], "about": t.get("about", ""),
                            "not_for": t.get("not_for", "")} for t in tp["topics"]],
                "pages": rows, "cost": {"jev": 0, "mock": False}}
        old = tm.load_map(host)
        if old and old.get("roles") and len(old["roles"]) == len(rows):
            data["roles"] = old["roles"]
        tm._save(os.path.join(tm._dir(host), "map.json"), data)
        print(f"  {host}: {len(broads)} broad topics, {len(data['topics'])} subtopics, {len(rows):,} pages")
    src = os.path.join(te.OUT, "jev_cache.json")
    if os.path.exists(src):
        cache = jl._load_json(jl.ANSWER_CACHE_PATH, {})
        extra = jl._load_json(src, {})
        n = sum(1 for k in extra if k not in cache)
        cache.update({k: v for k, v in extra.items() if k not in cache})
        jl._save_json(jl.ANSWER_CACHE_PATH, cache)
        print(f"  {n:,} saved Jev answers added to {os.path.basename(jl.ANSWER_CACHE_PATH)}")


if __name__ == "__main__":
    if sys.argv[1:] == ["import-test-maps"]:
        import_test_maps()
    else:
        print(__doc__)
