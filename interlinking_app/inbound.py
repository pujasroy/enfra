"""
inbound.py - links INTO a new post, from the site's older posts.
==================================================================

WHERE IT SITS
  The web app runs it after the new post's own refresh (outbound). Same engine, roles swapped:
  each older post is the post being edited, and the new post is its only link target.

1. WHICH OLDER POSTS (find_sources)
  The other posts of the new post's subtopic(s) in the topical map - only editorial pages (blog
  posts, resources, docs, glossary, templates), never product or company pages. Jev scores each
  one against the new post (one batched request): "would a reader of `page` benefit from a link
  to `article`?". Highest score first; the top INBOUND_TOP that score INBOUND_MIN or more are
  the ones that should link to the new post.

2. WHERE IN EACH ONE (place_link)
  The older post is fetched and run through the normal pipeline with a one-target selector
  (one_target_selector): a phrase that already names the new post -> linked as it is (Jev fit);
  otherwise Jev picks the paragraph and the words -> linked as they are, or MiniMax rewords
  them (with its retry rounds and Jev's rewording check). The older post's own links are never
  touched; it gets at most one link to the new post, none if it already links there.
  Returns the changed paragraph (before / after) and the full updated HTML.

SETTINGS (environment)
  INBOUND              1     0 = off
  INBOUND_TOP          10    most older posts suggested (the highest Jev scores)
  INBOUND_MIN          0.50  Jev score an older post needs to be suggested at all
  INBOUND_PARALLEL     3     older posts worked on at once
  Anchors: the link must tell a reader what the new post is about - Jev decides from its summary
  and outline (term_linker.judge_naming), since a title can be a story ("The Sick Day He Couldn't
  Afford to Take"). Words that don't are reworded by MiniMax, told the post's subject and the title
  words that set it apart from its subtopic (2 tries, the second told why the first failed; Jev
  checks each); if none works the older post is reported "not linked" - a weak link never stays,
  and inbound never falls back to a "Related:" line: the link goes inside a paragraph or nowhere.
  INBOUND_COMMON_SHARE 0.30: a title word this share of the subtopic's titles have doesn't count.
"""
from __future__ import annotations

import _paths  # noqa: F401  (finds the shared core/ folder)
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import quote, urljoin

import cluster_linker
import page_types
import term_linker
from topic_engine import norm_url


def _f(name, d):
    return float(os.environ.get(name, d))


ON = os.environ.get("INBOUND", "1") == "1"
TOP = int(_f("INBOUND_TOP", "10"))
MIN_FIT = _f("INBOUND_MIN", "0.50")
PARALLEL = max(1, int(_f("INBOUND_PARALLEL", "3")))
BROAD_POOL = 60
MENTION_POOL = 15
EDITORIAL = {"blog", "resource", "docs", "glossary", "template"}

Q_INBOUND = ("Would a reader of `page` benefit from a link from it to `article` - because `page` touches on "
             "something `article` covers in more depth or from a useful angle?")
INBOUND_TRUE = "Yes: a reader of the page would want to read the article next; a link to it belongs in the page"
INBOUND_FALSE = "No: a different subject, or only loosely connected - a link would distract the reader"


@dataclass
class Source:
    page: object                 # inventory Page
    kind: str                    # "same subtopic"
    fit: float = 0.0
    found_by: str = ""           # the name of the subtopic both posts are in


# ==========================================================================
# 1. which older posts
# ==========================================================================
def key_phrases(title: str, limit: int = 3) -> List[str]:
    """The new post's naming phrases, longest first (what an older post would call it)."""
    out = []
    head = re.split(r"\s*[:?!|]\s*|\s+[-–—]\s+", (title or "").strip())[0].strip().lower()
    if len(head.split()) >= 2:
        out.append(head)
    for ph in term_linker.title_phrases(title):
        if len(ph.split()) >= 2 and ph not in out:
            out.append(ph)
    # the name itself before a full title with its ": 25 steps" / "? (and how)" tail
    out.sort(key=lambda ph: (bool(re.search(r"[:?!()]", ph)), -len(ph.split())))
    return out[:limit]


def wp_mentions(site: str, phrases: List[str], by_url: Dict[str, int],
                fetch: Optional[Callable[[str], str]] = None) -> Dict[int, str]:
    """{page id: phrase} - posts the site's own WordPress search finds for each phrase.
    Empty when the site isn't WordPress (or its API is closed)."""
    if not phrases:
        return {}
    if fetch is None:
        import sitemap_source
        fetch = sitemap_source.fetch
    out: Dict[int, str] = {}
    for ph in phrases:
        url = f"{site.rstrip('/')}/wp-json/wp/v2/search?search={quote(ph)}&per_page=20&type=post"
        try:
            rows = json.loads(fetch(url))
        except Exception:
            return out                   # not WordPress, or blocked: cluster candidates only
        for r in rows if isinstance(rows, list) else []:
            pid = by_url.get(norm_url(str(r.get("url") or r.get("link") or "")))
            if pid is not None:
                out.setdefault(pid, ph)
        if len(out) >= MENTION_POOL:
            break
    return out


def rank(jev, new_state: Dict, pids: List[int], inv) -> Dict[int, float]:
    """One Jev yes/no per older post: would its reader benefit from a link to the new post?"""
    import topic_maps as tm
    spec = {}
    for pid in pids:
        p = inv.get(pid)
        spec[f"p{pid}"] = {"type": "noul", "criteria": {"true": INBOUND_TRUE, "false": INBOUND_FALSE},
                           "instructions": {"page": tm._page_obj(p.title, p.meta or "", getattr(p, "page_type", ""),
                                                                 getattr(p, "outline", "")),
                                            "question": Q_INBOUND}}
    if not spec:
        return {}
    ans = tm._batched(jev, "cluster", new_state, spec)
    return {pid: ans.get(f"p{pid}", {}).get("noul", 0.0) for pid in pids}


def find_sources(jev, inv, st, new_id: int, new_state: Dict, site: str = "", say=print,
                 search: bool = False, fetch=None) -> Tuple[List[Source], List[Source], str]:
    """(the older posts that should link to the new post - best first, the ones just below the
    cut, a note). Only the new post's own subtopic(s). `site`, `search` and `fetch` are unused
    (kept so older callers still work)."""
    if st is None or not st.subs_of.get(new_id):
        return [], [], "the new post isn't in a subtopic of the map yet - no cluster to link in from"

    def editorial(pid):
        p = inv.get(pid)
        return p is not None and pid != new_id and (getattr(p, "page_type", "blog") or "blog") in EDITORIAL

    sub_of: Dict[int, str] = {}
    for s in st.subs_of.get(new_id, []):
        for pid in st.pages_in.get(s, []):
            if editorial(pid):
                sub_of.setdefault(pid, st.topics[s].get("name", ""))
    if not sub_of:
        return [], [], "no other posts in the new post's subtopic yet"
    fits = rank(jev, new_state, sorted(sub_of), inv)
    ranked = sorted((Source(inv.get(p), "same subtopic", fits.get(p, 0.0), sub_of[p]) for p in sub_of),
                    key=lambda s: -s.fit)
    picked = [s for s in ranked if s.fit >= MIN_FIT][:TOP]
    left = [s for s in ranked if s not in picked][:10]
    names = sorted(set(sub_of.values()))
    note = (f"{len(sub_of)} other posts in the subtopic ({', '.join(names)}); Jev scored each against the new "
            f"post - the top {len(picked)} (score {MIN_FIT:.2f}+) should link to it")
    say(f"inbound: {note}")
    return picked, left, note


# ==========================================================================
# 3. the anchor must name what the new post is about
# ==========================================================================
# Jev can pick words that are ABOUT the new post's subject without naming it ("stopping without
# medical supervision" -> "Can I Detox From Alcohol at Home?"). A reader can't tell from those
# words where the link goes, so they're reworded to name it ("detoxing from alcohol without
# medical supervision"). Inbound only: the outbound links are untouched by this.
_GENERIC = {"guide", "tips", "ways", "things", "really", "actually", "mean", "means", "know", "need",
            "everything", "complete", "ultimate", "best", "top", "should", "might", "help", "helps",
            "can", "could", "will", "would", "does", "do", "did", "much", "many", "long", "get", "make"}

REWORD_SYSTEM = """You fix the words of one internal link in a blog paragraph.
The linked words must NAME the subject of the page they link to, so a reader knows where the link goes,
and the sentence must still read naturally and mean the same thing.
Answer with ONLY a JSON object: {"old": "...", "new": "...", "anchor": "..."}
- old: words copied EXACTLY from the paragraph (same spelling, punctuation and case) - the linked words,
  plus at most 3 words right before or after them if the grammar needs them changed too.
- new: what replaces `old`. At most 4 words longer than `old`.
- anchor: the part of `new` that becomes the link (2 to 8 words). It must name the page's subject
  in plain words a reader would use (e.g. "alcohol detox", "detoxing from alcohol at home").
Do not change anything else. Do not add facts the paragraph doesn't already say."""


COMMON_SHARE = _f("INBOUND_COMMON_SHARE", "0.30")   # a title word this share of the subtopic's titles have
                                                     # doesn't tell its pages apart


def _stem(w: str) -> str:
    w = re.sub(r"[^a-z0-9]", "", w.lower())
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def subject_words(title: str, common=frozenset()) -> set:
    """The words that say what a page is about (its title minus filler), stemmed. `common`: words most
    titles in its subtopic share ("deepfake" in a deepfake cluster) - they don't tell its pages apart,
    so they don't count, unless nothing else is left."""
    out = set()
    for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", title or ""):
        lw = w.lower()
        if lw in term_linker.STOP or lw in _GENERIC or len(lw) < 3:
            continue
        out.add(_stem(lw))
    return (out - set(common)) or out


def common_words(titles: List[str], share: float = COMMON_SHARE) -> set:
    """Stemmed title words that at least `share` of these titles have."""
    from collections import Counter
    sets = [subject_words(t) for t in titles if t]
    if len(sets) < 4:
        return set()
    n = Counter(w for s in sets for w in s)
    return {w for w, k in n.items() if k >= share * len(sets)}


def names_page(anchor: str, title: str, common=frozenset()) -> bool:
    """Does the anchor say what the page is about - one of the title words that set it apart?"""
    subj = subject_words(title, common)
    return not subj or bool({_stem(w) for w in re.findall(r"[A-Za-z0-9']+", anchor or "")} & subj)


def names_ok(jev, anchor: str, page, paragraph: str, common=frozenset()) -> Tuple[bool, float]:
    """Do these words tell a reader what the new post is about? Jev decides (from its summary and outline -
    a title like "The Sick Day He Couldn't Afford to Take" names a story, not a subject); without Jev,
    the title-word rule (names_page). Returns (ok, Jev's score or -1)."""
    if jev is not None:
        try:
            sc = term_linker.judge_naming(jev, [(paragraph, anchor, page)])[0]
            return sc >= term_linker.NAMES_KEEP, sc
        except Exception:
            pass
    return names_page(anchor, page.title, common), -1.0


def _ask_reword(paragraph: str, anchor: str, page, common=frozenset(), why: str = "") -> Optional[Dict]:
    import llm_proposer_minimax as mm
    key = sorted(subject_words(page.title, common))
    user = (f"PARAGRAPH:\n{paragraph}\n\nLINKED WORDS NOW: \"{anchor}\"\n\n"
            f"PAGE IT LINKS TO: \"{page.title}\"" + (f" - {page.meta}" if getattr(page, "meta", "") else "")
            + (f"\nWHAT IT COVERS: {page.outline[:500]}" if getattr(page, "outline", "") else "") +
            f"\n\nThe linked words don't say what that page is about. Fix them: the anchor should name the page's "
            f"SUBJECT as a reader would put it (from its description and what it covers - it doesn't have to "
            f"repeat the title). Words that set it apart from similar pages: {', '.join(key)}."
            + (f"\n\nYOUR LAST TRY DIDN'T WORK: {why} Write it differently." if why else ""))
    resp = mm._call_with_retry(user, REWORD_SYSTEM, label="inbound anchor")
    text = re.sub(r"<think>.*?(</think>|$)", "", resp.choices[0].message.content or "", flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    try:
        data = json.loads(m.group(0)) if m else None
    except ValueError:
        data = None
    if not isinstance(data, dict) or not all(isinstance(data.get(k), str) and data[k].strip()
                                             for k in ("old", "new", "anchor")):
        return None
    return {k: data[k].strip() for k in ("old", "new", "anchor")}


def _overlaps(text: str, old: str, anchor: str) -> bool:
    """`old` is in the paragraph and covers at least part of the linked words."""
    i, j = text.find(old), text.find(anchor)
    return i >= 0 and j >= 0 and i < j + len(anchor) and j < i + len(old)


def _swap_anchor(html: str, href: str, old_anchor: str, fix: Dict, style: Optional[Dict] = None) -> Optional[str]:
    """Replace `old` (which contains the linked words) with `new`, the link sitting on `anchor`.
    None if it can't be done exactly (then the link stays as it was)."""
    from bs4 import BeautifulSoup, NavigableString
    soup = BeautifulSoup(html, "html.parser")
    a = soup.find("a", href=href)
    if a is None or a.get_text() != old_anchor:
        return None
    attrs = dict(a.attrs)
    parent = a.parent
    a.unwrap()
    parent.smooth()
    hits = [s for s in parent.find_all(string=True, recursive=False) if fix["old"] in s]
    if len(hits) != 1 or str(hits[0]).count(fix["old"]) != 1:
        return None
    s = str(hits[0])
    i = s.index(fix["old"])
    j = fix["new"].index(fix["anchor"])
    before = s[:i] + fix["new"][:j]
    after = fix["new"][j + len(fix["anchor"]):] + s[i + len(fix["old"]):]
    link = soup.new_tag("a", attrs=attrs)
    link.string = fix["anchor"]
    head = NavigableString(before)
    hits[0].replace_with(head)
    head.insert_after(link)
    if after:
        link.insert_after(NavigableString(after))
    return str(soup)


def name_the_page(jev, res_html: str, href: str, anchor: str, page, paragraph: str,
                  common=frozenset(), tries: int = 2) -> Tuple[Optional[Dict], str]:
    """If `anchor` doesn't name `page`, ask MiniMax to reword it so it does (a second try is told why
    the first failed), check it with Jev, and apply it.
    Returns ({"html", "anchor", "old", "new"}, "") when reworded; (None, "") when the anchor already
    names the page; (None, why) when it doesn't and no rewording worked - the link must not stay."""
    ok, sc = names_ok(jev, anchor, page, paragraph, common)
    if ok:
        return None, ""
    print(f'  [inbound] "{anchor}" doesn\'t say what the new post is about'
          + (f" (Jev {sc:.2f}, needs {term_linker.NAMES_KEEP:.2f})" if sc >= 0 else "") + " - rewording it")
    why = ""
    for attempt in range(1, tries + 1):
        try:
            fix = _ask_reword(paragraph, anchor, page, common, why)
        except Exception as exc:
            why = f"no answer from MiniMax ({type(exc).__name__})"
            print(f'  [inbound] rewording "{anchor}" (try {attempt}): {why}')
            continue
        if not fix:
            why = "the answer wasn't the JSON object asked for"
        elif fix["anchor"] not in fix["new"]:
            why = f'"anchor" ("{fix["anchor"]}") must be part of "new" ("{fix["new"]}")'
        elif not _overlaps(paragraph, fix["old"], anchor):
            why = f'"old" ("{fix["old"]}") must be words of the paragraph that include or overlap "{anchor}"'
        elif len(fix["anchor"].split()) > 8 or len(fix["new"].split()) > len(fix["old"].split()) + 4:
            why = f'"{fix["new"]}" changes too many words'
        else:
            score = 1.0
            if term_linker.REWORD_CHECK and jev is not None:
                try:
                    shown = fix["new"].replace(fix["anchor"], f'[{fix["anchor"]}]', 1)
                    score = term_linker.judge_rewordings(jev, [(paragraph, fix["old"], shown, page)])[0]
                except Exception:
                    score = 1.0
            if score < term_linker.REWORD_KEEP:
                why = (f'Jev: "{fix["old"]}" -> "{fix["new"]}" changes what the sentence says or reads awkwardly '
                       f"(score {score:.2f}, needs {term_linker.REWORD_KEEP:.2f})")
            else:
                html = _swap_anchor(res_html, href, anchor, fix)
                if html is not None:
                    print(f'  [inbound] reworded "{fix["old"]}" -> "{fix["new"]}" (try {attempt})')
                    return {"html": html, "anchor": fix["anchor"], "old": fix["old"], "new": fix["new"]}, ""
                why = f'"{fix["old"]}" isn\'t one unbroken piece of the paragraph\'s text'
        print(f'  [inbound] rewording "{anchor}" (try {attempt}) didn\'t work: {why}')
    return None, why


# ==========================================================================
# 2. where in each one
# ==========================================================================
def one_target_selector(target_id: int, fit: float, common=frozenset()) -> Callable:
    """A select_targets for pipeline.refresh_internal_links that only ever links `target_id`. Words are
    linked as they are only when they name what sets the new post apart (names_page); otherwise
    MiniMax rewords them."""
    import jev_linker as jl

    def select(parsed, post_id, inv, site_key, force_node_ids=(), jev=None, site_anchors=None, settings=None):
        stats = jl.JevStats()
        jev = jev or jl.JevClient(stats=stats)
        stats = jev.stats
        target = inv.get(target_id)
        me = inv.get(post_id)
        nodes = parsed.nodes
        decisions: Dict[str, jl.NodeDecision] = {}
        if target is None:
            stats.inbound_note = "the new post isn't in the site's page list"
            return decisions, stats
        by_url = {norm_url(p.url): pid for pid, p in inv.pages.items()}
        base = me.url if me else ""
        if any(by_url.get(norm_url(urljoin(base, (l.href or "").strip()))) == target_id
               for n in nodes for l in getattr(n, "existing_links", []) or []):
            stats.inbound_note = "already links to the new post"
            return decisions, stats
        linkable = [n for n in nodes if jl.is_linkable(n, jl.LINK_HEADINGS)]
        sections = jl.build_sections(nodes)
        sec_of = {n.node_id: si for si, sec in enumerate(sections) for n in sec["nodes"]}
        order = {n.node_id: i for i, n in enumerate(nodes)}
        title = me.title if me else ""

        # a. a phrase that already names the new post. Every page of the site is a candidate, so a
        #    phrase that is ANOTHER page's name ("Best Content Optimization Tools") goes to that page
        #    in Jev's eyes - it's only kept when the new post is Jev's best page for it.
        others = [pid for pid in inv.pages if pid != target_id]
        index = term_linker.TermIndex(inv, exclude_ids=[post_id], site_anchors=site_anchors)

        def judge(n):
            spans = [sp for sp in index.find_spans(n) if target_id in sp.candidates]
            if not spans:
                return []
            state = {"article_title": title, "paragraph": n.text,
                     "surrounding_text": jl._context(n, sections[sec_of[n.node_id]]["nodes"])}
            return [t for t in term_linker.judge_paragraph(jev, state, spans, inv) if t.page.id == target_id]
        with ThreadPoolExecutor(max_workers=jl.CONCURRENCY) as pool:
            found = [t for ts in pool.map(judge, linkable) for t in ts]
        found += term_linker.title_matches(linkable, inv, exclude_ids=others)
        crowd = term_linker.Crowding(nodes)
        opening, intro = term_linker.post_layout([n for n in nodes if jl.is_linkable(n, jl.LINK_HEADINGS)
                                                  or n.tag_name in jl.HEADING_TAGS])
        text_of = {n.node_id: n.text for n in nodes}
        found = [t for t in found if names_ok(jev, t.anchor, target, text_of.get(t.node_id, ""), common)[0]]
        chosen = term_linker.select_links(found, order, 1, crowd=crowd, opening=opening, intro=intro,
                                          layout=term_linker.block_layout(nodes))
        if chosen:
            t = chosen[0]
            d = decisions[t.node_id] = jl.NodeDecision(
                t.node_id, target, [target], t.score, False, f'inbound: "{t.anchor}" names the new post (fit {t.score:.2f})',
                {target_id: t.score}, target_id, [target_id], sec_of.get(t.node_id, 0), "term")
            d.term_links.append(t)
            jl.refine_spans(jev, decisions, nodes, stats, print)
            stats.inbound_note = "a phrase in the post already names the new post"
            return decisions, stats

        # b. Jev picks the paragraph and the words; MiniMax rewords them if they need it
        heads = [n.text for n in nodes if n.tag_name in ("h2", "h3")]
        post_state = {"article": {"title": title, "headings": " | ".join(heads)[:2000],
                                  "intro": " ".join(n.text for n in linkable[:3])[:1200]}}
        options = [n for n in linkable if n.node_id != opening and n.tag_name not in jl.HEADING_TAGS
                   and len(n.text.split()) >= 8]
        ct = cluster_linker.ClusterTarget(target, "spoke", fit)
        quiet = [n for n in options if crowd.fits(n.node_id)]
        picks = cluster_linker._pick_paragraphs(jev, post_state, [ct], quiet)
        if target_id not in picks and len(quiet) < len(options):
            picks = cluster_linker._pick_paragraphs(jev, post_state, [ct], options)
        ranked = picks.get(target_id) or []
        ranked = [ranked] if isinstance(ranked, str) else list(ranked)
        by_node = {n.node_id: n for n in nodes}
        if not ranked or ranked[0] not in by_node:
            stats.inbound_note = "Jev found no paragraph about what the new post covers"
            return decisions, stats
        items = [(target, by_node[nid], cluster_linker.link_spans_of(by_node[nid])) for nid in ranked[:2] if nid in by_node]
        words = cluster_linker._pick_phrases(jev, post_state, items)
        nid = ranked[0]
        w = words.get((nid, target_id))
        if w:
            phrase_fit = (cluster_linker._rate_phrases(jev, post_state, [(target, by_node[nid], w[1])]) or [0.0])[0]
            stats.inbound_words = (w[1], round(phrase_fit, 2))
            if (phrase_fit >= cluster_linker.PHRASE_DIRECT and term_linker.anchor_ok(w[1], phrase_fit)
                    and names_ok(jev, w[1], target, by_node[nid].text, common)[0]):
                t = term_linker.TermLink(nid, w[1], w[0], target, phrase_fit, 0.0, {})
                d = decisions[nid] = jl.NodeDecision(
                    nid, target, [target], phrase_fit, False, f'inbound: Jev picked "{w[1]}" (fit {phrase_fit:.2f})',
                    {target_id: phrase_fit}, target_id, [target_id], sec_of.get(nid, 0), "term")
                d.term_links.append(t)
                stats.inbound_note = "Jev picked the words; they work as they are"
                return decisions, stats
        d = decisions[nid] = jl.NodeDecision(
            nid, target, [target], fit, False, "inbound: MiniMax writes the anchor in the paragraph Jev picked",
            {target_id: fit}, target_id, [target_id], sec_of.get(nid, 0), "cluster")
        d.cluster_pages.append(target)
        d.cluster_fit[target_id] = fit
        if w:
            d.cluster_phrases[target_id] = w[1]
        if len(ranked) > 1 and ranked[1] in by_node:
            w2 = words.get((ranked[1], target_id))
            stats.cluster_backups = {target_id: (ranked[1], w2[1] if w2 else "")}
        stats.inbound_note = "MiniMax rewords the words Jev picked"
        return decisions, stats

    return select


def _block_of(soup, href: str):
    a = soup.find("a", href=href)
    if a is None:
        return None, None
    block = a.find_parent(["p", "li", "td", "blockquote", "h2", "h3", "h4", "h5", "h6", "div"])
    return a, block


def place_link(src: Source, html: str, new_url: str, new_title: str, make_site: Callable, detect_page: Callable,
               highlight: Callable, jev=None, target=None, common=frozenset()) -> Dict:
    """Run the pipeline on one older post with the new post as its only target. The result for the
    inbound screen: status, anchor, how, the changed paragraph before / after, the full updated HTML."""
    import pipeline
    from bs4 import BeautifulSoup
    page = detect_page(html, src.page.url)
    wp = make_site(page)
    wp.allow_related_line = False         # inbound: the link goes inside a paragraph, or the post isn't linked
    res = pipeline.refresh_internal_links(wp.post_id, wp, dry_run=True,
                                          select=one_target_selector(wp.target_id, src.fit, common))
    words = getattr(res.jev_stats, "inbound_words", None) if res.jev_stats else None
    out = {"url": src.page.url, "title": src.page.title, "kind": src.kind, "fit": round(src.fit, 3),
           "found_by": src.found_by, "note": getattr(res.jev_stats, "inbound_note", "") if res.jev_stats else "",
           "jev_cost": float(getattr(res.jev_stats, "cost", 0.0) or 0.0) if res.jev_stats else 0.0,
           "jev_words": words[0] if words else "", "jev_words_fit": words[1] if words else None,
           "before_html": res.original_html, "after_html": res.new_html, "after_html_clean": res.new_html}
    src_target = target or SimpleNamespace(title=new_title, meta="", page_type="blog", outline="")
    if jev is None:
        import jev_linker
        jev = jev_linker.JevClient()
    edit = next((e for e in res.applied_edits if (e.new_href or "").rstrip("/") == new_url.rstrip("/")), None)
    if edit is None or not res.safety_check_passed:
        why = out["note"] or "no paragraph could carry the link"
        for p, r in res.rejected:
            if p.target_post_id == wp.target_id:
                why = f'"{p.generated_text or p.new_anchor_text}" was refused: {r}'
        if edit is not None and not res.safety_check_passed:
            why = "the safety check refused the change: " + "; ".join(res.safety_check_notes)[:200]
        out.update({"status": "not linked", "why": why, "after_html": res.original_html,
                    "after_html_clean": res.original_html})
        return out
    op = edit.operation.value
    renamed = None
    if op != "RELATED_LINE":
        para = next((n.text for n in pipeline.parse_post(res.original_html).nodes if n.node_id == edit.node_id), "")
        renamed, failed = name_the_page(jev, res.new_html, edit.new_href, edit.new_anchor_text, src_target, para,
                                        common)
        if failed:                    # words that don't name the new post never stay as its link
            out.update({"status": "not linked", "paragraph_id": edit.node_id,
                        "why": f'"{edit.new_anchor_text}" doesn\'t name what sets the new post apart, and rewording '
                               f"it didn't work: {failed}",
                        "after_html": res.original_html, "after_html_clean": res.original_html})
            return out
    if renamed:
        res.new_html = renamed["html"]
        out["after_html_clean"] = renamed["html"]
    how = ("added as a \"Related:\" line after the paragraph" if op == "RELATED_LINE" else
           f'MiniMax reworded "{edit.match_anchor_text}" to "{edit.replacement_text or edit.new_anchor_text}"'
           if op == "GENERATED_INJECTION" else
           "a phrase in the post already names it" if "names the new post" in (out["note"] or "") or
           "phrase in the post" in (out["note"] or "") else "words Jev picked, linked as they are")
    after_soup = BeautifulSoup(res.new_html, "html.parser")
    a, block = _block_of(after_soup, edit.new_href)
    # the paragraph as it was: the edit names its node, and the original HTML parses to the same nodes
    # (matching on the first words of the text missed whenever the rewording changed them, or the
    # inline tags spaced the text differently)
    node = next((n for n in pipeline.parse_post(res.original_html).nodes if n.node_id == edit.node_id), None)
    before_text = node.text if node is not None else ""
    if renamed:
        how = f'"{renamed["old"]}" reworded to "{renamed["new"]}" so the link names the new post (MiniMax, checked by Jev)'
    out.update({"status": "linked", "anchor": renamed["anchor"] if renamed else edit.new_anchor_text, "how": how,
                "paragraph_id": edit.node_id,
                "operation": "GENERATED_INJECTION" if renamed else op,
                "needs_review": bool(edit.requires_review) or bool(renamed),
                "after_html": highlight(res.new_html, edit.new_href),
                "paragraph_before": before_text,
                "paragraph_after": highlight(str(block), edit.new_href) if block is not None else ""})
    return out


def run(jev, inv, st, new_id: int, new_state: Dict, new_url: str, new_title: str, site: str,
        make_site: Callable, detect_page: Callable, highlight: Callable, fetch: Callable,
        say=print, search: bool = True) -> Dict:
    """Everything the inbound screen shows."""
    sources, left, note = find_sources(jev, inv, st, new_id, new_state, site, say=say, search=search, fetch=fetch)
    # title words most of the subtopic shares don't say which post a link goes to
    sub_titles = [inv.get(pid).title for sb in (st.subs_of.get(new_id, []) if st else [])
                  for pid in st.pages_in.get(sb, []) if inv.get(pid) is not None]
    common = common_words(sub_titles)
    target = inv.get(new_id)
    if target is not None:
        say(f"inbound: an anchor must name one of: {', '.join(sorted(subject_words(target.title, common)))}"
            + (f" (shared by most of the subtopic, so not enough alone: {', '.join(sorted(common))})" if common else ""))

    def one(src: Source) -> Dict:
        try:
            html = fetch(src.page.url)
        except Exception as exc:
            return {"url": src.page.url, "title": src.page.title, "kind": src.kind, "fit": round(src.fit, 3),
                    "found_by": src.found_by, "status": "not linked",
                    "why": f"couldn't open the page ({type(exc).__name__})"}
        try:
            return place_link(src, html, new_url, new_title, make_site, detect_page, highlight, jev=jev,
                              target=target, common=common)
        except Exception as exc:        # one older post failing never sinks the others
            return {"url": src.page.url, "title": src.page.title, "kind": src.kind, "fit": round(src.fit, 3),
                    "found_by": src.found_by, "status": "not linked",
                    "why": f"{type(exc).__name__}: {str(exc)[:160]}"}

    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        results = list(pool.map(one, sources))
    linked = sum(1 for r in results if r.get("status") == "linked")
    say(f"inbound: {linked} of {len(results)} older posts now link to the new post")
    cost = float(getattr(getattr(jev, "stats", None), "cost", 0.0) or 0.0) + sum(r.get("jev_cost", 0.0) for r in results)
    return {"status": "done", "note": note, "sources": results, "jev_cost": round(cost, 4),
            "naming_words": sorted(subject_words(target.title, common)) if target is not None else [],
            "common_words": sorted(common),
            "considered": [{"url": s.page.url, "title": s.page.title, "kind": s.kind, "fit": round(s.fit, 3)}
                           for s in left]}
