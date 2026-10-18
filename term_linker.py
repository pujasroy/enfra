"""
term_linker.py
==============
Term-first internal linking - how human editors actually link.

Editors link a short TERM that appears in the text ("machine learning",
"APIs", "MCP servers") to the page that EXPLAINS that term. So instead of
asking "which page fits this paragraph?" and then hunting for anchor text:

  1. TERM INDEX (code, free): every inventory page contributes terms from its
     title and URL slug ("Machine learning vs. AI: What's the difference?" ->
     "machine learning", "ai"), plus anchors the site itself already uses for
     that page (site_anchors.py). Terms shared by too many pages are dropped.
  2. MATCH (code, free): find those terms verbatim in each paragraph. The
     anchor is the exact text in the paragraph, so it can never be invented.
  3. JUDGE (Jev, one call per paragraph): for each matched term, one Choice
     over the pages that carry it ("which page is the main explainer of
     'machine learning' here?") plus one Noul per page (absolute yes/no).
  4. SELECT (code): best-scoring term->page pairs across the post, each page
     once, first mention preferred, at most N per paragraph, within a link
     budget derived from the post's length.

The result is deterministic INJECTION edits - no LLM writes the anchor.

Settings (env vars):
  TERM_KEEP             0.70   Noul score needed to link a term
  TERM_MAX_CANDIDATES   8      pages judged per term
  TERM_MAX_SPANS        8      terms judged per paragraph
  TERM_MAX_DF_SINGLE    12     a one-word term shared by more pages than this is too vague
  TERM_MAX_DF_MULTI     40     same, for multi-word terms
  LINK_DENSITY          1.0    link budget: links per 100 words of the post
  MAX_LINKS_PER_NODE    2      links per paragraph
  FIRST_MENTION_SLACK   0.10   a later mention only wins if it scores this much higher
"""
from __future__ import annotations

import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

from inventory import Inventory, Page


def _f(name, d):
    return float(os.environ.get(name, d))


def _i(name, d):
    return int(os.environ.get(name, d))


TERM_KEEP = _f("TERM_KEEP", "0.70")
MAX_CANDIDATES = _i("TERM_MAX_CANDIDATES", "8")
MAX_SPANS = _i("TERM_MAX_SPANS", "8")
MAX_DF_SINGLE = _i("TERM_MAX_DF_SINGLE", "12")
MAX_DF_MULTI = _i("TERM_MAX_DF_MULTI", "40")
LINK_DENSITY = _f("LINK_DENSITY", "1.0")
MAX_LINKS_PER_NODE = _i("MAX_LINKS_PER_NODE", "2")
FIRST_MENTION_SLACK = _f("FIRST_MENTION_SLACK", "0.10")
MAX_TERM_WORDS = 4

STOP = set("""a an the of to for and or in on with at by from into about as is are be your you our
we it its this that these those how what why when where which who vs versus do does can will
should using use than then""".split())
# words that never make a term on their own (and never start/end one)
GENERIC = set("""guide guides best top tips tip ways way examples example explained complete ultimate
everything need know step steps beginner beginners intro introduction new free list overview
review reviews difference differences better more most get getting start started started make
making build building work works working help helps app apps tool tools software platform
platforms thing things idea ideas strategy strategies template templates benefit benefits
learn feature features update updates case study studies part how-to one two three
five seven ten year years today now really good great simple easy quick fast key""".split())
# keep "learning" usable inside multi-word terms like "machine learning"
SINGLE_ONLY_GENERIC = {"learning", "tools", "software", "apps", "platform", "data", "ai", "automation"}

WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.\-']*[A-Za-z0-9+#]|[A-Za-z0-9]")


def _singular(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is", "os")):
        return w[:-1]
    return w


def norm_tokens(words: Iterable[str]) -> Tuple[str, ...]:
    out = []
    for w in words:
        w = w.strip(".'-")
        if len(w) > 2 and w.endswith("s") and w[:-1].isupper():   # APIs -> API, LLMs -> LLM
            w = w[:-1]
        out.append(_singular(w.lower()))
    return tuple(out)


def _title_head(title: str) -> List[str]:
    """The naming part(s) of a title: 'What is X? Everything...' -> ['X']; 'A vs. B' -> ['A', 'B'];
    'Robotic process automation (RPA)' -> [..., 'RPA']."""
    acronyms = [a for a in re.findall(r"\(([A-Za-z][A-Za-z0-9.&-]{1,12})\)", title) if any(c.isupper() for c in a)]
    t = re.sub(r"\(.*?\)", " ", title)
    t = re.split(r"[:?|–—]| - ", t)[0]
    t = re.sub(r"^\s*(what('s| is| are)|how to|why|when to|the \d+ best|\d+ best|the best|best|"
               r"introducing|a guide to|the ultimate guide to|guide to)\s+", "", t, flags=re.I)
    t = re.sub(r"^\s*(an?|the)\s+", "", t, flags=re.I)
    t = re.sub(r"\s+(in|for) 20\d\d\s*$", "", t, flags=re.I)
    t = re.sub(r"\s+(explained|guide|overview)\s*$", "", t, flags=re.I)
    parts = re.split(r"\s+vs\.?\s+|\s+versus\s+", t, flags=re.I)
    return [p.strip(" .,'\"") for p in parts if p.strip(" .,'\"")] + acronyms


def _slug_words(url: str) -> List[str]:
    slug = url.rstrip("/").rsplit("/", 1)[-1]
    slug = re.sub(r"\.(html?|php)$", "", slug)
    return [w for w in slug.split("-") if w and not w.isdigit()]


def _ok_term(tokens: Tuple[str, ...], raw: List[str]) -> bool:
    if not tokens or len(tokens) > MAX_TERM_WORDS:
        return False
    if tokens[0] in STOP or tokens[-1] in STOP or tokens[0] in GENERIC or tokens[-1] in GENERIC:
        return False
    if len(tokens) == 1:
        w = tokens[0]
        bare = raw[0].rstrip("s") if len(raw) == 1 else ""
        acronym = len(raw) == 1 and len(bare) >= 2 and bare.isupper() and len(bare) <= 6
        if w in SINGLE_ONLY_GENERIC or (len(w) < 4 and not acronym) or w.isdigit():
            return False
    return True


def _ngrams(words: List[str]):
    for n in range(1, min(MAX_TERM_WORDS, len(words)) + 1):
        for i in range(len(words) - n + 1):
            yield words[i:i + n]


@dataclass
class Span:
    node_id: str
    start: int
    end: int
    text: str
    key: Tuple[str, ...]
    candidates: List[int]      # page ids, best first


class TermIndex:
    def __init__(self, inv: Inventory, exclude_ids: Iterable[int] = (),
                 site_anchors: Optional[Dict[str, Dict[str, int]]] = None):
        excl = set(exclude_ids)
        weights: Dict[Tuple[str, ...], Dict[int, float]] = defaultdict(dict)

        def add(raw_words: List[str], pid: int, w: float):
            key = norm_tokens(raw_words)
            if _ok_term(key, raw_words):
                weights[key][pid] = max(weights[key].get(pid, 0.0), w)

        url_to_id = {p.url.rstrip("/"): pid for pid, p in inv.pages.items()}
        for pid, page in inv.pages.items():
            if pid in excl:
                continue
            for head in _title_head(page.title):
                hw = WORD_RE.findall(head)
                add(hw, pid, 1.0)                      # the full naming phrase
                for g in _ngrams(hw):
                    if len(g) < len(hw):
                        add(g, pid, 0.55 if len(g) > 1 else 0.35)
            sw = _slug_words(page.url)
            add(sw, pid, 0.9)
            for g in _ngrams(sw):
                if len(g) < len(sw):
                    add(g, pid, 0.5 if len(g) > 1 else 0.3)

        # anchors the site already uses for a page are the strongest signal
        for anchor, targets in (site_anchors or {}).items():
            aw = WORD_RE.findall(anchor)
            for url, count in targets.items():
                pid = url_to_id.get(url.rstrip("/"))
                if pid is not None and pid not in excl:
                    add(aw, pid, 1.2 + min(0.3, 0.05 * count))

        self.terms: Dict[Tuple[str, ...], List[int]] = {}
        self.weight: Dict[Tuple[str, ...], float] = {}
        for key, pages in weights.items():
            limit = MAX_DF_SINGLE if len(key) == 1 else MAX_DF_MULTI
            if len(pages) > limit:
                # A common term ("API", "MCP") stays only if some page is ITS
                # explainer (the term is that page's whole title head or slug,
                # or the site uses it as an anchor) - and only those pages count.
                pages = {pid: w for pid, w in pages.items() if w >= 0.9}
                if not pages:
                    continue
            ranked = sorted(pages.items(), key=lambda kv: (-kv[1], len(inv.get(kv[0]).title)))
            self.terms[key] = [pid for pid, _ in ranked[:MAX_CANDIDATES]]
            self.weight[key] = ranked[0][1]
        self.max_len = max((len(k) for k in self.terms), default=0)

    def find_spans(self, node, skip_keys: Set[Tuple[str, ...]] = frozenset()) -> List[Span]:
        """Verbatim term occurrences in a paragraph, longest match first, non-overlapping."""
        text = node.text
        toks = [(m.group(0), m.start(), m.end()) for m in WORD_RE.finditer(text)]
        linked = [(text.find(l.anchor_text), text.find(l.anchor_text) + len(l.anchor_text))
                  for l in node.existing_links if l.anchor_text and text.find(l.anchor_text) >= 0]
        taken: List[Tuple[int, int]] = []
        spans: List[Span] = []
        for n in range(min(self.max_len, MAX_TERM_WORDS), 0, -1):
            for i in range(len(toks) - n + 1):
                window = toks[i:i + n]
                key = norm_tokens(w for w, _, _ in window)
                if key not in self.terms or key in skip_keys:
                    continue
                s, e = window[0][1], window[-1][2]
                if any(not (e <= a or s >= b) for a, b in taken + linked):
                    continue
                phrase = text[s:e]
                # the patcher wraps the FIRST occurrence; make sure that one is a whole-word match
                first = text.find(phrase)
                if first != s:
                    before = text[first - 1] if first > 0 else " "
                    after = text[first + len(phrase)] if first + len(phrase) < len(text) else " "
                    if before.isalnum() or after.isalnum():
                        continue
                    s, e = first, first + len(phrase)
                    if any(not (e <= a or s >= b) for a, b in taken + linked):
                        continue
                taken.append((s, e))
                cands = list(self.terms[key])
                for g in _ngrams(list(key)):  # pages for terms inside this one ("MCP" in "MCP servers")
                    sub = tuple(g)
                    if sub != key and sub in self.terms:
                        cands.extend(pid for pid in self.terms[sub] if pid not in cands)
                spans.append(Span(node.node_id, s, e, phrase, key, cands[:MAX_CANDIDATES]))
        # judge the most promising terms first: an explainer page's exact term
        # beats a fragment of some longer title
        spans.sort(key=lambda sp: (-self.weight.get(sp.key, 0), -len(sp.key), sp.start))
        return spans[:MAX_SPANS]


# ==========================================================================
# Jev judging
# ==========================================================================
Q_TERM_PICK = ('In this paragraph, the phrase "{term}" could be linked to a page that explains it. '
               'Which ONE page is the main explainer of "{term}" as it is used here? '
               "Choose none if no page is really about it.")
Q_TERM_FIT = ('Would a reader who clicks the phrase "{term}" in this paragraph expect to land on '
              "`candidate_page`, because that page is mainly about what the phrase means here?")
TERM_TRUE = "The page is mainly about this term, in the sense the paragraph uses it"
TERM_FALSE = "The page is about something else, or only mentions the term in passing"


@dataclass
class TermLink:
    node_id: str
    anchor: str
    start: int
    page: Page
    score: float
    choice_prob: float


def judge_paragraph(jev, state: Dict, spans: List[Span], inv: Inventory,
                    trace: Optional[List[Dict]] = None) -> List[TermLink]:
    """One Jev request for all of a paragraph's terms. `trace` (optional) collects every score."""
    if not spans:
        return []
    spec = {}
    for si, sp in enumerate(spans):
        crit = {}
        for pid in sp.candidates:
            p = inv.get(pid)
            crit[f"p{pid}"] = f"{p.title} — {p.meta[:200]}" if p.meta else p.title
            cp = {"title": p.title, **({"summary": p.meta[:300]} if p.meta else {})}
            spec[f"t{si}_{pid}"] = {"type": "noul",
                                    "instructions": {"candidate_page": cp, "question": Q_TERM_FIT.format(term=sp.text)},
                                    "criteria": {"true": TERM_TRUE, "false": TERM_FALSE}}
        crit["none"] = f'No page here is really about "{sp.text}"'
        spec[f"c{si}"] = {"type": "choice", "instructions": Q_TERM_PICK.format(term=sp.text), "criteria": crit}

    ans = {}
    keys = list(spec)
    for s in range(0, len(keys), 64):  # keep requests a sensible size
        chunk = {k: spec[k] for k in keys[s:s + 64]}
        ans.update(jev.ask("terms", state, chunk))

    out: List[TermLink] = []
    for si, sp in enumerate(spans):
        choice = ans.get(f"c{si}", {})
        probs = choice.get("probabilities", {})
        best = None
        for pid in sp.candidates:
            fit = ans.get(f"t{si}_{pid}", {}).get("noul", 0.0)
            prob = probs.get(f"p{pid}", 0.0)
            # absolute yes/no is the score; the Choice breaks ties and can veto
            if choice.get("choice") == "none" and choice.get("confidence", 0) >= 0.6 and fit < 0.85:
                continue
            score = fit + 0.05 * prob
            if best is None or score > best[0]:
                best = (score, pid, fit, prob)
        if best and best[2] >= TERM_KEEP:
            out.append(TermLink(sp.node_id, sp.text, sp.start, inv.get(best[1]), best[2], best[3]))
        if trace is not None:
            trace.append({"term": sp.text, "start": sp.start, "end": sp.end,
                          "candidates": list(sp.candidates),
                          "fit": {pid: ans.get(f"t{si}_{pid}", {}).get("noul", 0.0) for pid in sp.candidates},
                          "choice": choice.get("choice"), "choice_conf": choice.get("confidence", 0.0),
                          "best": best[1] if best else None})
    return out


# ==========================================================================
# Post-level selection
# ==========================================================================
def link_budget(nodes) -> int:
    words = sum(len(n.text.split()) for n in nodes)
    return max(1, math.ceil(words * LINK_DENSITY / 100))


def select_links(found: List[TermLink], node_order: Dict[str, int], budget: int,
                 used_pages: Optional[Dict[int, int]] = None, links_per_page: int = 1) -> List[TermLink]:
    """
    Each page once (links_per_page), first mention preferred, at most
    MAX_LINKS_PER_NODE per paragraph, best scores first, within budget.
    """
    used_pages = dict(used_pages or {})
    by_page: Dict[int, List[TermLink]] = defaultdict(list)
    for t in found:
        by_page[t.page.id].append(t)

    # first mention: per page, the earliest occurrence scoring within SLACK of
    # the best goes first; the page's other occurrences are fallbacks in case
    # that paragraph is already full.
    primary: List[TermLink] = []
    backup: List[TermLink] = []
    for pid, occ in by_page.items():
        top = max(o.score for o in occ)
        occ.sort(key=lambda o: (node_order.get(o.node_id, 0), o.start))
        pick = next(o for o in occ if o.score >= top - FIRST_MENTION_SLACK)
        primary.append(pick)
        backup.extend(o for o in occ if o is not pick)
    preferred = sorted(primary, key=lambda o: -o.score) + sorted(backup, key=lambda o: -o.score)

    chosen: List[TermLink] = []
    per_node: Dict[str, int] = defaultdict(int)
    spans_used: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for t in preferred:
        if len(chosen) >= budget:
            break
        if used_pages.get(t.page.id, 0) >= links_per_page or per_node[t.node_id] >= MAX_LINKS_PER_NODE:
            continue
        if any(not (t.start + len(t.anchor) <= a or t.start >= b) for a, b in spans_used[t.node_id]):
            continue
        chosen.append(t)
        used_pages[t.page.id] = used_pages.get(t.page.id, 0) + 1
        per_node[t.node_id] += 1
        spans_used[t.node_id].append((t.start, t.start + len(t.anchor)))
    chosen.sort(key=lambda t: (node_order.get(t.node_id, 0), t.start))
    return chosen
