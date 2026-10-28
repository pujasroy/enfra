"""
term_linker.py - term links: link a phrase in the text to the page that explains it.
====================================================================================

WHERE IT SITS
  Route A of jev_linker.py (the main route). Pure code except step 3, which asks Jev.
  Its output becomes deterministic INJECTION edits in pipeline.py - no LLM writes
  the anchor, so the anchor is always words already in the post.

MAIN NAMES
  TermIndex(pages, site_anchors)   terms per page, from titles, slugs and the site's own anchors
  judge_paragraph(...)             step 3: one Jev Choice + Nouls per matched term
  select_links(links, ..., layout) steps 4-5: the final set for the post
  TermLink                         one candidate: anchor, page, score, alts (other pages' fits)
  block_layout(nodes)              which nodes are bullets and what sits next to what (nudges)
  anchor_ok(anchor, score)         anchor rules: no comma inside, no small word at the ends
  Crowding                         keeps links from piling up in one stretch of text

HOW IT WORKS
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
     once, first mention preferred, at most N per paragraph. Every link that
     clears the bars goes in; a loose ceiling (LINK_CEILING) only stops spam.
  5. SPREAD (code): if a link's spot is already crowded - counting the
     links already in the post too - it moves to the page's next mention, or
     gives way to the next-best link elsewhere (class Crowding).

The result is deterministic INJECTION edits - no LLM writes the anchor.

Settings (env vars):
  TERM_KEEP             0.55   Noul score needed to link a term (0.70 -> 0.60 -> 0.55 after sweeping
                               7 posts: +2 pts recall, same precision; the 5 extra links were 3 editor
                               links, 1 reasonable, 1 unsure)
  TERM_MAX_CANDIDATES   12     pages judged per term
  TERM_MAX_SPANS        8      terms judged per paragraph
  TERM_MAX_DF_SINGLE    12     a one-word term shared by more pages than this is too vague
  TERM_MAX_DF_MULTI     40     same, for multi-word terms
  LINK_CEILING          2.0    anti-spam ceiling only: never more than this many links per 100 words.
                               How many links a post gets is decided by the quality bars (TERM_KEEP,
                               one link per page, MAX_LINKS_PER_NODE, crowding) - not by a quota.
                               (LINK_DENSITY, the old name, still works as an override.)
  MAX_LINKS_PER_NODE    2      links per paragraph before a spot counts as busy. Busy spots never
                               cost a link: it moves to the page's next calm mention, or stays
                               stacked when there is none (same for crowding and the adjacent nudge)
  FIRST_MENTION_SLACK   0.20   a later mention only wins if it scores this much higher
  TERM_SKIP_OPENING     1      never link in the post's opening paragraph if the page has another mention
  TERM_BULLET_NUDGE     0.10   a mention in a bullet counts this much weaker (a nudge, not a ban)
  TERM_ADJACENT_NUDGE   0.10   a link right next to another (same paragraph, or the bullet after a
                               linked bullet) moves to the page's next mention if that one scores
                               within this. Replayed on 8 posts: bullets 42 -> 34, two links in one
                               paragraph 20 -> 8, back-to-back linked bullets 7 -> 5, exact spot
                               53 -> 56 links, recall and true precision unchanged.
  TERM_INTRO_LINK       1      if no link landed in the intro (before the first H2), move the best intro
                               mention there (never the opening paragraph)
                               Replayed on 6 posts: placement 40% -> 42%, Enfra 2 -> 4 of 11 exact, every
                               post gets an intro link, no opening-paragraph links, recall unchanged.
  TERM_VARIANTS         1      also match reordered / inflected multi-word terms
                               ("automated workflows" ~ "workflow automation")
  ANCHOR_HEAD_NOUNS     1      extend an anchor to its head noun ("RPA" -> "RPA tools")
  TERM_ONE_WORD_KEEP    0.63   fit an ordinary one-word anchor needs (acronyms/names: TERM_KEEP);
                               anchors never contain a comma or end on a small word ("across")
  TERM_QUESTION         destination  what a term links to: its explainer OR the site's own page for
                               it (feature / integration / how-to); "explainer" = explainers only
  TERM_TITLE_WORDS      4      a paragraph quoting a page's title word for word (4+ words, or any title right
                               after a pointer phrase) links exactly those words, ahead of everything else
                               (title_matches). Up to 14 words; no Jev needed.
  TERM_PUNCT_KEEP       0.70   an anchor with a comma / semicolon is linked only if Jev says the whole phrase is
                               one name there (judge_punctuation); without a yes, no comma anchors
  TERM_CUE_DROP         0.15   after a pointer phrase ("check out our guide on X", "(The full walkthrough: X)",
                               "see also: X") a phrase needs this much less fit, and that mention wins for its page
  CROWD                 1      0 = no crowding rule
  CROWD_SPAN / CROWD_MAX 100 / 6  at most 6 links (old + new) in any ~100-word stretch - only
                               real pile-ups move on to a calmer mention
  CROWD_WORDS_PER_LINK  0      >0 adds a per-paragraph limit (1 link per N words); off: on Zapier +
                               frase + Backlinko it cost recall and bought no precision once the
                               anchor rules were in (MAX_LINKS_PER_NODE=2 still applies)
  CROWD_SHORT_ITEM      12     list items this short ("Related reading", tool lists) only
                               get their own 1-link limit, not the stretch limit
  Calmer page: CROWD_SPAN=150 CROWD_MAX=4 CROWD_WORDS_PER_LINK=20 (~9 pts less recall).
"""
from __future__ import annotations

import _paths  # noqa: F401  (finds the shared core/ folder)
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

from inventory import Inventory, Page
import page_types


def _f(name, d):
    return float(os.environ.get(name, d))


def _i(name, d):
    return int(os.environ.get(name, d))


TERM_KEEP = _f("TERM_KEEP", "0.55")
MAX_CANDIDATES = _i("TERM_MAX_CANDIDATES", "12")
MAX_SPANS = _i("TERM_MAX_SPANS", "8")
MAX_DF_SINGLE = _i("TERM_MAX_DF_SINGLE", "12")
MAX_DF_MULTI = _i("TERM_MAX_DF_MULTI", "40")
LINK_CEILING = _f("LINK_CEILING", os.environ.get("LINK_DENSITY", "2.0"))
MAX_LINKS_PER_NODE = _i("MAX_LINKS_PER_NODE", "2")
FIRST_MENTION_SLACK = _f("FIRST_MENTION_SLACK", "0.20")
# Placement nudges (not bans): a link in a bullet, or right next to another link,
# counts as this much weaker when the page has a comparable mention elsewhere.
BULLET_NUDGE = _f("TERM_BULLET_NUDGE", "0.10")
ADJACENT_NUDGE = _f("TERM_ADJACENT_NUDGE", "0.10")
# Placement learned from editors (frase, Zapier, Backlinko, Enfra): they almost
# never link in a post's opening paragraph (3 of 147 links), they link an EARLY
# mention rather than the best-scoring one, and most posts get a link in the
# intro (before the first H2) - usually the paragraph that defines the topic.
SKIP_OPENING = os.environ.get("TERM_SKIP_OPENING", "1") == "1"
INTRO_LINK = os.environ.get("TERM_INTRO_LINK", "1") == "1"
MAX_TERM_WORDS = 4
VARIANTS = os.environ.get("TERM_VARIANTS", "1") == "1"
HEAD_NOUNS_ON = os.environ.get("ANCHOR_HEAD_NOUNS", "1") == "1"
# crowding: don't stack links where the reader already sees several - move
# the link to the page's next mention (or the next-best pick) instead.
CROWD = os.environ.get("CROWD", "1") == "1"
WORDS_PER_LINK = _i("CROWD_WORDS_PER_LINK", "0")   # >0: a paragraph holds 1 link per this many words
#                                                   (0 = off; MAX_LINKS_PER_NODE still caps a paragraph)
CROWD_SPAN = _i("CROWD_SPAN", "100")               # neighbourhood = any stretch of about this many words
SHORT_ITEM = _i("CROWD_SHORT_ITEM", "12")
# anchor quality (from labelling 62 extra links on Zapier + frase.io)
ONE_WORD_KEEP = _f("TERM_ONE_WORD_KEEP", "0.63")  # an ordinary one-word anchor needs this fit
#                                                  (acronyms / names like CRM, OAuth, GEO: TERM_KEEP)         # list items this short are a resource list, not prose
CROWD_MAX = _i("CROWD_MAX", "6")                   # most links (old + new) in one neighbourhood
# a term followed by one of these reads as one noun phrase to an editor:
# "RPA tools", "MCP servers", "AI chatbot platform"
HEAD_NOUNS = set("""tool tools platform platforms software app apps server servers model models system systems
solution solutions service services strategy strategies process processes workflow workflows framework
frameworks template templates agent agents chatbot chatbots integration integrations engine engines
api apis dashboard dashboards report reports""".split())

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


_SUFFIXES = ("ization", "isation", "ations", "ation", "ating", "ated", "ates", "ings", "ing", "ers", "er",
             "ies", "ed", "es", "s")


def _stem(w: str) -> str:
    """Crude stem so 'automated' / 'automation' / 'automating' meet at 'automat'."""
    w = w.lower()
    for suf in _SUFFIXES:
        if len(w) - len(suf) >= 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def bag_key(tokens: Iterable[str]) -> Tuple[str, ...]:
    """Order-free, inflection-free key for a multi-word term."""
    return ("~",) + tuple(sorted(_stem(t) for t in tokens))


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

        # variants: same words in another order / form ("automated workflows" for
        # "workflow automation"). Only multi-word terms - single words are too loose.
        self.bags: Dict[Tuple[str, ...], List[int]] = {}
        if VARIANTS:
            pool: Dict[Tuple[str, ...], Dict[int, float]] = defaultdict(dict)
            for key, pids in self.terms.items():
                if len(key) < 2:
                    continue
                bk = bag_key(key)
                for rank, pid in enumerate(pids):
                    w = self.weight.get(key, 0.5) * 0.9 - rank * 0.001
                    pool[bk][pid] = max(pool[bk].get(pid, 0.0), w)
            for bk, pages in pool.items():
                ranked = sorted(pages.items(), key=lambda kv: -kv[1])
                self.bags[bk] = [pid for pid, _ in ranked[:MAX_CANDIDATES]]
                self.weight[bk] = ranked[0][1]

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
                if key in skip_keys:
                    continue
                if key not in self.terms:
                    if n < 2 or not self.bags:
                        continue
                    key = bag_key(key)          # same words, another order / form
                    if key not in self.bags or key in skip_keys:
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
                if key[0] == "~":
                    cands = list(self.bags[key])
                else:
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
# What a term should link to. "destination" (default): the page a reader
# clicking the phrase would want - its explainer OR the site's own page for
# exactly that thing (a feature, integration, tool, how-to). Sites like Enfra
# link product names ("Zoho Projects") to their integration page, which the
# old explainer-only question rejected. "explainer": the old question.
TERM_QUESTION = os.environ.get("TERM_QUESTION", "destination")
if TERM_QUESTION == "explainer":
    Q_TERM_PICK = ('In this paragraph, the phrase "{term}" could be linked to a page that explains it. '
                   'Which ONE page is the main explainer of "{term}" as it is used here? '
                   "Choose none if no page is really about it.")
    Q_TERM_FIT = ('Would a reader who clicks the phrase "{term}" in this paragraph expect to land on '
                  "`candidate_page`, because that page is mainly about what the phrase means here?")
    TERM_TRUE = "The page is mainly about this term, in the sense the paragraph uses it"
    TERM_FALSE = "The page is about something else, or only mentions the term in passing"
else:
    Q_TERM_PICK = ('In this paragraph, the phrase "{term}" could be linked to another page on this site. '
                   'Which ONE page would a reader clicking "{term}" here most want to land on: the page '
                   "that explains it, or the site's own page for exactly this thing (its feature, "
                   "integration, tool or guide to doing it)? Choose none if no page is really about it.")
    Q_TERM_FIT = ('Would a reader who clicks the phrase "{term}" in this paragraph expect and want to land '
                  "on `candidate_page`? Yes if the page explains what the phrase means here, or is the "
                  "site's own page for exactly this thing (for example its feature, integration or how-to "
                  "for it). No if the page is about something broader, narrower or different, or only "
                  "mentions the phrase.")
    TERM_TRUE = ("The page is the natural destination for this phrase here: it explains it, or it is the "
                 "site's own page for exactly this thing")
    TERM_FALSE = "The page is about something broader, narrower or different, or only mentions the phrase"


@dataclass
class TermLink:
    node_id: str
    anchor: str
    start: int
    page: Page
    score: float
    choice_prob: float
    alts: Dict[int, float] = field(default_factory=dict)   # every page Jev rated for this phrase: fit
    kind: str = "term"       # "term" (a phrase Jev judged) | "title" (the page's own title, word for word)
    punct_ok: bool = False   # an anchor with a comma / semicolon that Jev confirmed is one name (judge_punctuation)
    cue: bool = False        # sits right after "check out our guide on ...", "full walkthrough: ..." etc.

    @property
    def strong(self) -> bool:
        """The writer clearly points at this page: its exact title, or a pointer phrase before it."""
        return self.kind == "title" or self.cue


# ==========================================================================
# The writer pointing at a page: pointer phrases and exact titles
# ==========================================================================
# "check out our guide on X", "read our post about X", "(The full walkthrough: X)", "see also: X",
# "related reading: X", "we cover this in X" - the text right after one is a reference to a page.
_DOC = (r"(?:guide|post|article|walkthrough|tutorial|breakdown|piece|primer|explainer|checklist|template|"
        r"playbook|deep[ -]dive|write-?up|overview|case study|report|resource|blog post|roundup|comparison)s?")
CUE_RE = re.compile(
    r"(?:\b(?:check out|take a look at|have a look at|look at|see|read|reading|learn more (?:in|about|from|with)?|"
    r"explore|dive into|head (?:over )?to|refer to|go to|start with|follow|use|grab|download)\s+"
    r"(?:our|the|this|my|a|an)?\s*(?:\w+(?:-\w+)*\s+){0,3}?" + _DOC + r"\s*(?:on|to|about|for|of|in|:|-|—|–)?\s*"
    r"|\b(?:full|complete|detailed|step-by-step|in-depth|ultimate|our|the)\s+(?:\w+\s+)?" + _DOC + r"\s*[:—–-]\s*"
    r"|\b(?:see also|related reading|further reading|related|more on this|read more|learn more|read next|also read)\s*[:—–-]\s*"
    r"|\bwe (?:cover|covered|explain|explained|wrote about|break down|broke down|go deeper on|dig into)\s+"
    r"(?:this|that|it|these|them)?\s*(?:in more detail\s*)?(?:in|here|on)\s+(?:our|the|this)?\s*)",
    re.I)
CUE_REACH = 140                    # how far after the pointer phrase the reference can sit (characters)
CUE_KEEP_DROP = _f("TERM_CUE_DROP", "0.15")     # a phrase right after a pointer needs this much less fit
TITLE_MAX_WORDS = 14
TITLE_MIN_WORDS = 3                 # shorter titles ("SEO", "Pricing") are never matched this way
# A 3-word title quoted in the text ("Google Search Console", "Core Web Vitals") is usually just a
# phrase, and Jev already judges it as one; it only counts as the writer pointing at that page
# right after a pointer phrase. Measured on 7 test posts: 4+ word titles were the editor's link
# for 10 of 13 pages (all 3 after a pointer phrase); 3-word ones for about 5 of 16.
TITLE_STRONG_WORDS = int(_f("TERM_TITLE_WORDS", "4"))


def cue_regions(text: str) -> List[Tuple[int, int]]:
    """(start, end) of the text each pointer phrase points at: up to the end of its sentence or bracket."""
    out = []
    for m in CUE_RE.finditer(text or ""):
        a = m.end()
        stop = re.search(r"[.!?;)\]](\s|$)|\n", text[a:a + CUE_REACH])
        b = a + (stop.start() + 1 if stop else min(CUE_REACH, len(text) - a))
        if b > a:
            out.append((a, b))
    return out


def in_cue(start: int, end: int, regions: List[Tuple[int, int]]) -> bool:
    return any(a <= start < b and end <= b + 2 for a, b in regions)


_FOLD = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "\u00a0": " ", "\t": " ",
                       "\n": " "})


def _fold(s: str) -> str:
    """Lower case, straight quotes and dashes - the same length as s, so positions still line up."""
    return (s or "").translate(_FOLD).lower()


def title_phrases(title: str) -> List[str]:
    """A page's title as a writer would quote it: the whole title (without a '| Site name' suffix),
    and the part before ':' or '?' when that alone is 3+ words ('What is WebMCP? Websites that...')."""
    t = re.sub(r"\s+[|·]\s+[^|·]+$", "", (title or "").strip())
    t = re.sub(r"\s+", " ", t).strip(" .")
    out = [t]
    head = re.split(r"[:?]", t)[0].strip()
    if head != t:
        out.append(head)
    return [_fold(p) for p in out if TITLE_MIN_WORDS <= len(p.split()) <= TITLE_MAX_WORDS]


def title_matches(nodes, inv: Inventory, exclude_ids: Iterable[int] = ()) -> List[TermLink]:
    """
    Every place a paragraph quotes a page's title word for word ("The full walkthrough: how to make
    your website agent-ready") -> a link on exactly those words. No model needed: an exact title is
    the strongest phrase match there is. Longest titles first, so a long title isn't cut short by a
    shorter one inside it.
    """
    excl = set(exclude_ids)
    phrases = []
    for pid, p in inv.pages.items():
        if pid in excl:
            continue
        for ph in title_phrases(p.title):
            phrases.append((ph, pid))
    phrases.sort(key=lambda x: -len(x[0]))
    out: List[TermLink] = []
    for n in nodes:
        text = n.text or ""
        low = _fold(text)
        taken: List[Tuple[int, int]] = []
        regions = cue_regions(text)
        for ph, pid in phrases:
            i = low.find(ph)
            while i >= 0:
                j = i + len(ph)
                whole = (i == 0 or not low[i - 1].isalnum()) and (j == len(low) or not low[j].isalnum())
                if whole and not any(i < b and a < j for a, b in taken):
                    cue = in_cue(i, j, regions)
                    if len(ph.split()) >= TITLE_STRONG_WORDS or cue:
                        taken.append((i, j))
                        out.append(TermLink(n.node_id, text[i:j], i, inv.get(pid), 1.0, 1.0, {}, kind="title",
                                            cue=cue))
                    break
                i = low.find(ph, i + 1)
    return out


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
            kind = page_types.label(getattr(p, "page_type", "blog"))
            crit[f"p{pid}"] = (f"[{kind}] " if kind else "") + (f"{p.title} — {p.meta[:200]}" if p.meta else p.title)
            cp = {"title": p.title, **({"summary": p.meta[:300]} if p.meta else {}),
                  **({"page_type": kind} if kind else {}),
                  **({"outline": p.outline} if getattr(p, "outline", "") else {})}   # what it covers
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
    regions = cue_regions(state.get("paragraph", "")) if isinstance(state, dict) else []
    for si, sp in enumerate(spans):
        choice = ans.get(f"c{si}", {})
        cue = bool(regions) and in_cue(sp.start, sp.end, regions)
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
        if best and best[2] >= TERM_KEEP - (CUE_KEEP_DROP if cue else 0.0):
            vetoed = choice.get("choice") == "none" and choice.get("confidence", 0) >= 0.6
            alts = {pid: f for pid in sp.candidates
                    for f in [ans.get(f"t{si}_{pid}", {}).get("noul", 0.0)] if not vetoed or f >= 0.85}
            out.append(TermLink(sp.node_id, sp.text, sp.start, inv.get(best[1]), best[2], best[3], alts, cue=cue))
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
def extend_to_head_noun(text: str, start: int, anchor: str) -> str:
    """'RPA' followed by 'tools' -> 'RPA tools' (only if the longer phrase is still the first occurrence)."""
    if not HEAD_NOUNS_ON:
        return anchor
    end = start + len(anchor)
    m = re.match(r"\s+([A-Za-z][A-Za-z\-]*)", text[end:])
    if not m or m.group(1).lower() not in HEAD_NOUNS:
        return anchor
    if len(anchor.split()) >= MAX_TERM_WORDS:
        return anchor
    longer = text[start:end + m.end()]
    if text.find(longer) != start:
        return anchor
    return longer


# words that say nothing on their own, as a whole anchor
ANCHOR_JUNK = set("""both either neither all each every other others another such same here there
now today also just only very really several many much few some any""".split())
# an anchor may start with "the" / "a" ("The GEO Strategy Workbook") but not
# with a preposition or joining word ("for content optimization")
_LEAD_STOP = (STOP - {"the", "a", "an", "your", "our", "how", "what", "why", "when", "which", "who",
                      "this", "these", "that", "those"}) | {
    "across", "via", "per", "like", "including", "toward", "towards", "between", "through"}
_TAIL_STOP = STOP | {"across", "over", "under", "between", "through", "via", "per", "within", "without",
                     "like", "including", "toward", "towards", "against", "among", "around"}


def _acronym_like(word: str) -> bool:
    """CRM, APIs, OAuth, AIOps, GPT-4, Frase? -> names get no extra bar only if they look like one."""
    return sum(c.isupper() for c in word) >= 2 or any(c.isdigit() for c in word)


def anchor_ok(anchor: str, score: float, punct_ok: bool = False) -> bool:
    """
    Anchor rules learned from labelled links (TESTING.md 'True precision'):
      - no punctuation that splits a phrase - , ; : ? ! brackets, a full stop + space, a spaced dash -
        ("tracking, monitor", "Shakes: Why They Happen") unless Jev confirmed the whole phrase is
        one name in that paragraph (punct_ok, from judge_punctuation); never an unbalanced bracket
      - never ends on a small word ("AI visibility across"), never starts
        with a preposition / joining word ("for content optimization")
      - not made only of filler ("both")
      - an ordinary one-word anchor ("refresh", "Track", "citation") needs a
        surer Jev fit (TERM_ONE_WORD_KEEP); acronyms / names don't
    """
    if unbalanced(anchor):
        return False                     # "(Hint: Probably" - half a bracket is never a name
    if needs_punct_check(anchor) and not punct_ok:
        return False
    words = WORD_RE.findall(anchor)
    if not words:
        return False
    low = [w.lower() for w in words]
    if low[-1] in _TAIL_STOP or low[0] in _LEAD_STOP:
        return False
    if all(w in STOP or w in GENERIC or w in ANCHOR_JUNK for w in low):
        return False
    if len(words) == 1 and not _acronym_like(words[0]) and score < ONE_WORD_KEEP:
        return False
    return True


# --------------------------------------------------------------------------
# Anchors with a comma: Jev decides
# --------------------------------------------------------------------------
PUNCT_KEEP = _f("TERM_PUNCT_KEEP", "0.70")
_SPLITS = re.compile(r"[,;:?!()\[\]]|\.\s| [-–—] ")


def needs_punct_check(anchor: str) -> bool:
    """Punctuation inside the anchor that usually splits two phrases (Jev decides - judge_punctuation)."""
    return bool(_SPLITS.search((anchor or "").strip().rstrip(".?!")))


def unbalanced(anchor: str) -> bool:
    a = anchor or ""
    return a.count("(") != a.count(")") or a.count("[") != a.count("]") or a.count('"') % 2 == 1
Q_PUNCT = ("In `paragraph`, is `phrase` one name for a single thing that `page` is about, so the whole "
           "phrase - punctuation included - reads naturally as one link? Answer no if the comma, colon, "
           "question mark or bracket joins words from two separate list items, sentences or thoughts.")
PUNCT_TRUE = ("One name or title, punctuation included (e.g. a guide called 'SEO, Content, and Ads' or "
              "'Robotic process automation (RPA)')")
PUNCT_FALSE = "The punctuation separates different items or ideas; as one link the phrase would read wrong"


def judge_punctuation(jev, items: List[Tuple[str, str, object]], stage: str = "terms") -> List[float]:
    """
    items: (paragraph text, anchor, target page). Only for anchors with punctuation inside - the one
    case the plain anchor rules can't settle: "tracking, monitoring" straddling a list is wrong,
    "Frase for SEO, Marketing, and Tech" is a name. One Jev yes/no each (cached like every answer).
    Returns the yes-score per item (0-1); PUNCT_KEEP and above counts as one name.
    """
    spec = {}
    for i, (text, anchor, page) in enumerate(items):
        kind = page_types.label(getattr(page, "page_type", "blog"))
        spec[f"q{i}"] = {"type": "noul", "criteria": {"true": PUNCT_TRUE, "false": PUNCT_FALSE},
                         "instructions": {"paragraph": text[:2000], "phrase": anchor,
                                          "page": {"title": page.title, **({"page_type": kind} if kind else {})},
                                          "question": Q_PUNCT}}
    ans = {}
    keys = list(spec)
    for s in range(0, len(keys), 32):
        ans.update(jev.ask(stage, {"task": "is this phrase one name?"}, {k: spec[k] for k in keys[s:s + 32]}))
    return [ans.get(f"q{i}", {}).get("noul", 0.0) for i in range(len(items))]


# --------------------------------------------------------------------------
# How many words the anchor covers: Jev decides
# --------------------------------------------------------------------------
# The phrase that matched (or the words MiniMax picked) can be a word short or long of the
# real name: "during" where the name is "during opioid withdrawal", or "guide to content
# refresh" where "content refresh" is the name. Options: the chosen words, and every span up
# to ANCHOR_SHIFT words wider or narrower on either side - same sentence, no punctuation
# crossed, never over another link. One Jev Choice per link picks the span (all in one request).
ANCHOR_CHECK = os.environ.get("ANCHOR_CHECK", "1") == "1"
ANCHOR_SHIFT = int(_f("ANCHOR_SHIFT", "3"))
ANCHOR_MAX_WORDS = int(_f("ANCHOR_MAX_WORDS", "8"))
ANCHOR_OPTIONS = 14
Q_ANCHOR = ("A link to `page` will go on one of these phrases from `paragraph`. Which phrase is the best anchor "
            "text: it names what `page` covers - the whole name, with no word of it cut off - and has no extra "
            "words that aren't part of that name?")
_GAP_BREAK = re.compile(r"[.!?;:,()\[\]\"“”—–]|\s-\s")


def span_options(text: str, start: int, anchor: str, blocked: Iterable[Tuple[int, int]] = ()) -> List[Tuple[int, str]]:
    """(start, phrase) options around the chosen words; the chosen words first."""
    toks = [(m.start(), m.end()) for m in WORD_RE.finditer(text)]
    end = start + len(anchor)
    idx = [k for k, (a, b) in enumerate(toks) if a < end and b > start]
    if not idx:
        return [(start, anchor)]
    i, j = idx[0], idx[-1] + 1                  # tokens [i, j)
    blocked = [(a, b) for a, b in blocked if not (a == start and b == end)]
    out, seen = [(start, anchor)], {(start, end)}

    def joined(a, b):                            # tokens a..b-1 sit in one stretch of plain words
        return not any(_GAP_BREAK.search(text[toks[k][1]:toks[k + 1][0]]) for k in range(a, b - 1))

    for a in range(max(0, i - ANCHOR_SHIFT), min(j, i + ANCHOR_SHIFT + 1)):
        for b in range(max(a + 1, j - ANCHOR_SHIFT), min(len(toks), j + ANCHOR_SHIFT) + 1):
            if b - a > max(ANCHOR_MAX_WORDS, j - i) or not joined(a, b):
                continue
            s, e = toks[a][0], toks[b - 1][1]
            if (s, e) in seen or any(s < y and x < e for x, y in blocked):
                continue
            phrase = text[s:e]
            if text.find(phrase) != s:           # the patcher links the FIRST occurrence
                continue
            if not anchor_ok(phrase, 1.0, punct_ok=needs_punct_check(anchor)):
                continue
            seen.add((s, e))
            out.append((s, phrase))
    # closest to the chosen words first, so a long post keeps the sensible ones
    out[1:] = sorted(out[1:], key=lambda o: abs(o[0] - start) + abs(o[0] + len(o[1]) - end))
    return out[:ANCHOR_OPTIONS]


def refine_anchors(jev, items: List[Dict]) -> List[Tuple[int, str]]:
    """
    items: {"text", "start", "anchor", "page", "blocked": [(s, e), ...]} - one per link.
    Returns the (start, anchor) Jev picks for each (the original when there is nothing to choose).
    """
    out = [(it["start"], it["anchor"]) for it in items]
    if not ANCHOR_CHECK or jev is None:
        return out
    spec, opts = {}, {}
    for k, it in enumerate(items):
        o = span_options(it["text"], it["start"], it["anchor"], it.get("blocked", ()))
        if len(o) < 2:
            continue
        opts[k] = o
        p = it["page"]
        kind = page_types.label(getattr(p, "page_type", "blog"))
        spec[f"q{k}"] = {"type": "choice", "criteria": {f"a{n}": ph for n, (_, ph) in enumerate(o)},
                         "instructions": {"paragraph": it["text"][:2000], "question": Q_ANCHOR,
                                          "page": {"title": p.title, **({"page_type": kind} if kind else {}),
                                                   **({"outline": p.outline} if getattr(p, "outline", "") else {})}}}
    keys = list(spec)
    ans: Dict = {}
    for c in range(0, len(keys), 32):
        ans.update(jev.ask("anchors", {"task": "best anchor span"}, {q: spec[q] for q in keys[c:c + 32]}))
    for k, o in opts.items():
        ch = (ans.get(f"q{k}") or {}).get("choice") or "a0"
        n = int(ch[1:]) if ch[1:].isdigit() else 0
        if 0 <= n < len(o):
            out[k] = o[n]
    return out


# --------------------------------------------------------------------------
# MiniMax's rewordings: Jev checks each one
# --------------------------------------------------------------------------
REWORD_CHECK = os.environ.get("REWORD_CHECK", "1") == "1"
REWORD_KEEP = _f("REWORD_KEEP", "0.60")
Q_REWORD = ("In `paragraph`, the words `original` would be replaced by `reworded`, and `reworded` (or only its "
            "part in [square brackets], when it has one) would become a link to `page`. Do the linked words tell a "
            "reader what `page` is about - its subject as its summary and outline describe it (they needn't repeat "
            "its title, which may be a story or a question) - and does the sentence still mean the same thing and "
            "read naturally with it?")
REWORD_TRUE = ("Yes: the linked words name the page's subject, and the sentence keeps its meaning, grammar and "
               "tone - an editor could have written it")
REWORD_FALSE = ("No: the linked words don't say what the page is about, change what the sentence says, or read "
                "awkwardly or forced")


def _page_brief(page) -> Dict:
    """What Jev is shown about a page: title, summary (meta description), type, outline."""
    kind = page_types.label(getattr(page, "page_type", "blog"))
    meta = getattr(page, "meta", "") or ""
    return {"title": page.title, **({"summary": meta[:300]} if meta else {}),
            **({"page_type": kind} if kind else {}),
            **({"outline": page.outline} if getattr(page, "outline", "") else {})}


def judge_rewordings(jev, items: List[Tuple[str, str, str, object]], stage: str = "anchors") -> List[float]:
    """items: (paragraph, original words, reworded anchor, target page) -> Jev yes/no score for each."""
    if not items:
        return []
    spec = {}
    for i, (text, original, reworded, page) in enumerate(items):
        kind = page_types.label(getattr(page, "page_type", "blog"))
        spec[f"q{i}"] = {"type": "noul", "criteria": {"true": REWORD_TRUE, "false": REWORD_FALSE},
                         "instructions": {"paragraph": text[:2000], "original": original, "reworded": reworded,
                                          "page": _page_brief(page), "question": Q_REWORD}}
    ans: Dict = {}
    keys = list(spec)
    for s in range(0, len(keys), 32):
        ans.update(jev.ask(stage, {"task": "is this rewording a good link?"}, {k: spec[k] for k in keys[s:s + 32]}))
    return [ans.get(f"q{i}", {}).get("noul", 0.0) for i in range(len(items))]


# --------------------------------------------------------------------------
# Before MiniMax is asked to link a page in a paragraph: is the paragraph really about it?
# --------------------------------------------------------------------------
ABOUT_CHECK = os.environ.get("ABOUT_CHECK", "1") == "1"
ABOUT_KEEP = _f("ABOUT_KEEP", "0.50")
Q_ABOUT = ("Does `paragraph` itself discuss the subject of `page` - what a reader clicking through would find "
           "there - so a link to `page` belongs in it? A related, broader or neighbouring topic is not enough.")
ABOUT_TRUE = "Yes: the paragraph talks about what the page covers; a link to it would fit naturally here"
ABOUT_FALSE = ("No: the paragraph is about something else - only a related or broader topic - so the link would "
               "need the sentence changed to fit")


def judge_about(jev, items: List[Tuple[str, object]], stage: str = "anchors") -> List[float]:
    """items: (paragraph, page) -> Jev yes/no: does the paragraph really discuss the page's subject?"""
    if not items:
        return []
    spec = {}
    for i, (text, page) in enumerate(items):
        kind = page_types.label(getattr(page, "page_type", "blog"))
        spec[f"q{i}"] = {"type": "noul", "criteria": {"true": ABOUT_TRUE, "false": ABOUT_FALSE},
                         "instructions": {"paragraph": text[:2000], "page": _page_brief(page), "question": Q_ABOUT}}
    ans: Dict = {}
    keys = list(spec)
    for s in range(0, len(keys), 32):
        ans.update(jev.ask(stage, {"task": "does this paragraph discuss this page's subject?"},
                           {k: spec[k] for k in keys[s:s + 32]}))
    return [ans.get(f"q{i}", {}).get("noul", 0.0) for i in range(len(items))]


Q_NAMES = ("A link on the words `anchor` in `paragraph` goes to `page`. Do these words tell a reader what `page` "
           "is about - its subject as its summary and outline describe it - so they know where the link goes? Not "
           "just a word its title happens to use, and not a loosely related idea.")
NAMES_TRUE = "Yes: from these words a reader can tell what the linked page is about"
NAMES_FALSE = "No: the words share a word with the page or touch a related idea, but don't say what it's about"
NAMES_KEEP = _f("NAMES_KEEP", "0.60")


def judge_naming(jev, items: List[Tuple[str, str, object]], stage: str = "anchors") -> List[float]:
    """items: (paragraph, anchor, page) -> Jev yes/no: do these words say what the page is about?"""
    if not items:
        return []
    spec = {f"q{i}": {"type": "noul", "criteria": {"true": NAMES_TRUE, "false": NAMES_FALSE},
                      "instructions": {"paragraph": text[:2000], "anchor": anchor, "page": _page_brief(page),
                                       "question": Q_NAMES}}
            for i, (text, anchor, page) in enumerate(items)}
    ans = jev.ask(stage, {"task": "do these link words say what the page is about?"}, spec)
    return [ans.get(f"q{i}", {}).get("noul", 0.0) for i in range(len(items))]


def link_budget(nodes) -> int:
    """The most links a post may get - a loose anti-spam ceiling, not a target. Every link that clears
    the quality bars is placed until this is reached (rarely: 1 link per 50 words by default)."""
    words = sum(len(n.text.split()) for n in nodes)
    return max(1, math.ceil(words * LINK_CEILING / 100))


_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}


class Crowding:
    """
    How busy each stretch of the post already is. Counts every link a reader
    sees - links already in the post (external, CTAs, citations) plus the ones
    we add - so a new link never lands where the text is already full.

      paragraph full     : only if CROWD_WORDS_PER_LINK > 0 (off by default):
                           links >= max(1, words // CROWD_WORDS_PER_LINK)
                           (a short list item that already has a link is full)
      neighbourhood full : CROWD_MAX links within any ~CROWD_SPAN-word stretch
                           of consecutive paragraphs / list items
    Short list items (<= CROWD_SHORT_ITEM words: "Related reading" lists,
    tool lists) read as a list of resources, not cluttered prose: only their
    own one-link limit applies. Their links still count toward the stretch
    around them, so the prose next to a busy list stays calm.
    Headings are not counted as text. CROWD=0 turns the rule off.
    """

    def __init__(self, nodes, on: Optional[bool] = None):
        self.on = CROWD if on is None else on
        body = [n for n in nodes if getattr(n, "tag_name", "p") not in _HEADINGS]
        self.idx = {n.node_id: i for i, n in enumerate(body)}
        self.words = [len(n.text.split()) for n in body]
        self.links = [len(getattr(n, "existing_links", []) or []) for n in body]
        self.tags = [getattr(n, "tag_name", "p") for n in body]
        self.skipped: List[Tuple[str, int]] = []      # (node_id, page_id) we moved away from
        # window starting at s runs to end[s]: the shortest stretch reaching CROWD_SPAN words
        self.end, e, acc = [], 0, 0
        for s in range(len(self.words)):
            if e < s:
                e, acc = s, 0
            while e < len(self.words) and acc < CROWD_SPAN:
                acc += self.words[e]
                e += 1
            self.end.append(e - 1)
            acc -= self.words[s]

    def _node_cap(self, i: int) -> int:
        if WORDS_PER_LINK <= 0:
            return 10 ** 6                       # off: MAX_LINKS_PER_NODE caps the paragraph instead
        return max(1, self.words[i] // WORDS_PER_LINK)

    def _windows(self, i: int):
        s = i
        while s >= 0 and self.end[s] >= i:
            yield range(s, self.end[s] + 1)
            s -= 1

    def fits(self, node_id: str, anchor: str = "") -> bool:
        if not self.on or node_id not in self.idx:
            return True
        i = self.idx[node_id]
        if self.links[i] + 1 > self._node_cap(i):
            return False
        if self.tags[i] == "li" and self.words[i] <= SHORT_ITEM:
            return True                                   # list of resources, not prose
        return all(sum(self.links[j] for j in win) + 1 <= CROWD_MAX for win in self._windows(i))

    def add(self, node_id: str) -> None:
        if node_id in self.idx:
            self.links[self.idx[node_id]] += 1

    def crowded_spots(self) -> int:
        """Linked paragraphs that break the rule: over their own cap, or in an over-full stretch."""
        bad = 0
        for i in range(len(self.words)):
            if self.links[i] and (self.links[i] > self._node_cap(i) or
                                  any(sum(self.links[j] for j in w) > CROWD_MAX for w in self._windows(i))):
                bad += 1
        return bad


def post_layout(nodes) -> Tuple[Optional[str], Set[str]]:
    """(opening paragraph's node id, ids of the intro's paragraphs = everything before the first H2)."""
    opening, intro, in_intro = None, set(), True
    for n in nodes:
        tag = getattr(n, "tag_name", "p")
        if tag == "h2":
            in_intro = False
        if tag in _HEADINGS or not (n.text or "").strip():
            continue
        if opening is None and len(n.text.split()) >= 6:
            opening = n.node_id
        if in_intro:
            intro.add(n.node_id)
    return opening, intro


def block_layout(nodes) -> Dict[str, Tuple[str, Optional[str], Optional[str]]]:
    """{node_id: (tag, previous text block, next text block)}: what sits next to what."""
    blocks = [n for n in nodes if getattr(n, "tag_name", "p") not in _HEADINGS and (n.text or "").strip()]
    out = {}
    for i, n in enumerate(blocks):
        out[n.node_id] = (n.tag_name, blocks[i - 1].node_id if i else None,
                          blocks[i + 1].node_id if i + 1 < len(blocks) else None)
    return out


def select_links(found: List[TermLink], node_order: Dict[str, int], budget: int,
                 used_pages: Optional[Dict[int, int]] = None, links_per_page: int = 1,
                 crowd: Optional[Crowding] = None, commercial_max: Optional[int] = None,
                 opening: Optional[str] = None, intro: Optional[Set[str]] = None,
                 prefer: Optional[Callable[[TermLink], bool]] = None,
                 layout: Optional[Dict[str, Tuple[str, Optional[str], Optional[str]]]] = None) -> List[TermLink]:
    """
    Each page once (links_per_page), first mention preferred, at most
    MAX_LINKS_PER_NODE per paragraph, best scores first, within budget.
    With `crowd`, a link whose spot is already crowded moves on to the page's
    next mention (or gives way to the next-best link) instead of stacking.
    `commercial_max`: at most this many links to product / solution / use-case
    / integration / comparison / home pages (page_types.COMMERCIAL).
    `opening` / `intro` (from post_layout): skip the opening paragraph when the
    page has another mention, and make sure the intro gets one link.
    `prefer` (e.g. "the page is in the post's topical cluster"): in a cluttered
    paragraph - more first-mention candidates than MAX_LINKS_PER_NODE - the
    preferred pages take that paragraph's slots first. Nothing else changes: each
    paragraph keeps the same places in the overall order.
    `layout` ({node_id: (tag, previous node id, next node id)}, from block_layout)
    turns on the placement nudges: a mention in a bullet counts BULLET_NUDGE
    weaker, and a link that would sit right next to another one (same
    paragraph, or the bullet after a linked bullet) moves to the page's next
    mention when that one scores within ADJACENT_NUDGE. A clearly better link
    still goes in the bullet or next to its neighbour.
    """
    used_pages = dict(used_pages or {})
    # a page's exact title, or a phrase right after "check out our guide on...", is the writer pointing
    # at that page: it wins over the page's other mentions and over overlapping shorter phrases
    strong_spans: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for t in found:
        if t.strong:
            strong_spans[t.node_id].append((t.start, t.start + len(t.anchor)))
    found = [t for t in found if t.strong or not any(t.start < b and a < t.start + len(t.anchor)
                                                     for a, b in strong_spans.get(t.node_id, ()))]
    if SKIP_OPENING and opening:
        elsewhere = {t.page.id for t in found if t.node_id != opening}
        found = [t for t in found if t.strong or not (t.node_id == opening and t.page.id in elsewhere)]
    by_page: Dict[int, List[TermLink]] = defaultdict(list)
    for t in found:
        by_page[t.page.id].append(t)

    # first mention: per page, the earliest occurrence scoring within SLACK of
    # the best goes first; the page's other occurrences are fallbacks in case
    # that paragraph is already full.
    def tag(o) -> str:
        return (layout or {}).get(o.node_id, ("p", None, None))[0]

    def eff(o) -> float:                 # the score selection ranks by (the nudged one)
        if o.strong:
            return 2.0 + o.score         # the writer pointed at this page here: always first
        return o.score - (BULLET_NUDGE if layout and tag(o) == "li" else 0.0)

    primary: List[TermLink] = []
    backup: List[TermLink] = []
    for pid, occ in by_page.items():
        top = max(eff(o) for o in occ)
        occ.sort(key=lambda o: (node_order.get(o.node_id, 0), o.start))
        pick = next((o for o in occ if o.kind == "title"), None) or next((o for o in occ if o.cue), None) or \
            next(o for o in occ if eff(o) >= top - FIRST_MENTION_SLACK)
        primary.append(pick)
        backup.extend(o for o in occ if o is not pick)
    ranked = sorted(primary, key=lambda o: -eff(o))
    if prefer is not None:
        by_node: Dict[str, List[int]] = defaultdict(list)
        for i, o in enumerate(ranked):
            by_node[o.node_id].append(i)
        for nid, slots in by_node.items():
            if len(slots) > MAX_LINKS_PER_NODE:           # cluttered: the cluster's pages go first
                reordered = sorted((ranked[i] for i in slots), key=lambda o: (not prefer(o), -o.score))
                for i, o in zip(slots, reordered):
                    ranked[i] = o
    preferred = ranked + sorted(backup, key=lambda o: -eff(o))
    backups_of: Dict[int, List[TermLink]] = defaultdict(list)
    for o in backup:
        backups_of[o.page.id].append(o)
    linked_nodes: Set[str] = set()

    def beside(o) -> bool:
        """Would o sit right next to a link: same paragraph, or a bullet after/before a linked bullet."""
        if not layout:
            return False
        if o.node_id in linked_nodes:
            return True
        t_, prev, nxt = layout.get(o.node_id, ("p", None, None))
        return t_ == "li" and any(n in linked_nodes and layout.get(n, ("p",))[0] == "li" for n in (prev, nxt) if n)

    chosen: List[TermLink] = []
    n_commercial = 0
    per_node: Dict[str, int] = defaultdict(int)
    spans_used: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    # STACKING NEVER COSTS A LINK. A link Jev passed whose spot is busy (paragraph full, crowded
    # stretch, right next to another link) moves to the same page's next mention when that one
    # is calm; with no calm mention anywhere it goes back where it was, stacked (second pass).
    stacked: Dict[int, List[TermLink]] = defaultdict(list)

    def place(t: TermLink) -> None:
        nonlocal n_commercial
        if crowd is not None:
            crowd.add(t.node_id)
        n_commercial += int(getattr(t.page, "page_type", "blog") in page_types.COMMERCIAL)
        chosen.append(t)
        linked_nodes.add(t.node_id)
        used_pages[t.page.id] = used_pages.get(t.page.id, 0) + 1
        per_node[t.node_id] += 1
        spans_used[t.node_id].append((t.start, t.start + len(t.anchor)))

    def overlaps(t: TermLink) -> bool:
        return any(not (t.start + len(t.anchor) <= a or t.start >= b) for a, b in spans_used[t.node_id])

    for t in preferred:
        if len(chosen) >= budget:
            break
        if used_pages.get(t.page.id, 0) >= links_per_page or overlaps(t):
            continue
        if t.kind != "title" and not anchor_ok(t.anchor, t.score, t.punct_ok):
            continue
        is_com = getattr(t.page, "page_type", "blog") in page_types.COMMERCIAL
        if is_com and commercial_max is not None and n_commercial >= commercial_max:
            continue
        busy = per_node[t.node_id] >= MAX_LINKS_PER_NODE
        if not busy and crowd is not None and not crowd.fits(t.node_id, t.anchor):
            crowd.skipped.append((t.node_id, t.page.id))
            busy = True
        if not busy and ADJACENT_NUDGE > 0 and not t.strong and beside(t) and any(
                o.score >= t.score - ADJACENT_NUDGE and not beside(o) for o in backups_of.get(t.page.id, ())):
            busy = True                      # a comparable mention elsewhere: it gets the link instead
        if busy:
            stacked[t.page.id].append(t)     # try the page's other mentions first
            continue
        place(t)

    # second pass: pages whose every mention was busy - link the best one anyway, stacked
    for pid, opts in sorted(stacked.items(), key=lambda kv: -max(eff(o) for o in kv[1])):
        if len(chosen) >= budget:
            break
        if used_pages.get(pid, 0) >= links_per_page:
            continue                         # it found a calm mention after all
        if commercial_max is not None and n_commercial >= commercial_max and \
                getattr(opts[0].page, "page_type", "blog") in page_types.COMMERCIAL:
            continue
        t = next((o for o in opts if not overlaps(o)), None)
        if t is not None:
            place(t)

    # the intro gets a link: editors almost always link the paragraph that
    # introduces the topic. Move (or add) the best intro mention there.
    if INTRO_LINK and intro and not any(t.node_id in intro for t in chosen):
        # never at the cost of a link the writer pointed at (an exact title, "check out our guide on...")
        pinned = {c.page.id for c in chosen if c.strong}
        cands = [t for t in found if t.node_id in intro and t.node_id != opening and t.score >= TERM_KEEP
                 and t.page.id not in pinned
                 and anchor_ok(t.anchor, t.score, t.punct_ok) and not overlaps(t)
                 and not (commercial_max is not None and n_commercial >= commercial_max
                          and getattr(t.page, "page_type", "blog") in page_types.COMMERCIAL
                          and t.page.id not in {c.page.id for c in chosen})]
        if cands:
            best = max(cands, key=lambda t: t.score)
            had = [c for c in chosen if c.page.id == best.page.id]
            chosen = [c for c in chosen if c.page.id != best.page.id]
            if not had and len(chosen) >= budget and chosen:
                chosen.remove(min(chosen, key=lambda c: c.score))      # stay within the ceiling
            chosen.append(best)
    chosen.sort(key=lambda t: (node_order.get(t.node_id, 0), t.start))
    return chosen
