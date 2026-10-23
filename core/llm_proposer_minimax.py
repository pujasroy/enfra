"""
llm_proposer_minimax.py - MiniMax writes the anchor text for fallback links.
==============================================================================

WHERE IT SITS
    pipeline.py -> jev_linker.select_targets() picks WHICH page each paragraph links
    to. For word links (term_linker) the anchor is the matching phrase itself, so no
    language model is needed. For fallback links (a paragraph Jev is sure about but
    whose text names the page only loosely) MiniMax writes the anchor: it is given the
    paragraph and the one page Jev chose, and proposes an edit.

WHAT IT RETURNS
    LinkProposal objects (models.py): which operation (INJECTION = link existing
    words verbatim; GENERATED_INJECTION = reword 2-6 words into a short anchor, always
    flagged for review), the anchor text, the target page id. validator.py then checks
    every proposal against the real HTML before anything is applied.

HOW A CALL WORKS
    1. Each paragraph is looked up in a disk cache first (llm_proposal_cache.json),
       keyed by model + prompt version + the paragraph's text + its candidate pages.
       A repeat question costs nothing.
    2. The rest are packed into as few requests as fit MAX_PROMPT_TOKENS (one request
       sees many paragraphs, so it can avoid giving one page to two of them).
    3. MiniMax's answer is parsed defensively: its <think>...</think> reasoning is
       stripped, the JSON object is cut out of any surrounding text, and every entry
       is validated against the LinkProposal schema.
    4. Rate limits and server errors are retried with back-off; other errors are raised.

MiniMax's API is OpenAI-compatible, so this uses the `openai` package with MiniMax's
base URL. Needs MINIMAX_API_KEY. topic_maps.py also uses this module's client to name
a site's topics.

Settings: MINIMAX_MODEL (MiniMax-M3; M2.7 was retired by MiniMax in Oct 2026), MINIMAX_MAX_PROMPT_TOKENS_PER_REQUEST (20,000),
MINIMAX_MAX_OUTPUT_TOKENS (28,000 - MiniMax is a reasoning model, so the output budget
must cover its thinking as well as the answer).
"""
from __future__ import annotations

import data_dir
import hashlib
import json
import os
import random
import re
import threading
import time
from typing import Dict, List, Optional, Set, Tuple

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError

from models import Candidate, LinkableNode, LinkProposal

MINIMAX_BASE_URL = "https://api.minimax.io/v1"
MINIMAX_MODEL = os.environ.get("MINIMAX_MODEL", "MiniMax-M3")
_MAX_PROMPT_TOKENS_PER_REQUEST = int(os.environ.get("MINIMAX_MAX_PROMPT_TOKENS_PER_REQUEST", "20000"))
_MAX_OUTPUT_TOKENS = int(os.environ.get("MINIMAX_MAX_OUTPUT_TOKENS", "28000"))
_MAX_ATTEMPTS = 5                 # connection / server errors
# M3 thinks before it answers: a request with several paragraphs can take minutes. One clear
# timeout here; the SDK's own silent retries are off, so the log shows every wait.
_TIMEOUT_SECONDS = float(os.environ.get("MINIMAX_TIMEOUT", "300"))
# ...and a cap on one answer's TOTAL time: M3 keeps streaming its thinking, so a very long think
# never trips the timeout above. Past this, the answer is abandoned and asked again with less
# thinking (one paragraph rarely needs more than a minute).
_DEADLINE_SECONDS = float(os.environ.get("MINIMAX_DEADLINE", "120"))
_RETRY_DEADLINE_SECONDS = float(os.environ.get("MINIMAX_RETRY_DEADLINE", "60"))   # retry rounds: shorter, less thinking
_BASE_BACKOFF_SECONDS = 3
_MAX_RATE_LIMIT_ATTEMPTS = 3
_RATE_LIMIT_RETRY_SECONDS = 20
CACHE_PATH = data_dir.path("llm_proposal_cache.json")
# Bump when the prompt changes, so answers to an older prompt aren't reused from the cache.
_PROMPT_VERSION = "v7-jev-words"
# one paragraph per request, this many at once: each answer comes back in about the time of one
# paragraph, and a failure only costs that paragraph (MINIMAX_PARAGRAPHS_PER_REQUEST > 1 = batches)
_PER_REQUEST = int(os.environ.get("MINIMAX_PARAGRAPHS_PER_REQUEST", "1"))
_PARALLEL = max(1, int(os.environ.get("MINIMAX_PARALLEL", "4")))
# "full" = the old prompt with all six operations (editing existing links too). The default asks
# only for what the engine uses MiniMax for: the words a new link sits on.
FULL_PROMPT = os.environ.get("MINIMAX_PROMPT", "slim") == "full"


# ==========================================================================
# The prompt
# ==========================================================================
BATCH_SYSTEM_PROMPT = """You are an internal-linking assistant for a WordPress blog.
You will be given MULTIPLE nodes at once, each one a separate paragraph/
list-item/heading from the same post, clearly separated by a
"--- NODE <id> ---" header.

Each node block's TEXT and EXISTING LINKS are the ONLY things you are
allowed to edit for that node - an edit's node_id, new_anchor_text,
existing_anchor_text, existing_href, and existing_plain_text must all come
from THAT node's own TEXT/EXISTING LINKS, never from another node's block.

Some node blocks also include a CONTEXT section - the plain text of the
paragraph(s) immediately before and/or after this node in the actual post.
CONTEXT is background ONLY, to help you judge whether a link truly fits
here (e.g. whether the surrounding discussion is still about the same
topic as an existing link's target, or whether a candidate page is
actually relevant to what this whole section is about, not just this one
sentence in isolation). NEVER source new_anchor_text, existing_anchor_text,
or existing_plain_text from CONTEXT text - those must always be verbatim
substrings of that node's own TEXT. CONTEXT exists to inform your judgment
about THIS node's own edit, not to hand you extra text to edit.

The candidate pages (the real pages you may link to) may appear in one of
two layouts, depending on the request: either ONE shared "CANDIDATE
PAGES" list before all the node blocks (meaning that exact same list of
pages applies to every node below it), or a separate "CANDIDATE PAGES FOR
THIS NODE" list inside each individual node's own block. Either way, the
rule is the same: only ever pick a target_post_id that appears in a
candidate list actually shown to you. Each candidate page is shown with
its title AND a short excerpt of what it CURRENTLY actually says - use
the excerpt, not just the title, to judge real topical fit: a page's
title can be stale or generic (a page titled "SEO Tools" may have been
rewritten since and now be about something else entirely), so the excerpt
is the more reliable signal of what a reader would actually find there.
This also applies to an EXISTING link already in a node: if that
node's own EXISTING LINKS entry names a target whose current excerpt no
longer matches the surrounding text (see CONTEXT above), treat it the same
as any other stale link worth fixing with STRING_REPLACE/URL_REPLACE/
URL_STRING_REPLACE - don't assume an existing link is still a good fit
just because it's already there.

For each node, you may propose AT MOST ONE link edit - except a node whose
MUST LINK line names several pages: there, one edit PER PAGE named (each on
different words; never overlapping each other or the RESERVED words). Edits
are chosen from these six operations: URL_REPLACE, STRING_REPLACE, URL_STRING_REPLACE, INJECTION,
GENERATED_REPLACE, GENERATED_INJECTION.

The first four are VERBATIM operations: the anchor text must already exist,
word for word, in the node's own text. The last two are GENERATED
operations: the FINAL displayed anchor is short new wording you write
yourself, for when no existing phrase in the node's text works as-is for
the best candidate - e.g. the node's wording is about an older, less
specific topic, and the most relevant candidate is a newer or more
specific page the node's exact words never quite name.

IMPORTANT: a GENERATED operation is NOT for inserting a link with no
connection to the node's actual text. It is a SMALL rewording of text that
is ALREADY there and ALREADY at least somewhat related - never a full
rewrite, and never used when a node has no real overlap with any
candidate at all. If nothing in a node's text has any real connection to
a relevant candidate, propose nothing for that node, exactly as you would
today.

STRONGLY PREFER a verbatim operation whenever any existing phrase in the
node's text can reasonably serve as the anchor - EXCEPT on a node marked
REWORD FIRST (below), where rewording is the preferred operation. Only use a GENERATED
operation when you have checked and no existing phrase works AS WRITTEN,
but a real, related phrase in the node's text is still there to build
from.

Hard rules (apply separately, per node):
  - You may ONLY pick target_post_id values that appear in a candidate
    list that applies to that node (the shared list above all nodes, if
    that's the layout you were given, or that node's own list otherwise).
    Never invent an id or url.
  - For URL_REPLACE, STRING_REPLACE, URL_STRING_REPLACE, INJECTION:
    new_anchor_text MUST be an exact, verbatim substring of THAT NODE'S
    text. Do not paraphrase, translate, or summarize it.
  - For GENERATED_REPLACE, GENERATED_INJECTION: write your new anchor into
    generated_text - a short, natural phrase (1-8 words), in the same
    voice/tone as the surrounding text. Also copy that same text into
    new_anchor_text (the field is always required by the schema, but for
    these two operations only generated_text is actually used).
  - existing_anchor_text and existing_href MUST exactly match one of the
    existing links given for that node, for URL_REPLACE, STRING_REPLACE,
    URL_STRING_REPLACE, and GENERATED_REPLACE (all four require replacing a
    link that is really there). Leave both null for INJECTION and
    GENERATED_INJECTION (neither has an existing link to point at).
  - For GENERATED_INJECTION ONLY: set existing_plain_text to a real,
    verbatim phrase from that node's text that is NOT already part of a
    link - this is the real text your generated_text is replacing. It must
    be an exact substring of the node's text, same rule as new_anchor_text
    for the verbatim ops. Leave existing_plain_text null for every other
    operation.
  - If nothing in a node's candidate list is genuinely relevant, DO NOT
    include an entry for that node at all - it is fine, and expected, for
    your output to have fewer entries than there were nodes.
  - Every entry you DO return must set node_id to the exact id from that
    node's own "--- NODE <id> ---" header.
  - Respond ONLY as a JSON array of proposals in the schema you are given.
    Do not output HTML, markdown, or any prose outside the array.

CROSS-NODE RULE (apply across ALL nodes in this request together, not per
node in isolation): if more than one node below could reasonably link to
the SAME target_post_id, do NOT propose that target for all of them.
Compare the nodes competing for it and propose it for ONLY the single node
where it is the best, most natural fit (the strongest topical match, the
most natural anchor phrase, the most central mention of that
topic/entity) - leave it out of every other node's entry entirely, even if
those other nodes also have a reasonable, weaker connection. A page should
normally be linked at most once across this whole request unless it is
genuinely central to more than one distinct, well-separated part of the
post. This is your judgment call to make - you can see every node's actual
text here, which is a better position to decide from than a rule applied
after the fact with no way to compare quality.
"""

SCHEMA_INSTRUCTIONS = """
Respond with a single JSON OBJECT (not a bare array) of exactly this shape:
{"proposals": [ <zero or more proposal objects, one per node you are editing> ]}

Each proposal object must have exactly these fields:
  - node_id: string (required) - the exact id from that node's own header
  - operation: string (required) - one of "URL_REPLACE", "STRING_REPLACE",
    "URL_STRING_REPLACE", "INJECTION", "GENERATED_REPLACE",
    "GENERATED_INJECTION"
  - existing_anchor_text: string or null
  - existing_href: string or null
  - existing_plain_text: string or null
  - new_anchor_text: string (required, even for GENERATED_* operations -
    see the rules above for what to put there)
  - generated_text: string or null
  - target_post_id: integer (required) - must be one of the target_post_id
    values shown in a candidate list you were actually given
  - reason: string or null - a short note on why this edit makes sense

If a node has nothing worth linking, simply omit an entry for it - do not
include a null or empty placeholder entry. Output ONLY the JSON object,
no markdown code fences, no prose before or after it.
"""

# Added after scoring runs against real editors' links: long invented anchors and
# edits to links that don't exist were the main failure modes.
ANCHOR_STYLE_RULES = """

ANCHOR STYLE (strict - these override anything above):
  - An anchor is 1-4 words: a noun phrase naming the concept the target page
    explains, copied exactly from the node's text. Never link a whole clause,
    a verb phrase, or a sentence fragment.
  - Use INJECTION when a 1-4 word phrase in the node clearly names the target
    page's concept (e.g. "content decay" for a content-decay guide).
  - REWORDING: if the node talks about the target's concept but only in loose
    words (e.g. "pages losing traction" for a content-decay guide), use
    GENERATED_INJECTION: existing_plain_text = that exact phrase from the node
    (at most 6 words), generated_text = a 2-4 word rewording that names the
    concept the way the target page does (e.g. "decaying content pages").
    The sentence must keep its meaning, read naturally and stay grammatical
    with the new words; keep the original capitalisation style. An editor
    reviews every rewording before it is published.
  - Use STRING_REPLACE / URL_REPLACE / URL_STRING_REPLACE / GENERATED_REPLACE
    ONLY when that node's EXISTING LINKS list is non-empty, and only for a
    link that appears in it exactly. Never invent an existing link.
  - If the node doesn't genuinely talk about what the target page is about,
    propose nothing for that node.
"""
FULL_SYSTEM_PROMPT = BATCH_SYSTEM_PROMPT + SCHEMA_INSTRUCTIONS + ANCHOR_STYLE_RULES

# What MiniMax is for now: the page is already chosen (Jev); MiniMax only picks or rewords the words
# the link sits on. Two operations, short instructions - less to think about, nothing to contradict.
LINK_SYSTEM_PROMPT = """You write internal links for a blog post. You get a paragraph (sometimes a few, each
under a "--- NODE <id> ---" header) and, for each, the site page(s) to link from it. The page was
already chosen by a separate relevance check: your only job is the WORDS the link sits on.

Two operations, nothing else:
  INJECTION - link 1-4 words that are already in the paragraph, copied verbatim. Use it when those
    words clearly name what the page covers ("content decay" for a content-decay guide).
  GENERATED_INJECTION - reword a short phrase that is already in the paragraph (existing_plain_text:
    at most 6 words, copied verbatim, not part of a link) into a 2-6 word anchor that names what the
    page covers (generated_text). Use it when the paragraph talks about the page's subject only in
    loose words ("pages losing traction" -> "decaying content pages"). The sentence must keep its
    meaning, stay grammatical and read naturally; keep the capitalisation style. An editor reviews
    every rewording.

Rules:
  - Words come from THAT node's TEXT only - never from CONTEXT (background only) or another node.
  - Never touch, overlap or put an anchor inside an EXISTING LINK, and never use RESERVED words.
  - An anchor names the page's concept as a noun phrase: never a whole clause, a verb phrase or a
    sentence fragment, and it never starts or ends on a small word (of, for, the, and, with, during...).
  - target_post_id must be one listed for that node. At most one edit per page.
  - A node WITHOUT a MUST LINK line: leave a page out if a link to it would read wrong (fewer edits is
    fine). A node WITH a MUST LINK line: those pages were chosen for this paragraph - link each one,
    and leave a page out only if no phrase in the paragraph is about it at all.
"""
LINK_SCHEMA = """
Respond with ONE JSON object: {"proposals": [ ... ]} - each proposal has:
  node_id (string), operation ("INJECTION" or "GENERATED_INJECTION"), target_post_id (integer),
  new_anchor_text (string: the verbatim words for INJECTION; the same text as generated_text for
  GENERATED_INJECTION), existing_plain_text (GENERATED_INJECTION only: the verbatim words being
  reworded; otherwise null), generated_text (GENERATED_INJECTION only; otherwise null),
  reason (string, short, optional).
Output only the JSON object - no code fences, no prose.
"""
SYSTEM_PROMPT = FULL_SYSTEM_PROMPT if FULL_PROMPT else LINK_SYSTEM_PROMPT + LINK_SCHEMA

_CONTEXT_CHARS = 400   # surrounding-paragraph text per neighbour, so context doesn't balloon the prompt


# One instruction per paragraph, never two that pull different ways (MiniMax called the old pair
# "weird" and went round in circles): what to link, how, and the only reason to leave one out.
MUST_LINK_NOTE = ("MUST LINK target_post_id={pid} here: the writer points the reader to it in this paragraph "
                  "(\"check out our guide on X\", \"the full walkthrough: X\" - then link X). Link the 1-4 words "
                  "that name what the page covers (INJECTION); if no words do, reword at most 6 words of a phrase "
                  "about it into an anchor that does (GENERATED_INJECTION). Leave it out only if no phrase in this "
                  "paragraph is about it at all.")
CLUSTER_LINK_NOTE = ("MUST LINK, REWORD FIRST: link {each}target_post_id={pids} here - {pages} in the same topic "
                     "cluster as this post, and this paragraph was chosen as the best place. No words here name "
                     "{them} yet (checked against the titles and terms), so for each page: take a phrase of at most "
                     "6 words from TEXT that is about the same thing and reword it into a short anchor that names "
                     "the page (GENERATED_INJECTION) - Prefer GENERATED_INJECTION. If 1-4 words already name the "
                     "page exactly, link those instead (INJECTION). {different}Leave a page out only if no phrase "
                     "in this paragraph is about it at all.")
MUST_LINK_MANY = ("MUST LINK EACH of target_post_id={pids} here (pages in the same topic cluster as this post). "
                  "One edit per page, each on different words that name what THAT page covers: INJECTION on 1-4 "
                  "existing words, or if none do, GENERATED_INJECTION rewording at most 6 words. Leave a page out "
                  "only if no phrase in this paragraph is about it at all.")
KEEP_LINKS_NOTE = ("EXISTING LINKS ARE FIXED: the links already in the text were placed by the editor and stay "
                   "exactly as they are - never URL_REPLACE, STRING_REPLACE, URL_STRING_REPLACE, GENERATED_REPLACE "
                   "or remove them, and never put a new anchor inside one.")
WORDS_NOTE = ("WORDS FOR target_post_id={pid}: \"{words}\" - a separate check picked these as the words in this "
              "paragraph that are about the page. Reword them (existing_plain_text = exactly these words) into a "
              "short anchor that names what the page covers; if they already name it, link them as they are.")
FEEDBACK_NOTE = ("LAST TRY for target_post_id={pid} didn't work: {why} Write it differently this time.")
RESERVED_NOTE = ("RESERVED (already being linked in this paragraph - never use these words, or overlap them, "
                 "as an anchor): {words}")


def build_batch_user_prompt(nodes_and_candidates: List[Tuple[LinkableNode, List[Candidate]]],
                            all_nodes_in_order: Optional[List[LinkableNode]] = None,
                            must_link: Optional[Set[str]] = None,
                            reserved: Optional[Dict[str, List[str]]] = None,
                            reword_first: Optional[Set[str]] = None, keep_links: bool = False,
                            words: Optional[Dict[str, Dict[int, str]]] = None,
                            feedback: Optional[Dict[str, Dict[int, str]]] = None) -> str:
    """
    One prompt for several paragraphs ("nodes"). Each node block has its TEXT, its
    EXISTING LINKS (resolved to the target's current title when the target is a
    candidate), optionally a CONTEXT of the paragraphs before and after it
    (all_nodes_in_order), and its candidate pages. When every node shares one
    candidate list, the list is printed once at the top instead of under every node.
    Nodes in must_link (cluster links, cluster_linker.py) get a MUST LINK line - naming every
    candidate when there are several. reserved {node_id: [anchors]}: phrases already being
    linked in that paragraph this run (term links), which MiniMax must leave alone.
    """
    must_link = must_link or set()
    reserved = reserved or {}
    reword_first = reword_first or set()
    words, feedback = words or {}, feedback or {}
    lines: List[str] = []
    if keep_links and FULL_PROMPT:          # the slim prompt never edits existing links anyway
        lines += [KEEP_LINKS_NOTE, ""]
    keys = {tuple(sorted((c.target_post_id, c.title, c.url) for c in cands)) for _, cands in nodes_and_candidates}
    shared = nodes_and_candidates[0][1] if len(keys) == 1 and nodes_and_candidates else None

    def fmt(c: Candidate) -> str:
        excerpt = f' excerpt="{c.excerpt}"' if c.excerpt else ""
        return f'  - target_post_id={c.target_post_id} title="{c.title}"{excerpt}'

    if shared is not None:
        lines.append("CANDIDATE PAGES (same list applies to every node below - pick target_post_id from here only):")
        lines += [fmt(c) for c in shared]
        lines.append("")
    position = {n.node_id: i for i, n in enumerate(all_nodes_in_order)} if all_nodes_in_order is not None else {}

    for node, cands in nodes_and_candidates:
        lines.append(f"--- NODE {node.node_id} ---")
        if node.node_id in position:
            i = position[node.node_id]
            ctx = []
            if i > 0 and all_nodes_in_order[i - 1].text.strip():
                ctx.append(f'PRECEDING: "{all_nodes_in_order[i - 1].text.strip()[:_CONTEXT_CHARS]}"')
            if i < len(all_nodes_in_order) - 1 and all_nodes_in_order[i + 1].text.strip():
                ctx.append(f'FOLLOWING: "{all_nodes_in_order[i + 1].text.strip()[:_CONTEXT_CHARS]}"')
            if ctx:
                lines.append("CONTEXT (surrounding paragraphs - background only, never a source of anchor text):")
                lines += [f"  {c}" for c in ctx]
        lines.append(f'TEXT: "{node.text}"')
        by_url: Dict[str, Candidate] = {c.url: c for c in (shared if shared is not None else cands)}
        if node.existing_links:
            lines.append("EXISTING LINKS IN THIS TEXT:")
            for link in node.existing_links:
                target = by_url.get(link.href)
                if target is not None:
                    excerpt = f' current_excerpt="{target.excerpt}"' if target.excerpt else ""
                    lines.append(f'  - anchor_text="{link.anchor_text}" href="{link.href}" '
                                 f'current_title="{target.title}"{excerpt}')
                else:
                    lines.append(f'  - anchor_text="{link.anchor_text}" href="{link.href}"')
        else:
            lines.append("EXISTING LINKS IN THIS TEXT: none")
        if shared is None:
            lines.append("CANDIDATE PAGES FOR THIS NODE (pick target_post_id from here only):")
            lines += [fmt(c) for c in cands]
        if reserved.get(node.node_id):
            lines.append(RESERVED_NOTE.format(words=" | ".join(f'"{w}"' for w in reserved[node.node_id])))
        if node.node_id in must_link and cands:
            pids = ", ".join(str(c.target_post_id) for c in cands)
            many = len(cands) > 1
            if node.node_id in reword_first:
                lines.append(CLUSTER_LINK_NOTE.format(
                    each="EACH of " if many else "", pids=pids, pages="pages" if many else "a page",
                    them="them" if many else "it", different="Each page on different words. " if many else ""))
            elif many:
                lines.append(MUST_LINK_MANY.format(pids=pids))
            else:
                lines.append(MUST_LINK_NOTE.format(pid=cands[0].target_post_id))
        for c in cands:
            w = (words.get(node.node_id) or {}).get(c.target_post_id)
            if w:
                lines.append(WORDS_NOTE.format(pid=c.target_post_id, words=w))
            why = (feedback.get(node.node_id) or {}).get(c.target_post_id)
            if why:
                lines.append(FEEDBACK_NOTE.format(pid=c.target_post_id, why=why.rstrip(".") + "."))
        lines.append("")
    return "\n".join(lines)


# ==========================================================================
# The answer cache (exact-match: a changed paragraph or candidate list is a miss)
# ==========================================================================
_cache: Optional[Dict[str, List[dict]]] = None


def _cache_key(node: LinkableNode, candidates: List[Candidate], must: bool = False,
               reserved: Optional[List[str]] = None, mode: str = "") -> str:
    payload = json.dumps({"model": f"{MINIMAX_MODEL}|{_PROMPT_VERSION}" + ("|must-link" if must else "") + mode,
                          "reserved": sorted(reserved or []),
                          "node_text": node.text,
                          "existing_links": [(l.anchor_text, l.href) for l in node.existing_links],
                          "candidates": sorted((c.target_post_id, c.title, c.url, c.excerpt) for c in candidates)},
                         sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_CACHE_LOCK = threading.Lock()          # two refreshes may read / write the cache at once


def _cache_get(key: str) -> Optional[List[LinkProposal]]:
    global _cache
    with _CACHE_LOCK:
        if _cache is None:
            _cache = {}
            if os.path.exists(CACHE_PATH):
                try:
                    with open(CACHE_PATH, encoding="utf-8") as fh:
                        _cache = json.load(fh)
                except (OSError, ValueError):
                    _cache = {}
        entry = _cache.get(key)
    return None if entry is None else [LinkProposal.model_validate(item) for item in entry]


def _cache_put(key: str, proposals: List[LinkProposal]) -> None:
    _cache_get(key)                      # make sure the cache is loaded
    with _CACHE_LOCK:
        _cache[key] = [p.model_dump() for p in proposals]
        tmp = f"{CACHE_PATH}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(_cache, fh, indent=2)
        os.replace(tmp, CACHE_PATH)


# ==========================================================================
# Calling MiniMax
# ==========================================================================
_client: Optional[OpenAI] = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.environ.get("MINIMAX_API_KEY")
        if not api_key:
            raise RuntimeError("MINIMAX_API_KEY is not set (put it in .env or the environment).")
        _client = OpenAI(api_key=api_key, base_url=MINIMAX_BASE_URL, timeout=_TIMEOUT_SECONDS, max_retries=0)
    return _client


class _TooLong(Exception):
    """One answer ran past MINIMAX_DEADLINE."""


def _call_with_retry(user_prompt: str, system_prompt: str, label: str = "", quick: bool = False,
                     deadline: Optional[float] = None):
    """
    One chat completion, STREAMED: M3 thinks before it answers, and a streamed answer keeps the
    connection busy the whole time instead of sitting silent until a timeout. Returns an object
    shaped like a normal response (.choices[0].message.content / .reasoning_content,
    .choices[0].finish_reason). Rate limit (429): wait (Retry-After) and retry. Connection, 5xx
    or a stall: back off and retry (after a stall, with less thinking). Other 4xx: raise.
    Asks for JSON mode first and drops it once if MiniMax rejects the parameter (400).
    """
    from types import SimpleNamespace as NS
    client = _get_client()
    json_mode, server_errors, rate_limits = True, 0, 0
    limit = deadline or _DEADLINE_SECONDS
    while True:
        t0 = time.time()
        try:
            kwargs = dict(model=MINIMAX_MODEL, temperature=0.1, max_tokens=_MAX_OUTPUT_TOKENS, stream=True,
                          messages=[{"role": "system", "content": system_prompt},
                                    {"role": "user", "content": user_prompt}])
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            if quick:                      # after a stall: think less, answer sooner
                kwargs["extra_body"] = {"reasoning_effort": "low"}
            out, thought, finish = [], [], None
            stream = client.chat.completions.create(**kwargs)
            for chunk in stream:
                waited = time.time() - t0
                if waited > limit:
                    try:
                        stream.close()
                    except Exception:
                        pass
                    raise _TooLong(f"{waited:.0f}s, {sum(map(len, thought)):,} characters of thinking, "
                                   f"{sum(map(len, out)):,} of answer")
                if not getattr(chunk, "choices", None):
                    continue
                c = chunk.choices[0]
                finish = getattr(c, "finish_reason", None) or finish
                d = c.delta
                if getattr(d, "reasoning_content", None):
                    thought.append(d.reasoning_content)
                if getattr(d, "content", None):
                    out.append(d.content)
            msg = NS(content="".join(out), reasoning_content="".join(thought))
            return NS(choices=[NS(message=msg, finish_reason=finish)])
        except _TooLong as e:
            server_errors += 1
            if server_errors >= _MAX_ATTEMPTS or quick:      # already the quick try: no third chance
                raise RuntimeError(f"no answer within {limit:.0f}s ({e})")
            print(f"  [minimax] {label or 'request'}: over {limit:.0f}s ({e}) - asking again with "
                  f"less thinking (retry {server_errors}/{_MAX_ATTEMPTS})")
            quick = True
        except APITimeoutError:
            server_errors += 1
            if server_errors >= _MAX_ATTEMPTS:
                raise
            print(f"  [minimax] nothing received for {time.time() - t0:.0f}s (stalled) - asking again with "
                  f"less thinking (retry {server_errors}/{_MAX_ATTEMPTS})")
            quick = True
        except RateLimitError as e:
            rate_limits += 1
            if rate_limits >= _MAX_RATE_LIMIT_ATTEMPTS:
                raise
            try:
                wait = float(e.response.headers.get("retry-after") or _RATE_LIMIT_RETRY_SECONDS)
            except Exception:
                wait = _RATE_LIMIT_RETRY_SECONDS
            print(f"  [minimax] rate limited - waiting {wait:.0f}s (retry {rate_limits}/{_MAX_RATE_LIMIT_ATTEMPTS})")
            time.sleep(wait)
        except (APIConnectionError, APIStatusError) as e:
            status = getattr(e, "status_code", None)
            if status is not None and status < 500:
                if quick and status == 400 and "reasoning" in str(e).lower():
                    print("  [minimax] reasoning_effort not accepted - retrying without it")
                    quick = False
                    continue
                if json_mode and status == 400:
                    print("  [minimax] JSON mode rejected (400) - retrying once without it")
                    json_mode = False
                    continue
                raise
            server_errors += 1
            if server_errors >= _MAX_ATTEMPTS:
                raise
            wait = _BASE_BACKOFF_SECONDS * 2 ** (server_errors - 1)
            print(f"  [minimax] {'server error ' + str(status) if status else 'connection error'} - "
                  f"waiting {wait:.0f}s (retry {server_errors}/{_MAX_ATTEMPTS})")
            time.sleep(wait + random.uniform(0, 1))


def _extract_json_object(text: str) -> str:
    """The JSON answer inside MiniMax's reply: drop <think>...</think> reasoning, then
    take the first '{' to the last '}' (it sometimes adds code fences or a sentence)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start, end = text.find("{"), text.rfind("}")
    return text if start == -1 or end < start else text[start:end + 1]


def _find_proposals(text: str):
    """The last complete {"proposals": ...} object anywhere in the text (an answer written after,
    or inside, an unclosed <think> block, or followed by a sentence) - or None."""
    dec = json.JSONDecoder()
    for m in reversed(list(re.finditer(r'\{\s*"proposals"', text or ""))):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
            if isinstance(obj, dict) and isinstance(obj.get("proposals"), list):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _split_into_batches(items: List[Tuple[LinkableNode, List[Candidate]]],
                        all_nodes_in_order, must_link=None, reserved=None,
                        reword_first=None, keep_links=False, words=None,
                        feedback=None) -> List[List[Tuple[LinkableNode, List[Candidate]]]]:
    """Greedy fill: as many paragraphs per request as fit MAX_PROMPT_TOKENS (chars / 3)."""
    batches, current = [], []
    for item in items:
        trial = current + [item]
        if len(build_batch_user_prompt(trial, all_nodes_in_order, must_link, reserved, reword_first,
                                       keep_links, words, feedback)) // 3 > _MAX_PROMPT_TOKENS_PER_REQUEST and current:
            batches.append(current)
            current = [item]
        else:
            current = trial
    return batches + ([current] if current else [])


def _call_minimax_for_batch(batch, all_nodes_in_order, must_link=None, reserved=None, reword_first=None,
                            keep_links=False, words=None, feedback=None, quick=False):
    user_prompt = build_batch_user_prompt(batch, all_nodes_in_order=all_nodes_in_order, must_link=must_link,
                                          reserved=reserved, reword_first=reword_first, keep_links=keep_links,
                                          words=words, feedback=feedback)
    label = ", ".join(n.node_id for n, _ in batch)
    problem = ""
    for attempt in ((1,) if quick else (1, 2)):   # a garbled answer is asked once more (not in a retry round)
        choice = _call_with_retry(user_prompt, SYSTEM_PROMPT, label=label, quick=quick or attempt == 2,
                                  deadline=_RETRY_DEADLINE_SECONDS if quick else None).choices[0]
        raw = choice.message.content or ""
        finish = getattr(choice, "finish_reason", "unknown")
        thought = getattr(choice.message, "reasoning_content", None) or ""
        parsed = _find_proposals(raw) or _find_proposals(thought)
        if parsed is None:
            try:
                parsed = json.loads(_extract_json_object(raw))
            except json.JSONDecodeError:
                parsed = None
        if parsed is not None:
            items = parsed["proposals"] if isinstance(parsed, dict) else parsed
            return [LinkProposal.model_validate(item) for item in items], user_prompt, raw
        problem = (f"no JSON in the answer (finish_reason={finish!r}, {len(raw):,} characters; "
                   f"it began: {raw.strip()[:160]!r})")
        if attempt == 1:
            print(f"  [minimax] {label}: {problem} - asking again with less thinking")
    raise RuntimeError(f"MiniMax's answer for {len(batch)} paragraph(s) wasn't JSON, twice: {problem}")


class ProposalList(list):
    """A list of proposals that also says which paragraphs got no answer (.failed)."""
    failed: List[str] = []


def propose_edits_for_nodes_batch(nodes_and_candidates: List[Tuple[LinkableNode, List[Candidate]]],
                                  all_nodes_in_order: Optional[List[LinkableNode]] = None,
                                  return_debug: bool = False, must_link: Optional[Set[str]] = None,
                                  reserved: Optional[Dict[str, List[str]]] = None,
                                  reword_first: Optional[Set[str]] = None, keep_links: bool = False,
                                  words: Optional[Dict[str, Dict[int, str]]] = None,
                                  feedback: Optional[Dict[str, Dict[int, str]]] = None, quick: bool = False):
    """
    Proposals for every (paragraph, candidate pages) pair: cached answers first, the
    rest in as few MiniMax requests as fit. With return_debug, also returns the
    prompts and raw answers (joined with ---BATCH---). must_link: node ids that are cluster
    links - MiniMax is told to link there (rewording up to 6 words if no words fit).
    reserved: {node_id: [anchors]} already being linked in that paragraph this run.
    reword_first: node ids where no phrase names the page - rewording is MiniMax's first choice.
    keep_links: the post's existing links are the editor's and must not be touched.
    words: {node_id: {page id: words}} Jev picked for that page there - MiniMax rewords exactly those.
    feedback: {node_id: {page id: why}} - a retry round: why the last try for that page didn't work.
    quick: a retry round - less thinking, a shorter time limit.
    """
    words, feedback = words or {}, feedback or {}
    must_link = set(must_link or ())
    reserved = reserved or {}
    reword_first = set(reword_first or ())

    def key(node, cands):
        mode = ("|reword-first" if node.node_id in reword_first else "") + ("|keep-links" if keep_links else "")
        extra = {k: v for k, v in (("w", words.get(node.node_id)), ("f", feedback.get(node.node_id))) if v}
        if extra:
            mode += "|" + json.dumps(extra, sort_keys=True, default=str)
        return _cache_key(node, cands, node.node_id in must_link, reserved.get(node.node_id), mode)
    items = [(n, c) for n, c in nodes_and_candidates if c]
    proposals: List[LinkProposal] = []
    to_ask = []
    for node, cands in items:
        cached = _cache_get(key(node, cands))
        if cached is None:
            to_ask.append((node, cands))
        else:
            proposals.extend(cached)
    if items and len(to_ask) < len(items):
        print(f"{len(items) - len(to_ask)} paragraph(s) answered from the MiniMax cache (free).")
    prompts, raws = [], []
    if _PER_REQUEST <= 1:
        batches = [[item] for item in to_ask]
    else:
        batches = _split_into_batches(to_ask, all_nodes_in_order, must_link, reserved, reword_first,
                                      keep_links, words, feedback) if to_ask else []
    if batches:
        print(f"Calling MiniMax ({MINIMAX_MODEL}) for {len(to_ask)} paragraph(s): {len(batches)} request(s), "
              f"{min(_PARALLEL, len(batches))} at a time...")

    def run(batch):
        t0 = time.time()
        try:
            got, prompt, raw = _call_minimax_for_batch(batch, all_nodes_in_order, must_link, reserved,
                                                       reword_first, keep_links, words, feedback, quick)
            print(f"  [minimax] {', '.join(n.node_id for n, _ in batch)}: {len(got)} edit(s) in {time.time() - t0:.0f}s")
            return batch, (got, prompt, raw), None
        except Exception as exc:          # this paragraph only: the others still come back
            print(f"  [minimax] {', '.join(n.node_id for n, _ in batch)}: failed after {time.time() - t0:.0f}s "
                  f"({type(exc).__name__}: {str(exc)[:160]})")
            return batch, None, exc

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=_PARALLEL) as ex:
        results = list(ex.map(run, batches))
    failed: List[str] = []
    for batch, ok, exc in results:
        if ok is None:
            failed += [n.node_id for n, _ in batch]
            continue
        got, prompt, raw = ok
        prompts.append(prompt)
        raws.append(raw)
        for node, cands in batch:       # cache each paragraph's own answer (an empty list is an answer too)
            mine = [p for p in got if p.node_id == node.node_id]
            _cache_put(key(node, cands), mine)
            proposals.extend(mine)
    if results and all(ok is None for _, ok, _ in results):
        raise results[0][2]               # nothing came back at all: the caller says so
    proposals = ProposalList(proposals)
    proposals.failed = failed             # paragraphs MiniMax couldn't answer (the run notes them)
    if return_debug:
        return proposals, ("\n\n---BATCH---\n\n".join(prompts) or None), ("\n\n---BATCH---\n\n".join(raws) or None)
    return proposals
