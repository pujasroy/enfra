"""
candidates_agentic.py
======================
An ALTERNATIVE to candidates.py's step-2/step-3 split (pre-compute a fixed
shortlist -> hand it to the LLM). Instead, Gemini gets a `search_pages` TOOL
it can call itself, as many times as it wants (up to a cap), with whatever
query it decides is worth searching for - including a specific phrase deep
in the paragraph that has nothing to do with the post's overall topic (the
"Zoho Projects integration mentioned in an SEO content-refresh post" case
that motivated this file).

This is NOT a replacement for candidates.py in the pipeline (yet) - it's a
side-by-side alternative so you can compare the two approaches before
deciding which one pipeline.py should actually call. Nothing here touches
candidates.py, llm_proposer_gemini.py, or pipeline.py.

THE KEY ARCHITECTURAL DIFFERENCE from every retrieval approach discussed so
far (cosine-only, hybrid dense+lexical, production's RRF+cross-encoder):
those all pick candidates BEFORE the LLM ever sees the node, using a score
WE computed. Here, retrieval happens INSIDE the LLM call, driven by the
model's own read of the text - closer to how a person would actually do
this ("let me search for that thing they mentioned") than to a fixed
pre-ranked pipeline.

WHY THIS STILL CAN'T HALLUCINATE A LINK, even with no pre-vetted candidate
list constraining the schema this time: every target_post_id the model is
allowed to finalize on MUST have actually come back from a real
search_pages() call during this exact conversation - see
`discovered_target_ids` / the grounding check at the bottom of
propose_edit_for_node_agentic(). If the model's final answer names an id it
never searched for and saw, we drop it, same as any other rejection in this
codebase. And even a "grounded" proposal still goes through validator.py
afterward, completely unchanged - resolve href from WordPress, never trust
the model's own text - so this file adds a NEW guard on top of the existing
ones, it doesn't relax any of them.

Requires: pip install google-genai (same as llm_proposer_gemini.py)
Requires: GEMINI_API_KEY environment variable (same as llm_proposer_gemini.py)
"""

from __future__ import annotations
import os
import time
from typing import Dict, List, Optional, Set, Tuple

from google import genai
from google.genai import types, errors

from models import LinkableNode, LinkProposal
from wp_client import WordPressClient
from llm_proposer_gemini import GEMINI_MODEL, GeminiProposalResponse

# Reuse the exact same embedding infrastructure candidates.py already built -
# this file changes WHEN retrieval happens (agent-driven vs. pre-fetched),
# not what scores a query against a page title.
from candidates import _embed_cached, _cosine_similarity

MAX_TOOL_CALLS = 4          # hard cap so a chatty model can't loop forever
SEARCH_TOP_K = 5            # results returned per search_pages() call


AGENTIC_SYSTEM_PROMPT = """You are an internal-linking assistant for a WordPress blog.

You will be given the plain text of ONE paragraph/list-item/heading from a
post, plus its existing links (if any). You do NOT get a pre-made list of
candidate pages - instead you have a `search_pages` tool that searches this
site's real, published pages by whatever query you choose.

How to work:
  - Read the text carefully, including passing mentions of specific
    products, features, or named things - not just the paragraph's main
    topic. A single specific mention (e.g. a product integration named in
    passing) can be worth linking even if it's unrelated to what the rest
    of the paragraph is about.
  - Call search_pages with a focused query for anything in the text that
    might have a real page about it. You may call it more than once if the
    text raises more than one linkable idea, but you have a limited number
    of searches - use them on genuinely distinct ideas, not near-duplicate
    rewordings of the same query.
  - If nothing you find is a good match, or nothing in the text is worth
    linking, say so - do not force a weak link just because you searched.

Hard rules:
  - You may ONLY propose a target_post_id that a search_pages call actually
    returned to you in this conversation. Never propose one you did not see
    in a real search result.
  - new_anchor_text MUST be an exact, verbatim substring of the given text.
    Do not paraphrase, translate, or summarize it.
  - For *_REPLACE operations, existing_anchor_text and existing_href MUST
    exactly match one of the existing links given to you.
  - When you are done searching (or have nothing worth proposing), give your
    final answer in the required JSON schema. Do not output HTML, markdown,
    or prose outside that schema.
"""


def _build_user_prompt(node: LinkableNode) -> str:
    lines = [f'TEXT: "{node.text}"', ""]
    if node.existing_links:
        lines.append("EXISTING LINKS IN THIS TEXT:")
        for l in node.existing_links:
            lines.append(f'  - anchor_text="{l.anchor_text}" href="{l.href}"')
    else:
        lines.append("EXISTING LINKS IN THIS TEXT: none")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The tool itself. This is OUR code, run locally - Gemini never touches the
# site directly, it only ever sees whatever this function decides to hand
# back as a "search result". Swap the body of this for a real WordPress
# search endpoint (or the hybrid dense+lexical scorer from candidates.py) in
# production; the agentic LOOP below doesn't care how search_pages scores
# things internally, only that it returns real (id, title, url) rows.
# ---------------------------------------------------------------------------

SEARCH_PAGES_DECLARATION = types.FunctionDeclaration(
    name="search_pages",
    description=(
        "Search this WordPress site's real, published pages for ones "
        "relevant to a query. Returns up to a few real (title, url) "
        "results you may cite in your final answer - you may NOT propose "
        "a target_post_id you did not see returned here."
    ),
    parameters={
        "type": "OBJECT",
        "properties": {
            "query": {
                "type": "STRING",
                "description": (
                    "A focused search query for ONE specific idea in the "
                    "text - a product name, a feature, a topic. Not the "
                    "whole paragraph verbatim."
                ),
            },
        },
        "required": ["query"],
    },
)


def _search_pages_impl(
    query: str,
    wp: WordPressClient,
    page_titles: Dict[int, str],
    top_k: int = SEARCH_TOP_K,
) -> List[Dict]:
    """
    Real implementation the tool call actually runs. Cosine similarity
    (query vs. title, same embedding model candidates.py uses) plus a small
    lexical bonus for literal substring matches - proper nouns/product
    names (the "Zoho" case) often don't embed distinctively, so a pure
    embedding score alone can bury an exact-name match that a keyword
    check would catch immediately.
    """
    query_vector = _embed_cached(query)
    query_lower = query.lower()

    scored: List[Tuple[float, int, str, str]] = []
    for page in wp.list_candidate_pages():
        pid = page["id"]
        title = page_titles.get(pid, "")
        if not title:
            continue

        title_vector = _embed_cached(title)
        score = _cosine_similarity(query_vector, title_vector)

        if query_lower in title.lower():
            score += 0.25  # lexical bonus - keeps exact-name matches near the top

        scored.append((score, pid, title, page["url"]))

    scored.sort(reverse=True, key=lambda x: x[0])

    return [
        {"target_post_id": pid, "title": title, "url": url}
        for _, pid, title, url in scored[:top_k]
    ]


# ---------------------------------------------------------------------------
# The agentic call itself.
# ---------------------------------------------------------------------------

_client: Optional[genai.Client] = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Get a key at "
                "https://aistudio.google.com/apikey and export it:\n"
                "  export GEMINI_API_KEY=your-key-here"
            )
        _client = genai.Client(api_key=api_key)
    return _client


def _generate_with_retry(contents: List[types.Content], config: types.GenerateContentConfig):
    """Same 503-resilience pattern as llm_proposer_gemini.py's _call_with_retry,
    kept local here since this call shape (multi-turn `contents`, optional
    `tools`) doesn't match that helper's single-prompt signature."""
    client = _get_client()
    last_error = None
    for attempt in range(3):
        try:
            return client.models.generate_content(
                model=GEMINI_MODEL, contents=contents, config=config,
            )
        except errors.ServerError as e:
            last_error = e
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    raise last_error


def propose_edit_for_node_agentic(
    node: LinkableNode,
    wp: WordPressClient,
    page_titles: Dict[int, str],
    max_tool_calls: int = MAX_TOOL_CALLS,
    return_debug: bool = False,
):
    """
    Agentic drop-in for propose_edits_for_node(): same Optional[LinkProposal]
    return shape, but no pre-fetched `candidates` argument - the model finds
    its own via search_pages.

    return_debug=True additionally returns a transcript: the list of
    (query, results) pairs the model actually searched for, so you can show
    "here's what it searched, in what order" the same way run_gemini_demo.py
    shows "here's what was sent" for the non-agentic version.
    """
    search_tool = types.Tool(function_declarations=[SEARCH_PAGES_DECLARATION])
    search_config = types.GenerateContentConfig(
        system_instruction=AGENTIC_SYSTEM_PROMPT,
        tools=[search_tool],
        temperature=0.1,
    )

    contents: List[types.Content] = [
        types.Content(role="user", parts=[types.Part(text=_build_user_prompt(node))])
    ]

    discovered_target_ids: Set[int] = set()
    transcript: List[Tuple[str, List[Dict]]] = []
    hit_call_cap = False

    for call_num in range(max_tool_calls):
        response = _generate_with_retry(contents, search_config)
        candidate = response.candidates[0]
        contents.append(candidate.content)  # model's turn joins the history

        function_call_parts = [
            p for p in candidate.content.parts if p.function_call is not None
        ]
        if not function_call_parts:
            break  # model decided it's done searching

        response_parts = []
        for part in function_call_parts:
            fc = part.function_call
            query = fc.args.get("query", "") if fc.args else ""
            results = (
                _search_pages_impl(query, wp, page_titles)
                if fc.name == "search_pages"
                else []
            )
            discovered_target_ids.update(r["target_post_id"] for r in results)
            transcript.append((query, results))
            response_parts.append(
                types.Part.from_function_response(
                    name=fc.name, response={"results": results}
                )
            )
        contents.append(types.Content(role="user", parts=response_parts))

        if call_num == max_tool_calls - 1:
            hit_call_cap = True

    if hit_call_cap:
        contents.append(types.Content(
            role="user",
            parts=[types.Part(text=(
                "You've reached your search limit. Based ONLY on what you've "
                "already found, give your final answer now - do not call "
                "search_pages again."
            ))],
        ))

    # --- Finalize: same structured-output enforcement as the non-agentic
    #     path (GeminiProposalResponse, imported from llm_proposer_gemini.py -
    #     one schema, one source of truth for "how Gemini says 'no proposal'"). ---
    final_config = types.GenerateContentConfig(
        system_instruction=AGENTIC_SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=GeminiProposalResponse,
        temperature=0.1,
    )
    final_response = _generate_with_retry(contents, final_config)
    raw_json = final_response.text
    parsed = GeminiProposalResponse.model_validate_json(raw_json)

    proposal: Optional[LinkProposal] = None
    if parsed.has_proposal:
        # --- Grounding check: the one guard this file adds that the
        #     non-agentic path doesn't need. There's no pre-vetted candidate
        #     list constraining the schema this time, so we enforce the
        #     same guarantee ourselves: reject anything the model didn't
        #     actually discover via search_pages in THIS conversation. ---
        if parsed.target_post_id not in discovered_target_ids:
            proposal = None
        else:
            proposal = LinkProposal(
                node_id=parsed.node_id or node.node_id,
                operation=parsed.operation,
                existing_anchor_text=parsed.existing_anchor_text,
                existing_href=parsed.existing_href,
                new_anchor_text=parsed.new_anchor_text or "",
                target_post_id=parsed.target_post_id,
                reason=parsed.reason or "",
            )

    if return_debug:
        return proposal, transcript, raw_json
    return proposal