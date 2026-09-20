"""
llm_proposer.py
===============
STEP 3 from the theory: the LLM call, constrained to structured output.

The critical design choice: the prompt gives the model
  - the node's plain text (nothing else from the post - no surrounding HTML)
  - a numbered shortlist of real Candidate pages (from candidates.py)
  - the existing links already in that node (so it can propose URL_REPLACE /
    STRING_REPLACE / URL_STRING_REPLACE against something real)

and forces the response into the LinkProposal schema (models.py). In a real
deployment this is a call to your LLM provider's structured-output /
tool-calling mode (e.g. Anthropic's tool_use, or OpenAI's response_format
json_schema) with LinkProposal.model_json_schema() passed as the schema -
NOT a plain text completion you regex out afterwards.

Here, propose_edits_for_node() is a mocked stand-in with the same signature,
so you can see exactly where your real API call slots in (marked below) and
run the rest of the pipeline without needing an API key.
"""

from __future__ import annotations
from typing import List, Optional

from models import LinkableNode, Candidate, LinkProposal, Operation

SYSTEM_PROMPT = """You are an internal-linking assistant for a WordPress blog.
You will be given:
  1. The plain text of ONE paragraph/list-item/heading from a post.
  2. A list of existing links already inside that text (if any).
  3. A shortlist of real, existing internal pages you are allowed to link to.

Your job: propose AT MOST ONE link edit for this text, chosen from these
operations: URL_REPLACE, STRING_REPLACE, URL_STRING_REPLACE, INJECTION.

Hard rules:
  - You may ONLY pick target_post_id values that appear in the candidate
    list given to you. Never invent an id or url.
  - new_anchor_text MUST be an exact, verbatim substring of the given text.
    Do not paraphrase, translate, or summarize it.
  - For *_REPLACE operations, existing_anchor_text and existing_href MUST
    exactly match one of the existing links given to you.
  - If nothing in the candidate list is genuinely relevant, return no
    proposal at all rather than forcing a weak link.
  - Respond ONLY in the LinkProposal JSON schema you are given. Do not
    output HTML, markdown, or any prose.
"""


def build_user_prompt(node: LinkableNode, candidates: List[Candidate]) -> str:
    """
    This is what actually gets sent to the model - never the full post HTML,
    never other nodes' text, never a place to type a raw URL.
    """
    lines = [f'TEXT: "{node.text}"', ""]

    if node.existing_links:
        lines.append("EXISTING LINKS IN THIS TEXT:")
        for l in node.existing_links:
            lines.append(f'  - anchor_text="{l.anchor_text}" href="{l.href}"')
    else:
        lines.append("EXISTING LINKS IN THIS TEXT: none")
    lines.append("")

    lines.append("CANDIDATE PAGES YOU MAY LINK TO (pick target_post_id from here only):")
    for c in candidates:
        lines.append(f'  - target_post_id={c.target_post_id} title="{c.title}"')

    return "\n".join(lines)


def propose_edits_for_node(
    node: LinkableNode,
    candidates: List[Candidate],
) -> Optional[LinkProposal]:
    """
    Mocked LLM call. Swap the body of this function for your real structured
    completion call, e.g.:

        response = anthropic_client.messages.create(
            model="claude-...",
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_user_prompt(node, candidates)}],
            tools=[{
                "name": "propose_link_edit",
                "input_schema": LinkProposal.model_json_schema(),
            }],
            tool_choice={"type": "tool", "name": "propose_link_edit"},
        )
        tool_call = response.content[0]
        return LinkProposal.model_validate(tool_call.input)

    The mock below just demonstrates the shape: if there's a candidate and no
    existing link in this node, it proposes an INJECTION using the top
    candidate and the first few words of the node text as the anchor
    (guaranteed to be a real substring, same as a well-behaved model should
    produce).
    """
    if not candidates:
        return None

    top = candidates[0]

    if node.existing_links:
        # Demonstrate a URL_REPLACE: keep the same anchor text, point it at
        # the (better/fresher) candidate page instead.
        existing = node.existing_links[0]
        return LinkProposal(
            node_id=node.node_id,
            operation=Operation.URL_REPLACE,
            existing_anchor_text=existing.anchor_text,
            existing_href=existing.href,
            new_anchor_text=existing.anchor_text,
            target_post_id=top.target_post_id,
            reason="Mock: refreshing stale link to point at more relevant page.",
        )

    words = node.text.strip().split()
    anchor = " ".join(words[:3]) if len(words) >= 3 else node.text.strip()
    if not anchor:
        return None

    return LinkProposal(
        node_id=node.node_id,
        operation=Operation.INJECTION,
        new_anchor_text=anchor,
        target_post_id=top.target_post_id,
        reason=f"Mock: injecting link to '{top.title}'.",
    )
