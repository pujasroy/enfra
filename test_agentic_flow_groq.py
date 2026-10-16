"""
test_agentic_flow_groq.py
===========================
Offline test for candidates_agentic_groq.py's control flow - no
GROQ_API_KEY or network needed. Monkeypatches _call_with_retry() to
simulate what Groq's responses WOULD look like, using the real OpenAI-
compatible message/tool_call shape, so this actually exercises the real
loop / tool-execution / grounding-check logic in
propose_edit_for_node_agentic(), not just a hand-wave. Mirrors
test_agentic_flow.py's two scenarios exactly, adapted to Groq's shape.

Two scenarios:
  1. THE MOTIVATING CASE: an SEO content-refresh paragraph that name-drops
     "Zoho Projects integration" in passing. The model searches for it,
     the real _search_pages_impl() finds the real Zoho page (which a
     topic-level/post-level filter would have missed), and the final
     proposal is grounded and accepted.
  2. THE GROUNDING-CHECK CASE: a model response that "finalizes" with a
     target_post_id it never actually searched for - this must be
     rejected (proposal=None).

Run: python3 test_agentic_flow_groq.py

NOTE ON WHAT'S FAKED HERE: _search_pages_impl() normally uses the real
sentence-transformers embedding model - unavailable in a network-locked
sandbox (same limitation noted in test_agentic_flow.py). This test patches
_search_pages_impl() itself to a canned lookup instead, for the same
reason given there: what's being verified is the tool-calling control
flow and the grounding check, not embedding quality.
"""
from types import SimpleNamespace
from unittest.mock import patch

from models import LinkableNode
import candidates_agentic_groq as cag


class _FakeWP:
    def list_candidate_pages(self):
        return [
            {"id": 101, "url": "https://enfra.ai/blog/content-optimization-strategy/"},
            {"id": 102, "url": "https://enfra.ai/blog/content-refresh-checklist/"},
            {"id": 900, "url": "https://enfra.ai/integrations/zoho-projects/"},
        ]


PAGE_TITLES = {
    101: "Content Optimization Strategy",
    102: "Content Refresh Checklist",
    900: "Zoho Projects Integration for Enfra",
}


def _fake_search_pages_impl(query, wp, page_titles, top_k=5):
    """Canned stand-in for the real embedding-based search, keyed on
    whatever's actually in the query string - see the module docstring."""
    query_lower = query.lower()
    matches = []
    for page in wp.list_candidate_pages():
        pid = page["id"]
        title = page_titles.get(pid, "")
        if any(word in title.lower() for word in query_lower.split()):
            matches.append({"target_post_id": pid, "title": title, "url": page["url"]})
    return matches[:top_k]


def _tool_call_response(name: str, args_json: str, call_id: str = "call_1"):
    """Builds a fake Groq chat-completion response with one tool call,
    shaped like the real groq SDK's response.choices[0].message."""
    tool_call = SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=args_json),
    )
    message = SimpleNamespace(content=None, tool_calls=[tool_call])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _no_tool_call_response(text: str = "(done searching)"):
    message = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _final_json_response(json_text: str):
    message = SimpleNamespace(content=json_text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def scenario_1_zoho_case():
    print("=" * 78)
    print("SCENARIO 1: passing mention of 'Zoho Projects integration',")
    print("            unrelated to the post's overall topic")
    print("=" * 78)

    node = LinkableNode(
        node_id="n1",
        text="Most teams refresh content quarterly, and some even wire this "
             "into their Zoho Projects integration to track it as a task.",
    )

    # Simulated Groq turns, in order:
    #   1. model calls search_pages("Zoho Projects integration")
    #   2. model has nothing more to search -> no tool_calls, loop ends
    #   3. finalize call -> structured JSON with the real id it discovered (900)
    call_sequence = [
        _tool_call_response("search_pages", '{"query": "Zoho Projects integration"}'),
        _no_tool_call_response(),
    ]
    final = _final_json_response(
        '{"has_proposal": true, "node_id": "n1", "operation": "INJECTION", '
        '"existing_anchor_text": null, "existing_href": null, '
        '"new_anchor_text": "Zoho Projects integration", '
        '"target_post_id": 900, "reason": "Passing mention of a real integration page."}'
    )

    calls = {"n": 0}
    def fake_call_with_retry(messages, tools=None, response_format=None):
        if tools is not None:
            resp = call_sequence[calls["n"]]
            calls["n"] += 1
            return resp
        return final

    with patch.object(cag, "_call_with_retry", side_effect=fake_call_with_retry), \
         patch.object(cag, "_search_pages_impl", side_effect=_fake_search_pages_impl):
        proposal, transcript, raw_json = cag.propose_edit_for_node_agentic(
            node, _FakeWP(), PAGE_TITLES, return_debug=True
        )

    print(f"\nSearches made: {[q for q, _ in transcript]}")
    for q, results in transcript:
        print(f"  query={q!r} -> {[(r['target_post_id'], r['title']) for r in results]}")

    print(f"\nFinal proposal: {proposal}")
    assert proposal is not None, "expected a grounded proposal to be accepted"
    assert proposal.target_post_id == 900, "expected the Zoho page, discovered via search"
    print("\nPASS: agentic search (Groq) caught a page-topic-irrelevant, node-specific mention.")


def scenario_2_grounding_check_rejects_ungrounded_target():
    print("\n" + "=" * 78)
    print("SCENARIO 2: model 'finalizes' with a target_post_id it never")
    print("            actually searched for - must be rejected")
    print("=" * 78)

    node = LinkableNode(node_id="n2", text="Some paragraph text here.")

    # Model searches for something, finds page 101, then in its FINAL
    # answer proposes page 900 instead - which it never actually saw.
    call_sequence = [
        _tool_call_response("search_pages", '{"query": "content strategy"}'),
        _no_tool_call_response(),
    ]
    final = _final_json_response(
        '{"has_proposal": true, "node_id": "n2", "operation": "INJECTION", '
        '"existing_anchor_text": null, "existing_href": null, '
        '"new_anchor_text": "paragraph text", '
        '"target_post_id": 900, "reason": "Ungrounded - never searched for this."}'
    )

    calls = {"n": 0}
    def fake_call_with_retry(messages, tools=None, response_format=None):
        if tools is not None:
            resp = call_sequence[calls["n"]]
            calls["n"] += 1
            return resp
        return final

    with patch.object(cag, "_call_with_retry", side_effect=fake_call_with_retry), \
         patch.object(cag, "_search_pages_impl", side_effect=_fake_search_pages_impl):
        proposal = cag.propose_edit_for_node_agentic(node, _FakeWP(), PAGE_TITLES)

    print(f"\nFinal proposal: {proposal}")
    assert proposal is None, "expected the ungrounded target_post_id to be rejected"
    print("\nPASS: grounding check correctly dropped a target the model never searched for.")


def scenario_3_no_search_needed():
    print("\n" + "=" * 78)
    print("SCENARIO 3: model decides nothing is worth searching for at all")
    print("=" * 78)

    node = LinkableNode(node_id="n3", text="A generic sentence with nothing linkable in it.")

    # Model makes NO tool calls at all - loop ends on the very first turn.
    call_sequence = [_no_tool_call_response()]
    final = _final_json_response(
        '{"has_proposal": false, "node_id": null, "operation": null, '
        '"existing_anchor_text": null, "existing_href": null, '
        '"new_anchor_text": null, "target_post_id": null, "reason": null}'
    )

    calls = {"n": 0}
    def fake_call_with_retry(messages, tools=None, response_format=None):
        if tools is not None:
            resp = call_sequence[calls["n"]]
            calls["n"] += 1
            return resp
        return final

    with patch.object(cag, "_call_with_retry", side_effect=fake_call_with_retry), \
         patch.object(cag, "_search_pages_impl", side_effect=_fake_search_pages_impl):
        proposal, transcript, raw_json = cag.propose_edit_for_node_agentic(
            node, _FakeWP(), PAGE_TITLES, return_debug=True
        )

    print(f"\nSearches made: {[q for q, _ in transcript]}")
    print(f"Final proposal: {proposal}")
    assert proposal is None, "expected no proposal when nothing was worth searching"
    assert transcript == [], "expected zero search_pages calls"
    print("\nPASS: model correctly walked away with no searches and no forced proposal.")


if __name__ == "__main__":
    scenario_1_zoho_case()
    scenario_2_grounding_check_rejects_ungrounded_target()
    scenario_3_no_search_needed()
    print("\nAll offline Groq agentic scenarios passed.")
