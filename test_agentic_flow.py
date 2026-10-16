"""
test_agentic_flow.py
=====================
Offline test for candidates_agentic.py's control flow - no GEMINI_API_KEY
or network needed. Monkeypatches _generate_with_retry() to simulate what
Gemini's responses WOULD look like, using the real google.genai.types
shapes (verified against the installed SDK), so this actually exercises
the real loop / tool-execution / grounding-check logic in
propose_edit_for_node_agentic(), not just a hand-wave.

Two scenarios:
  1. THE MOTIVATING CASE: an SEO content-refresh paragraph that name-drops
     "Zoho Projects integration" in passing. The model searches for it,
     the real _search_pages_impl() finds the real Zoho page (which a
     topic-level/post-level filter would have missed - see the
     conversation this file came out of), and the final proposal is
     grounded and accepted.
  2. THE GROUNDING-CHECK CASE: a model response that "finalizes" with a
     target_post_id it never actually searched for - this must be
     rejected (proposal=None), proving the guard in
     propose_edit_for_node_agentic() actually fires rather than trusting
     the model's final answer at face value.

Run: python3 test_agentic_flow.py

NOTE ON WHAT'S FAKED HERE: _search_pages_impl() normally uses the real
sentence-transformers embedding model (same as candidates.py), which needs
a one-time network download from huggingface.co - unavailable in a
network-locked sandbox (same limitation noted elsewhere in this codebase).
This test patches _search_pages_impl() itself to a canned lookup instead,
because what's actually being verified here is the AGENTIC LOOP and the
GROUNDING CHECK - the tool-calling control flow - not embedding quality,
which candidates.py already covers. On your own machine, with the real
model available, you can delete the patch below and it'll use the real
scorer unchanged.
"""
from unittest.mock import patch
from google.genai import types

from models import LinkableNode
import candidates_agentic as ca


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


def _text_response(json_text: str):
    """Builds a fake `response` object shaped enough like the real
    GenerateContentResponse for our code to read .text off of it."""
    class _R:
        text = json_text
    return _R()


def _function_call_response(name: str, args: dict):
    part = types.Part(function_call=types.FunctionCall(name=name, args=args))
    content = types.Content(role="model", parts=[part])
    candidate = types.Candidate(content=content)
    class _R:
        candidates = [candidate]
    return _R()


def _no_call_response(text: str = "(done searching)"):
    part = types.Part(text=text)
    content = types.Content(role="model", parts=[part])
    candidate = types.Candidate(content=content)
    class _R:
        candidates = [candidate]
    return _R()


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

    # Simulated Gemini turns, in order:
    #   1. model calls search_pages("Zoho Projects integration")
    #   2. model has nothing more to search -> finalizes with the real id
    #      it just discovered (900)
    call_sequence = [
        _function_call_response("search_pages", {"query": "Zoho Projects integration"}),
        _no_call_response(),
    ]
    final = _text_response(
        '{"has_proposal": true, "node_id": "n1", "operation": "INJECTION", '
        '"existing_anchor_text": null, "existing_href": null, '
        '"new_anchor_text": "Zoho Projects integration", '
        '"target_post_id": 900, "reason": "Passing mention of a real integration page."}'
    )

    calls = {"n": 0}
    def fake_generate(contents, config):
        if getattr(config, "tools", None):
            resp = call_sequence[calls["n"]]
            calls["n"] += 1
            return resp
        return final

    with patch.object(ca, "_generate_with_retry", side_effect=fake_generate), \
         patch.object(ca, "_search_pages_impl", side_effect=_fake_search_pages_impl):
        proposal, transcript, raw_json = ca.propose_edit_for_node_agentic(
            node, _FakeWP(), PAGE_TITLES, return_debug=True
        )

    print(f"\nSearches made: {[q for q, _ in transcript]}")
    for q, results in transcript:
        print(f"  query={q!r} -> {[(r['target_post_id'], r['title']) for r in results]}")

    print(f"\nFinal proposal: {proposal}")
    assert proposal is not None, "expected a grounded proposal to be accepted"
    assert proposal.target_post_id == 900, "expected the Zoho page, discovered via search"
    print("\nPASS: agentic search caught a page-topic-irrelevant, node-specific mention.")


def scenario_2_grounding_check_rejects_ungrounded_target():
    print("\n" + "=" * 78)
    print("SCENARIO 2: model 'finalizes' with a target_post_id it never")
    print("            actually searched for - must be rejected")
    print("=" * 78)

    node = LinkableNode(node_id="n2", text="Some paragraph text here.")

    # Model searches for something, finds page 101, then in its FINAL
    # answer proposes page 900 instead - which it never actually saw.
    call_sequence = [
        _function_call_response("search_pages", {"query": "content strategy"}),
        _no_call_response(),
    ]
    final = _text_response(
        '{"has_proposal": true, "node_id": "n2", "operation": "INJECTION", '
        '"existing_anchor_text": null, "existing_href": null, '
        '"new_anchor_text": "paragraph text", '
        '"target_post_id": 900, "reason": "Ungrounded - never searched for this."}'
    )

    calls = {"n": 0}
    def fake_generate(contents, config):
        if getattr(config, "tools", None):
            resp = call_sequence[calls["n"]]
            calls["n"] += 1
            return resp
        return final

    with patch.object(ca, "_generate_with_retry", side_effect=fake_generate), \
         patch.object(ca, "_search_pages_impl", side_effect=_fake_search_pages_impl):
        proposal = ca.propose_edit_for_node_agentic(node, _FakeWP(), PAGE_TITLES)

    print(f"\nFinal proposal: {proposal}")
    assert proposal is None, "expected the ungrounded target_post_id to be rejected"
    print("\nPASS: grounding check correctly dropped a target the model never searched for.")


if __name__ == "__main__":
    scenario_1_zoho_case()
    scenario_2_grounding_check_rejects_ungrounded_target()
    print("\nAll offline scenarios passed.")
