"""
test_context_prompt.py
========================
Offline test (no Gemini/network) for the prompt-building upgrade in
llm_proposer_gemini.py:
  1. Candidate pages are shown with an excerpt, not just a title.
  2. Each node gets a CONTEXT block built from its real document-order
     neighbors (all_nodes_in_order), when that's supplied.
  3. An EXISTING link's href, if it matches one of our own candidate
     pages, gets resolved to that page's CURRENT title/excerpt - so the
     model has something real to judge staleness against.
  4. Backward compatibility: omitting all_nodes_in_order (as every
     existing caller/test does) produces no CONTEXT block at all.

Run: python3 test_context_prompt.py
"""
from models import LinkableNode, ExistingLink, Candidate
from llm_proposer_gemini import build_batch_user_prompt


def test_excerpt_shown_for_candidates():
    node = LinkableNode(node_id="n0", text="Our SEO tools help beginners.")
    candidates = [
        Candidate(target_post_id=1, title="Content Optimization Strategy",
                  url="https://x/co", excerpt="A guide to refreshing old blog content for SEO."),
    ]
    prompt = build_batch_user_prompt([(node, candidates)])
    print(prompt)
    assert 'title="Content Optimization Strategy"' in prompt
    assert 'excerpt="A guide to refreshing old blog content for SEO."' in prompt


def test_context_block_from_neighbors():
    n0 = LinkableNode(node_id="n0", text="First paragraph about onboarding.")
    n1 = LinkableNode(node_id="n1", text="Second paragraph, the one we're evaluating.")
    n2 = LinkableNode(node_id="n2", text="Third paragraph wraps things up.")
    all_nodes = [n0, n1, n2]

    candidates = [Candidate(target_post_id=1, title="Onboarding Guide", url="https://x/o")]
    prompt = build_batch_user_prompt([(n1, candidates)], all_nodes_in_order=all_nodes)
    print(prompt)
    assert "CONTEXT (surrounding paragraphs" in prompt
    assert 'PRECEDING: "First paragraph about onboarding."' in prompt
    assert 'FOLLOWING: "Third paragraph wraps things up."' in prompt
    # the evaluated node's own text still appears as TEXT, separately
    assert 'TEXT: "Second paragraph, the one we\'re evaluating."' in prompt


def test_existing_link_resolved_to_current_title_and_excerpt():
    node = LinkableNode(
        node_id="n0",
        text="Check out our SEO tools guide for more.",
        existing_links=[ExistingLink(node_id="n0", anchor_text="SEO tools guide", href="https://x/seo")],
    )
    candidates = [
        Candidate(target_post_id=5, title="Pricing Plans", url="https://x/seo",
                  excerpt="Compare our monthly and annual pricing tiers."),
    ]
    prompt = build_batch_user_prompt([(node, candidates)])
    print(prompt)
    # the existing link's target has since become a pricing page - the
    # model should be told that, not just handed the bare href
    assert 'current_title="Pricing Plans"' in prompt
    assert 'current_excerpt="Compare our monthly and annual pricing tiers."' in prompt


def test_existing_link_unresolved_falls_back_gracefully():
    """An existing link to something NOT in our candidate pool (external
    site, or a page outside the pool) should just show anchor_text/href,
    exactly like before this change - no crash, no fabricated fields."""
    node = LinkableNode(
        node_id="n0",
        text="See the docs for details.",
        existing_links=[ExistingLink(node_id="n0", anchor_text="docs", href="https://external.example/docs")],
    )
    candidates = [Candidate(target_post_id=1, title="Some Page", url="https://x/other", excerpt="")]
    prompt = build_batch_user_prompt([(node, candidates)])
    print(prompt)
    assert 'anchor_text="docs" href="https://external.example/docs"' in prompt
    assert "current_title=" not in prompt


def test_backward_compatible_without_all_nodes_in_order():
    node = LinkableNode(node_id="n0", text="Some text here.")
    candidates = [Candidate(target_post_id=1, title="A Page", url="https://x/a")]
    prompt = build_batch_user_prompt([(node, candidates)])  # no all_nodes_in_order
    print(prompt)
    assert "CONTEXT" not in prompt


def main():
    test_excerpt_shown_for_candidates()
    print("PASS: candidate excerpt shown alongside title")
    test_context_block_from_neighbors()
    print("PASS: CONTEXT block built from real document-order neighbors")
    test_existing_link_resolved_to_current_title_and_excerpt()
    print("PASS: existing link resolved to target's CURRENT title/excerpt")
    test_existing_link_unresolved_falls_back_gracefully()
    print("PASS: unresolvable existing link falls back to anchor_text/href only")
    test_backward_compatible_without_all_nodes_in_order()
    print("PASS: omitting all_nodes_in_order produces no CONTEXT block (backward compatible)")
    print("\nALL CONTEXT-PROMPT TESTS PASSED.")


if __name__ == "__main__":
    main()
