"""
test_dedup_cap.py
==================
Standalone test for the new cross-node dedup cap in validator.py
(MAX_LINKS_PER_TARGET_PER_RUN / links_used_per_target).

Simulates what would happen if TWO DIFFERENT nodes both got proposals
pointing at the SAME target_post_id in the same run - the exact "lost
context across calls" scenario the manager raised. Doesn't touch Gemini
or the real blog post; just proposals crafted by hand so the test is fast
and has no network dependency.

Run: python3 test_dedup_cap.py
"""
from bs4 import BeautifulSoup

from models import LinkableNode, Candidate, LinkProposal, Operation
from validator import validate_all, MAX_LINKS_PER_TARGET_PER_RUN


class _FakeParsedPost:
    """
    Minimal stand-in for parser.ParsedPost - just the two methods
    validate_all() actually needs (.node() and .tag_for()) - so this test
    can keep hand-building LinkableNodes directly instead of round-tripping
    through parse_post(). validate_all now needs a live DOM tag per node
    too (for the patchability checks added in validator.py - see
    _check_anchor_is_patchable), so each node's tag is built fresh from its
    own plain text. That's faithful here since none of these test nodes
    have inline tags/nesting to worry about.
    """
    def __init__(self, nodes_by_id):
        self._nodes_by_id = nodes_by_id
        self._tags_by_id = {
            node_id: BeautifulSoup(f"<p>{node.text}</p>", "html.parser").p
            for node_id, node in nodes_by_id.items()
        }

    def node(self, node_id):
        return self._nodes_by_id[node_id]

    def tag_for(self, node_id):
        return self._tags_by_id[node_id]


class _FakeWP:
    """Pretends target_post_id=999 is a real, published page."""
    def resolve_permalink(self, post_id):
        return f"https://enfra.ai/blog/fake-{post_id}/"

    def post_is_valid_target(self, post_id):
        return post_id == 999


def main():
    # Two unrelated nodes, each with the word "content" in their text, both
    # about to propose linking to the SAME target_post_id=999 - as if two
    # separate LLM calls (or two entries in one batch) each independently
    # decided that page was the best match, with no idea the other node
    # already used it.
    nodes_by_id = {
        "n1": LinkableNode(node_id="n1", text="Good content strategy matters."),
        "n2": LinkableNode(node_id="n2", text="Great content strategy wins."),
    }

    proposals = [
        LinkProposal(
            node_id="n1",
            operation=Operation.INJECTION,
            new_anchor_text="content strategy",
            target_post_id=999,
            reason="First proposal, targets 999.",
        ),
        LinkProposal(
            node_id="n2",
            operation=Operation.INJECTION,
            new_anchor_text="content strategy",
            target_post_id=999,
            reason="Second proposal, SAME target 999 - should be rejected.",
        ),
    ]

    accepted, rejected = validate_all(proposals, _FakeParsedPost(nodes_by_id), wp=_FakeWP(), current_post_id=0)

    print(f"MAX_LINKS_PER_TARGET_PER_RUN = {MAX_LINKS_PER_TARGET_PER_RUN}")
    print(f"Accepted: {len(accepted)}")
    for e in accepted:
        print(f"  [{e.node_id}] -> target via {e.operation.value}, new_href={e.new_href}")
    print(f"Rejected: {len(rejected)}")
    for p, reason in rejected:
        print(f"  [{p.node_id}] {reason}")

    # --- Assertions -----------------------------------------------------
    assert len(accepted) == 1, "expected exactly ONE accepted (first proposal to target 999)"
    assert accepted[0].node_id == "n1", "expected n1's proposal to be the one that wins"
    assert len(rejected) == 1, "expected exactly ONE rejected (the duplicate target)"
    assert rejected[0][0].node_id == "n2"
    assert "already linked" in rejected[0][1]

    print("\nPASS: duplicate target_post_id across two different nodes was caught deterministically.")


if __name__ == "__main__":
    main()
