"""
run_groq_demo.py
=================
Standalone check for llm_proposer_groq.py ONLY, same spirit as
run_summarizer_demo.py: see real Groq output before deciding whether to
actually swap it in for llm_proposer_gemini.py in pipeline.py.

Does NOT touch pipeline.py, candidates.py, or the patcher/validator at
all - it fabricates a couple of small, self-contained LinkableNode +
Candidate objects by hand (no WordPress server needed) and just calls
propose_edits_for_nodes_batch() for real, so you can read the raw
proposals Groq comes back with.

Setup:
    pip3 install groq
    export GROQ_API_KEY=your-key-here
    python3 run_groq_demo.py

Optionally set GROQ_MODEL / GROQ_FALLBACK_MODELS first to try a different
model than the default (llama-3.3-70b-versatile).
"""
from __future__ import annotations
import os
import sys

from models import LinkableNode, Candidate, ExistingLink

BASE_URL_NOTE = "This demo needs no running server - it uses hand-built sample data."


def main():
    if not os.environ.get("GROQ_API_KEY"):
        print("GROQ_API_KEY is not set - export it first:\n  export GROQ_API_KEY=your-key-here")
        sys.exit(1)

    import llm_proposer_groq as proposer

    candidates = [
        Candidate(
            target_post_id=101,
            title="Content Decay: What It Is, Why It Happens, and How to Fix It",
            url="https://enfra.ai/blog/content-decay/",
            excerpt=(
                "Content decay is the gradual erosion of search rankings as pages age; "
                "this guide covers causes and a remediation playbook including refreshing "
                "data, matching current search intent, and strengthening internal links."
            ),
        ),
        Candidate(
            target_post_id=102,
            title="SEO Content Brief: How to Create One That Actually Ranks",
            url="https://enfra.ai/blog/seo-content-brief/",
            excerpt=(
                "A guide to writing content briefs that cover search intent, competitor "
                "analysis, keyword targets, and internal linking requirements."
            ),
        ),
    ]

    nodes = [
        LinkableNode(
            node_id="n1",
            text=(
                "Over time, even well-ranked articles can lose traffic as their information "
                "goes stale and competitors publish fresher pages."
            ),
            existing_links=[],
        ),
        LinkableNode(
            node_id="n2",
            text="Before writing a new post, it helps to plan out exactly what the page needs to cover.",
            existing_links=[
                ExistingLink(node_id="n2", anchor_text="plan out", href="https://enfra.ai/blog/some-other-page/")
            ],
        ),
    ]

    nodes_and_candidates = [(n, candidates) for n in nodes]

    print(f"Calling Groq model '{proposer.GROQ_MODEL}' with {len(nodes)} sample node(s)...\n")
    proposals = proposer.propose_edits_for_nodes_batch(nodes_and_candidates, all_nodes_in_order=nodes)

    print(f"\n--- {len(proposals)} proposal(s) returned ---")
    for p in proposals:
        print(f"node_id={p.node_id} operation={p.operation.value} target_post_id={p.target_post_id}")
        print(f"  new_anchor_text={p.new_anchor_text!r}")
        if p.existing_anchor_text:
            print(f"  existing_anchor_text={p.existing_anchor_text!r} existing_href={p.existing_href!r}")
        if p.reason:
            print(f"  reason: {p.reason}")
        print()


if __name__ == "__main__":
    main()