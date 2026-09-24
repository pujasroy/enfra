# Interlinking Engine (prototype)

Fixes the WordPress internal-linking reliability problem by never letting an
LLM regenerate or rewrite full post HTML. Instead: parse the post into
individual text nodes -> LLM proposes structured edits only (no HTML, no
free-typed URLs) -> deterministic validator rejects anything hallucinated ->
deterministic patcher edits only the exact matched nodes -> safety check ->
write to WordPress with an automatic revision snapshot.

## Run it

```
pip3 install -r requirements.txt
export GEMINI_API_KEY=your-key-here
python3 demo.py
```

No WordPress site needed to see it work — that's mocked
(`wp_client.FakeWordPressSite`) with the exact same interface the real
version would have. The LLM call is NOT mocked: `pipeline.py` calls the
real Gemini API through `llm_proposer_gemini.py`, so a `GEMINI_API_KEY` is
required to run `demo.py` (there used to be a `llm_proposer.py` mock for a
fully offline run; it was removed once the real integration became the
only proposer).

`candidates.py` now uses a *real* local embedding model
(`sentence-transformers` / `all-MiniLM-L6-v2`) for semantic similarity
between node text and page titles — not a mock. The first run downloads
the model automatically (~80MB, one time, then cached locally). This
requires normal internet access to huggingface.co; it will fail inside a
network-restricted sandbox, but works fine on a regular laptop.

## Files, in the order the pipeline uses them

| File | Theory step | What it does |
|---|---|---|
| `models.py` | contract | Pydantic schemas every other file shares, incl. the LLM's forced output shape (`LinkProposal`) |
| `wp_client.py` | — | All WordPress REST API access lives here. `resolve_permalink()` is the only source of truth for URLs. |
| `parser.py` | 1. Parse, don't stringify | HTML -> DOM tree + list of text-only `LinkableNode`s. Images/shortcodes/etc. never become nodes. |
| `candidates.py` | 2. Candidate generator | Per-node shortlist of real target pages, built before any LLM call. Uses real MiniLM embeddings + cosine similarity. |
| `llm_proposer_gemini.py` | 3. LLM call, structured output only | Real Gemini API call. Sends a batch of nodes (any size, including one) + their candidates to the LLM; forces a `LinkProposal` JSON array back via Gemini's structured-output mode. No `href` field the model can write freely. |
| `validator.py` | 4. Validator | Deterministic checks (anchor is real substring, claimed existing link is real, target page exists) + resolves the real href. Rejects anything that fails. |
| `patcher.py` | 5. Patch applier | Edits only the exact DOM node matched by `node_id`. Everything else serializes back byte-identical. |
| `pipeline.py` | 6/7. Safety net + review | Wires it all together, runs image/link-count assertions before writing, supports `dry_run=True` for a review-before-push UI. |
| `demo.py` | — | End-to-end runnable example with a seeded fake post. |

## What to swap for production

1. **`wp_client.py`** — replace `FakeWordPressSite` with real `requests` calls
   to `GET/POST /wp-json/wp/v2/posts/{id}` using Application Password auth
   (or however Enfra already authenticates to customer WP sites).
2. **`llm_proposer_gemini.py`** — already the real Gemini structured-output
   call, using `list[LinkProposal]` directly as the schema (every call goes
   through `propose_edits_for_nodes_batch`, even for a single node, as a
   batch of one — there's no separate single-node call path anymore). If
   Enfra ends up on a different LLM provider, swap this file's
   `_call_with_retry` body for that provider's structured-output/tool-calling
   equivalent — `build_batch_user_prompt` is already production-shaped and
   provider-agnostic.
3. **`candidates.py`** — already uses real MiniLM embeddings; consider
   swapping for whatever embedding/vector-search setup Enfra's actual
   backend already maintains for other content-analysis features (if one
   exists), so you're not maintaining two separate embedding pipelines.
4. Wire `pipeline.refresh_internal_links(post_id, wp, page_titles, dry_run=True)`
   into the review UI (point 7) so a writer sees the diff before it's pushed;
   call it again with `dry_run=False` on approval, or automatically if you
   decide to skip manual review once you trust the validator's track record.