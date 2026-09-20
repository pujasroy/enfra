# Interlinking Engine (prototype)

Fixes the WordPress internal-linking reliability problem by never letting an
LLM regenerate or rewrite full post HTML. Instead: parse the post into
individual text nodes -> LLM proposes structured edits only (no HTML, no
free-typed URLs) -> deterministic validator rejects anything hallucinated ->
deterministic patcher edits only the exact matched nodes -> safety check ->
write to WordPress with an automatic revision snapshot.

## Run it

```
pip install beautifulsoup4 pydantic
python3 demo.py
```

No WordPress site or LLM API key needed to see it work — both are mocked
(`wp_client.FakeWordPressSite`, `llm_proposer.propose_edits_for_node`) with
the exact same interface the real versions would have.

## Files, in the order the pipeline uses them

| File | Theory step | What it does |
|---|---|---|
| `models.py` | contract | Pydantic schemas every other file shares, incl. the LLM's forced output shape (`LinkProposal`) |
| `wp_client.py` | — | All WordPress REST API access lives here. `resolve_permalink()` is the only source of truth for URLs. |
| `parser.py` | 1. Parse, don't stringify | HTML -> DOM tree + list of text-only `LinkableNode`s. Images/shortcodes/etc. never become nodes. |
| `candidates.py` | 2. Candidate generator | Per-node shortlist of real target pages, built before any LLM call. |
| `llm_proposer.py` | 3. LLM call, structured output only | Sends one node's text + candidates to the LLM; forces `LinkProposal` JSON back. No `href` field the model can write freely. |
| `validator.py` | 4. Validator | Deterministic checks (anchor is real substring, claimed existing link is real, target page exists) + resolves the real href. Rejects anything that fails. |
| `patcher.py` | 5. Patch applier | Edits only the exact DOM node matched by `node_id`. Everything else serializes back byte-identical. |
| `pipeline.py` | 6/7. Safety net + review | Wires it all together, runs image/link-count assertions before writing, supports `dry_run=True` for a review-before-push UI. |
| `demo.py` | — | End-to-end runnable example with a seeded fake post. |

## What to swap for production

1. **`wp_client.py`** — replace `FakeWordPressSite` with real `requests` calls
   to `GET/POST /wp-json/wp/v2/posts/{id}` using Application Password auth
   (or however Enfra already authenticates to customer WP sites).
2. **`llm_proposer.py`** — replace the mock body of `propose_edits_for_node`
   with a real structured-output call (tool-calling / `response_format`)
   using `LinkProposal.model_json_schema()` as the schema. The prompt-building
   function (`build_user_prompt`) is already production-shaped.
3. **`candidates.py`** — replace the keyword-overlap `score()` logic with a
   real embedding similarity lookup against whatever content index Enfra
   already maintains.
4. Wire `pipeline.refresh_internal_links(post_id, wp, page_titles, dry_run=True)`
   into the review UI (point 7) so a writer sees the diff before it's pushed;
   call it again with `dry_run=False` on approval, or automatically if you
   decide to skip manual review once you trust the validator's track record.
