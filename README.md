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

## Filtering candidates for large sites

`pipeline.py` has two ways to tell the LLM what pages it's allowed to link
to, and picks between them automatically based on how many pages a site
actually has (`CANDIDATE_POOL_FILTER_THRESHOLD`, default 60 pages):

- **Below the threshold**: `candidates.get_all_candidates()` - the LLM sees
  every real page, no pre-filtering, so 100% of relevance judgment is the
  model's call. Fine for a small site, and the most accurate option when
  it's affordable.
- **At/above the threshold**: `candidates.get_candidates()` - a per-node
  shortlist (default top 5), so a site with hundreds/thousands of posts
  doesn't put its whole inventory into every node's prompt. Scores a
  blend of (a) semantic cosine similarity between a RETRIEVAL QUERY and
  each page's title+summary, using a (configurable, see below) local
  embedding model, and (b) a lexical-overlap bonus for cases (usually
  product/proper names) where the exact words matter and embeddings
  alone can be marginal. See `candidates.py`'s module docstring for the
  full reasoning and `test_candidates_filter.py` for the mechanics being
  verified offline (fake embeddings - real tuning needs the real model,
  see below).

  The "RETRIEVAL QUERY" is NOT just the node's own text in isolation - it's
  widened with a small, structure-aware window of the node's immediate
  neighbors (`CANDIDATES_CONTEXT_WINDOW_BEFORE`/`_AFTER` below), so a
  sentence that only makes sense next to the one before it ("...this
  integration...") still has something to match on. This changes ONLY
  what text gets searched FOR candidates - the LLM still only ever edits
  the one original node_id, and the patcher still only ever touches that
  one DOM tag. See `candidates.py`'s `_context_window_text()` and
  `test_candidates_filter.py` scenario 6.

Tunable via env vars, no code change needed:

| Env var | Default | What it controls |
|---|---|---|
| `CANDIDATE_POOL_FILTER_THRESHOLD` | `60` | Pool size (page count) at which `pipeline.py` switches from the full list to the per-node filter |
| `CANDIDATES_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Any `sentence-transformers` model name OR a local directory (e.g. `finetune_candidates_model.py`'s output) - see "Training a domain-specific embedding model" below |
| `CANDIDATES_MIN_SIMILARITY` | `0.38` | Blended-score cutoff below which a candidate is dropped |
| `CANDIDATES_LEXICAL_BONUS_WEIGHT` | `0.25` | How much weight the lexical-overlap bonus adds on top of the semantic score |
| `CANDIDATES_TOP_K` | `5` | Max candidates returned per node |
| `CANDIDATES_CONTEXT_WINDOW_BEFORE` | `1` | How many preceding nodes to widen the retrieval query with (stops after including a heading, if hit) |
| `CANDIDATES_CONTEXT_WINDOW_AFTER` | `1` | How many following nodes to widen the retrieval query with (stops before a heading, never includes it) |
| `WP_MAX_CANDIDATE_PAGES` | `200` | Pagination safety cap (pages of 100 posts each) for `wp_client.list_candidate_pages()` |

## Training a domain-specific embedding model

`all-MiniLM-L6-v2` is a decent, free, general-purpose baseline, but it's a
**symmetric** similarity model (trained on "are these two sentences
alike?"), while what `candidates.py` actually does is **asymmetric
retrieval** (a short paragraph finding a relevant page) - a model trained
for that shape (`e5`, `bge`, Cohere's `embed-v3`) is a reasonable upgrade
to try before any fine-tuning at all, and is a one-line swap via
`CANDIDATES_EMBEDDING_MODEL` (no code change). Compare any candidate model
against the current one using `tune_candidate_filter.py`'s eval set - don't
take this README's word for which is better, that eval harness exists
specifically so you don't have to.

Beyond swapping the base model, two scripts fine-tune MiniLM (or any other
sentence-transformers-compatible model) specifically for "does this
paragraph belong linked to this page" - **both need real internet access,
so neither runs in a network-locked sandbox**:

1. **`build_training_data.py`** - harvests REAL, already-labeled training
   pairs for free: a real blog post's EXISTING internal links ARE positive
   examples of "this paragraph and this page title are related" - no
   manual labeling needed. Walks each seed domain's sitemap, parses every
   post with the SAME `parser.py` the real pipeline uses, and turns every
   existing internal link into a `(paragraph_text, target_page_title,
   label=1)` row, plus shuffled negatives. `SEED_DOMAINS` leads with
   Enfra's own blog (`enfra.ai`) - its own editorial linking judgment is
   the closest thing to ground truth for Enfra's own content - followed by
   a few well-known SEO/marketing blogs (Backlinko, Ahrefs, Moz) for
   broader marketing-content vocabulary and style. Checks `robots.txt`
   before fetching anything and fetches slowly/politely - read its module
   docstring before pointing it at a new domain. Writes `training_data.jsonl`.

2. **`finetune_candidates_model.py`** - fine-tunes a base model on that
   dataset with `MultipleNegativesRankingLoss` (the standard loss for
   "these two texts belong together" when you only have positive pairs -
   it treats every OTHER title in the same training batch as an implicit
   negative). Reports a BEFORE vs. AFTER accuracy number on a held-out
   split, so you have actual evidence the fine-tune helped before trusting
   it, and saves the result to `finetuned-interlinking-model/`.

Then point the real pipeline at it with no code change:
```
export CANDIDATES_EMBEDDING_MODEL="$(pwd)/finetuned-interlinking-model"
```
Run `tune_candidate_filter.py` again with this model set to confirm it's
actually an improvement on real, held-out cases before relying on it - a
fine-tune that overfits the training domain is a real risk with a dataset
this size, which is exactly what that comparison is for.

Two scripts exist to justify (and let you re-tune) those defaults against
real data, rather than eyeballing them - **both need the real embedding
model, so they need to run on an unrestricted machine, not this sandbox**:

- `tune_candidate_filter.py` - sweeps `MIN_SIMILARITY`/`LEXICAL_BONUS_WEIGHT`
  over a small hand-labeled eval set and reports precision/recall/F1 per
  setting. Extend `EVAL_CASES` with real (node text, correct target page)
  pairs from an actual client site before trusting a change for it.
- `benchmark_candidate_filter_cost.py` - makes the actual cost problem
  concrete: roughly how many tokens `get_all_candidates()`'s full
  inventory adds to one node's prompt vs. `get_candidates()`'s top-5
  shortlist, at a range of pool sizes, plus how fast the filter's own
  (numpy-vectorized) scoring stays as that pool grows. This one's compute
  benchmark half doesn't need the real model and DOES run in this sandbox.

## Files, in the order the pipeline uses them

| File | Theory step | What it does |
|---|---|---|
| `models.py` | contract | Pydantic schemas every other file shares, incl. the LLM's forced output shape (`LinkProposal`) |
| `wp_client.py` | — | All WordPress REST API access lives here. `resolve_permalink()` is the only source of truth for URLs. |
| `parser.py` | 1. Parse, don't stringify | HTML -> DOM tree + list of text-only `LinkableNode`s. Images/shortcodes/etc. never become nodes. |
| `candidates.py` | 2. Candidate generator | Per-node shortlist of real target pages, built before any LLM call. Blended semantic (configurable embedding model, title+summary) + lexical-overlap score over a context-widened retrieval query, disk-cached, numpy-vectorized - see "Filtering candidates for large sites" above. |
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