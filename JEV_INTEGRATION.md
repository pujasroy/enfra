# Jev integration: candidate refinement

Adds TypeSafe's Jev between `candidates.get_candidates()` and the LLM
proposer. MiniLM handles recall, Jev handles precision and picks the target.

```
parse_post -> get_candidates (loose) -> jev_rerank -> llm_proposer -> validator -> patcher
```

## Files

| File | What it is |
|---|---|
| `jev_rerank.py` | The module. Drop it into `interlinking_engine/`. |
| `ab_compare.py` | Compares the current 0.35 cutoff against Jev and scores both after you label results. |
| `sample_fixture.json` | Three example nodes so you can test the plumbing offline. |

## 1. Install and set the key

Requires Python 3.10+. In your project's venv:

```bash
pip install typesafe-sdk
```

Add `typesafe-sdk` to `requirements.txt`.

Get a key at https://console.typesafe.ai/keys and put it in `.env` (or your shell):

```
TYPESAFE_API_KEY=your-key
JEV_MODEL=jev-latest          # pin to jev-1.13.0 once you're happy
```

Make sure `.env` is in `.gitignore`.

## 2. Smoke test (no key needed)

```bash
python ab_compare.py sample_fixture.json --mock
```

The mock fakes Jev with word overlap, so the numbers mean nothing. It only
proves the module, CSV output and scoring work on your machine.

Then the real thing:

```bash
python ab_compare.py sample_fixture.json
```

If you see `WARNING: ... used the cosine fallback`, the Jev call failed.
The log line above it says why (missing key, SDK not installed, network).

## 3. Wire it into pipeline.py

Find the per-node `get_candidates(...)` call in `refresh_internal_links`.

**a) Loosen retrieval.** MiniLM no longer decides relevance, so give Jev more
to work with. Lower the similarity threshold from 0.35 to about 0.20 and
widen top-k to 30–50 (use whatever parameter names `get_candidates` has).

**b) Rerank right after it:**

```python
from jev_rerank import rerank_candidates

raw_candidates = get_candidates(...)          # your existing call, loosened

jev = rerank_candidates(
    node.text,                                # or however LinkableNode exposes text
    raw_candidates,
    context=surrounding_text,                 # the widened context window, if you have it
    post_title=post_title,
)

if jev.target.candidate is None and not jev.target.requires_review:
    continue                                  # Jev is confident nothing fits: skip the LLM call

node_candidates = [r.candidate for r in jev.survivors]   # original objects, unchanged type
```

`r.candidate` is the exact object `get_candidates` returned, so
`llm_proposer` and `validator` need no changes.

**c) Feed the target and review flag forward.** Two options:

- *Conservative (start here):* pass all survivors to the proposer, as above.
  Then, in the validator or pipeline, set `requires_review=True` on any edit
  whose target isn't `jev.target.candidate`, or when
  `jev.target.requires_review` is true.
- *Aggressive:* pass only `[jev.target.candidate.candidate]` to the
  proposer, so the LLM only chooses anchor and operation. This is cheaper,
  but it means trusting Jev's pick outright.

**d) Dead-link repair (`link_health.py`).** It also calls `get_candidates`.
Run the same rerank there and only `URL_REPLACE` when
`jev.target.candidate` is set and `not jev.target.requires_review`.
Otherwise `REMOVE_LINK`. That keeps it fully deterministic in code, with no
LLM call.

**e) Cross-node conflicts.** When two nodes want the same target, compare
each node's `relevance` for that page and give it to the higher one. This
replaces the arbitrary `cap=1` pick.

## 4. Build a real fixture and A/B it

Temporarily add this right after `get_candidates(...)` in pipeline.py and
run the pipeline in `dry_run=True` on 20–30 real posts:

```python
from ab_compare import record_fixture
record_fixture("fixtures.jsonl", node.id, node.text, raw_candidates,
               context=surrounding_text, post_title=post_title)
```

Use the loose retrieval settings from 3a, so the fixture contains
candidates the old 0.35 cutoff would have dropped. Then:

```bash
python ab_compare.py fixtures.jsonl
```

Open `ab_results.csv`, put `1` (good link) or `0` (bad link) in
`human_label` for each row, and run:

```bash
python ab_compare.py --score ab_results.csv
```

That gives precision and recall for the baseline, Jev keep+review, Jev keep
only, and Jev's chosen targets. Remove the `record_fixture` line afterwards.

## 5. Tuning knobs (env vars, no code changes)

| Var | Default | Effect |
|---|---|---|
| `JEV_KEEP_THRESHOLD` | 0.70 | Noul at or above this: auto-keep |
| `JEV_DROP_THRESHOLD` | 0.30 | Noul at or below this: drop. In between: review |
| `JEV_PICK_MIN_CONFIDENCE` | 0.50 | Choice confidence below this: target needs review |
| `JEV_FALLBACK_SIM_THRESHOLD` | 0.35 | Cosine cutoff used only if Jev is down |
| `JEV_MAX_QUESTIONS_PER_CALL` | 64 | Batch size per request. Raise once tested |

Too many reviews: narrow the gap between keep and drop. Bad links getting
through: raise `JEV_KEEP_THRESHOLD`.

## How it calls Jev

One request per node to `POST https://api.typesafe.ai/v1/systemone`:

- **N Noul questions**, one per candidate: "would a reader of this paragraph
  benefit from a link to this page?" Independent 0–1 values, used for
  keep/review/drop.
- **1 Choice question** over all candidates plus `none`: the probability
  spread picks the target, and its `confidence` gates review.

Jev evaluates questions in parallel, so 30 candidates cost about the same
latency as 3. Results are cached per process by node text and candidate set.

If the call fails, the module falls back to the cosine cutoff, marks the
result `source="fallback"`, and forces `requires_review=True`. The pipeline
never breaks because Jev is down.

## Things to verify on first real run

- The Python SDK's response objects. The module reads
  `response.answers[id].noul / .choice / .probabilities / .confidence`, as
  shown in TypeSafe's docs. If your SDK version differs, the fallback
  warning will tell you.
- Whether there's a per-request question limit. If calls with many
  candidates fail, lower `JEV_MAX_QUESTIONS_PER_CALL`.
- Jev's accuracy on your content. That's what step 4 is for.
