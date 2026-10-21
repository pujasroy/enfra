# Interlinking Engine

Adds internal links to a blog post the way a good editor would: short, natural anchors
pointing at the page that explains the term, without ever letting a language model
rewrite the post's HTML.

**Core idea:** the post is parsed into small pieces of text ("nodes"). Models only *propose*
edits as structured data ("link these words in node n7 to page 1234"). Plain code checks
every proposal, applies only the ones that pass to exactly those nodes, and checks the
result again before anything is written. Images, embeds, other paragraphs and external
links come out byte-identical.

Two models, two jobs:

| Model | Job | Why this model |
|---|---|---|
| **Jev** (TypeSafe) | *Decides*: which page a phrase or paragraph should link to | Cheap (~$0.042 per million input tokens), answers as probabilities and scores we can put thresholds on |
| **MiniMax** | *Writes*: anchor text for the few fallback links, and topic names for topic maps | Good at language; used as little as possible |

---

## 1. The pipeline (one post)

Entry point: `pipeline.refresh_internal_links(post_id, wp, dry_run=True)`.

```
 post HTML
    │
    ▼
 1 parser.py ──────────── HTML → tree + nodes (p, li, h2–h6, td, leaf divs, loose text)
    │
 2 inventory.py ───────── the site's pages: title + meta description only (delta-synced)
    │
 3 link_health.py ─────── existing internal links that now point at a dead page
    │
 4 jev_linker.py ──────── which page does each node link to?
    │    ├─ A. term links (term_linker.py)  phrase in the text → page that explains it
    │    │      └─ optional: topic order (topic_engine.py, TOPIC_PIPELINE=1)
    │    └─ B. fallback (Stages 1–3)        no phrase matched, but Jev is very sure
    │
 5 proposals ──────────── term links → INJECTION edits (anchor = the phrase, no LLM)
    │                     dead links → URL_REPLACE or REMOVE_LINK (no LLM)
    │                     fallback   → llm_proposer_minimax.py writes the anchor
    │
 6 validator.py ───────── accept / reject each proposal with plain code
 7 patcher.py ─────────── apply accepted edits to those nodes only
 8 safety checks ──────── same images, no lost links, external links untouched
 9 wp_client.py ───────── write back (WordPress keeps a revision) – skipped on dry runs
    │
    ▼
 render_report.py ─────── before / after HTML report
```

### Step by step

1. **Parser** (`parser.py`) – gives every piece of linkable text a stable id (`n0`, `n1`, …)
   stored on the tag itself. Anything that isn't text (images, scripts, shortcodes) never
   becomes a node, so no later step can touch it.
2. **Inventory** (`inventory.py`, `wp_client.py`, `sitemap_source.py`, `page_types.py`) –
   every page the post may link to, as **title + meta description only**. Stored once per
   site and delta-synced: new / edited / removed pages are detected so cached Jev answers
   stay correct. Each page gets a type (blog, docs, product, integration, … junk) from free
   signals (WordPress type, sitemap name, URL words); junk is never a target.
3. **Link health** (`link_health.py`) – an internal link that 404s is repaired from Jev's pick
   (URL_REPLACE) or unwrapped (REMOVE_LINK). A rule, not a judgment call, so no LLM.
4. **Target selection** (`jev_linker.py`) – see section 2.
5. **Proposals** – term links are already exact phrases, so they become edits directly.
   Only fallback paragraphs go to MiniMax (section 3).
6. **Validator** (`validator.py`) – the anchor must be real text in that node, patchable
   (not starting inside a `<strong>`, not overlapping a link), the target page must exist and
   be published, not the post itself, and each page is linked at most once. The URL always
   comes from `wp.resolve_permalink(page_id)` – a model never types a URL.
7. **Patcher** (`patcher.py`) – changes only the tags named by the accepted edits. A phrase
   may cross inline tags (`Our <strong>SEO</strong> tools`) and keeps its formatting.
8. **Safety checks** (`pipeline._run_safety_checks`) – same number of images; links only
   removed where a REMOVE_LINK said so; every external, `#anchor`, `mailto:` and `tel:` link
   identical before and after. One difference aborts the write.
9. **Write** – only when not a dry run, nothing needs human review, and the checks passed.

---

## 2. Jev logic (`jev_linker.py`, `term_linker.py`)

Jev answers three kinds of question:

| Type | Answer | Used for |
|---|---|---|
| **Choice** | one option, with a probability for every option | "which of these pages is the explainer of *'machine learning'* here?" |
| **Noul** | yes/no as a score 0–1 | "is this page a good link for this term?" (absolute, not relative) |
| **Score** | a rubric rating | topic ratings 0–3 (topic tools) |

Every answer is cached by its exact request (`jev_answer_cache.json`), so re-running an
unchanged post costs nothing. Requests are sized by length; a request Jev rejects as too
long is split in half and retried.

### Route A – term links (main route)

Editors link a short **term** to the page that explains it. So:

1. **Term index** (code, free) – terms from every page's title and URL slug, plus the
   anchors the site's own editors already use for that page (`site_anchors.py`, the
   strongest signal). Terms shared by too many pages are dropped as vague.
2. **Match** (code, free) – find terms verbatim in each paragraph (also reordered or
   inflected: "automated workflows" ≈ "workflow automation"; extended to the head noun:
   "RPA" → "RPA tools"). The anchor is always words already in the post.
3. **Judge** (Jev, one request per paragraph) – per matched term, one Choice over the pages
   that carry it + one Noul per page.
4. **Select** (code) – the best term → page pairs for the whole post:
   - a link needs Noul fit ≥ `TERM_KEEP` (0.55); an ordinary one-word anchor needs 0.63
   - each page linked once; the **first mention** wins unless a later one scores 0.20 higher
   - never in the opening paragraph if the page has another mention
   - a link budget of ~1 link per 100 words, at most 2 per paragraph
   - anchor rules: no comma inside, no small word at either end ("across"), no filler alone
5. **Placement nudges** (not bans) – a mention in a bullet counts 0.10 weaker; a link right
   next to another link (same paragraph, or the bullet after a linked bullet) moves to the
   page's next mention if that one scores within 0.10. If no link landed in the intro, the
   best intro mention is moved there. **Crowding**: at most 6 links in any ~100-word stretch.

### Route B – fallback (paragraphs no term covered)

| Stage | Scope | Question | Result |
|---|---|---|---|
| 1 | each **section** (H2 to H2) | Choice over the whole inventory, in groups of ≤250 pages | ~shortlist per section (cached; new/edited pages re-checked with one Noul each) |
| 2 | each **paragraph** | Choice over its section shortlist | top ~10 finalists |
| 3 | each paragraph | Noul per finalist + Choice over finalists + "none" | the pick |

Small sites (≤40 pages) skip Stage 1; short shortlists (≤20) skip Stage 2. A fallback link
needs relevance ≥ `FALLBACK_MIN` (0.85) and may use at most `FALLBACK_SHARE` (30%) of the
link budget, so the fallback only adds links Jev is very sure about. Paragraphs with a dead
link always go through this route to find a replacement.

**Paragraph shortlist** = the section shortlist from Stage 1, narrowed per paragraph by
Stage 2. We tested replacing it with pages from the paragraph's topics (section 4): the
section shortlist held the editor's page 70% of the time, topic candidates 10%, so the
shortlist stays.

---

## 3. MiniMax logic (`llm_proposer_minimax.py`)

MiniMax only sees **fallback** paragraphs – term links never need it.

1. **Input per paragraph:** its text, the paragraphs before and after (context), its existing
   links, and Jev's pick (plus up to 2 other pages Jev rated "keep"), each as title + excerpt.
2. **Cache** – each paragraph is looked up first (`llm_proposal_cache.json`, keyed by model,
   prompt version, text and candidates). A repeat costs nothing.
3. **Batcher** – the rest are packed greedily into as few requests as fit ~20,000 prompt
   tokens. One request sees many paragraphs, so it can avoid giving one page to two of them.
4. **Output** – JSON proposals: INJECTION (link 1–4 existing words verbatim) or
   GENERATED_INJECTION (reword ≤6 words into an anchor that names the page – always marked
   *needs human review*, so the post is never auto-published with one).
5. **Parsing** – `<think>…</think>` reasoning is stripped, the JSON is cut out of the reply,
   every entry is validated against the `LinkProposal` schema. Rate limits and server errors
   are retried with back-off.
6. `pipeline.py` then rejects anchors over 5 words or breaking the anchor rules, and the
   validator checks the rest like any other proposal.

MiniMax's API is OpenAI-compatible (`openai` package, MiniMax base URL, `MINIMAX_API_KEY`).

---

## 4. Topical maps (`topic_maps.py`, `topic_engine.py`)

A **topical map** groups a site's pages into broad topics and subtopics.

**Building a map** (once per site, a few minutes, ~$0.05 per 1,000 pages):
1. sitemap → every page, typed; junk and other languages dropped → titles + metas
2. **MiniMax names** broad topics and subtopics from the titles (one call)
3. **Jev sorts** every page into a broad topic, then into subtopic(s) of it
4. **Page roles** (Jev, one cheap Choice per page): intro / howto / list / compare / product / news / other

**Scoring a page** against the map: Jev rates every topic 0–3 against the whole page, each
section and each paragraph (~$0.02–0.10 per page).

**How the engine uses it – topic order** (`TOPIC_PIPELINE=1`, post level only): after term
links are chosen, walk them in reading order; the first plain multi-word mention of a
subtopic ("content refresh") links that subtopic's **intro page** (the pillar), if Jev rated
it a fair fit for the phrase (≥ `TOPIC_INTRO_MIN`, 0.40). Later mentions keep the deeper
pages; a specific phrase ("content refresh checklist") keeps the page it names.

**What we measured (8 test posts):**

| Idea | Result | Decision |
|---|---|---|
| Topics as a filter (only link pages in the post's topics) | 88% of editor links are in a matched topic, but good and bad links look the same; placement 53 → 43 | not used |
| Out-of-topic links need fit 0.85 | true precision 88% → 92%, but 10 good links lost | not used |
| Topic candidates instead of section shortlists (`TOPIC_MEANING=1`) | editor's page found 10% vs 70% | off |
| Placement nudges | bullet links 42 → 34, two links in one paragraph 20 → 8, exact spot 53 → 56, recall and precision unchanged | **on** |
| Topic order | being measured (`replay_topics.py`) | off until measured |

The map is also a standalone web app (section 6).

---

## 5. Testing

A **test case** is a real published post with its internal links stripped; the editors'
original links are the answer key. Full guide: [TESTING.md](TESTING.md).

```bash
set -a; source .env; set +a                                 # TYPESAFE_API_KEY, MINIMAX_API_KEY
python3 run_case.py --all tests --label base                # every case + a summary
TOPIC_PIPELINE=1 python3 run_case.py --all tests --label topics
python3 run_case.py --sweep base                            # threshold sweep from saved scores, free
python3 -m unittest                                         # offline unit tests, free
```

| Tool | What it does |
|---|---|
| `make_test_case.py` | build test cases from a live URL, a saved page, a seed file, or whole sites (`discover-all`) |
| `run_case.py` | run the pipeline on a case (always a dry run) and score it |
| `score_against_gold.py` | recall, precision, placement, anchor match, miss reasons; **true precision** from your good/bad labels |
| `replay_topics.py` | topic order vs. today, from saved runs (free) |
| `topic_experiment.py`, `build_topic_map.py` | the original topic test and its viewer (`topic_map/`) |

---

## 6. Web apps and deploy

| App | Run locally | What it is |
|---|---|---|
| `webapp/server.py` | `uvicorn webapp.server:app --port 8000` | paste a page's HTML → full engine → before / after |
| `webapp/map_server.py` | `uvicorn webapp.map_server:app --port 8001` | enter any site → its topical map; score any page |

Deployed: the map API on **Render** (free plan, `render.yaml`, `Dockerfile`; maps are lost
when the free server sleeps) and the static page `map_web/` on **Netlify**, which forwards
`/api/*` to Render (`map_web/netlify.toml`). Netlify needs no environment variables.

Keys live in `.env` locally (git-ignored) or in Render's environment settings – never in
the browser code: `TYPESAFE_API_KEY`, `MINIMAX_API_KEY`, optional `APP_PASSWORD` (sent as the
`X-App-Password` header).

---

## 7. Files

| File | Role |
|---|---|
| `pipeline.py` | the whole refresh for one post (entry point) |
| `parser.py` | HTML → nodes |
| `models.py` | shared data shapes (`LinkableNode`, `LinkProposal`, `ValidatedEdit`, …) |
| `inventory.py` | the site's pages, delta-synced |
| `wp_client.py` | the only file that talks to WordPress |
| `sitemap_source.py` | pages from sitemaps (non-WordPress sites) |
| `page_types.py` | page type per URL |
| `site_settings.py` | per-client switches |
| `site_anchors.py` | the site's existing anchor → page links |
| `link_health.py` | dead-link detection and fix |
| `jev_linker.py` | Jev client + target selection (term route + fallback stages) |
| `term_linker.py` | term index, matching, selection, placement nudges, crowding |
| `topic_engine.py` | topic order inside the engine |
| `topic_maps.py` | build / score topical maps (+ API routes) |
| `llm_proposer_minimax.py` | MiniMax anchors for fallback links |
| `validator.py` | deterministic accept / reject |
| `patcher.py` | apply edits to the tree |
| `render_report.py` | before / after HTML report |
| `run_case.py`, `make_test_case.py`, `score_against_gold.py`, `replay_topics.py` | testing |
| `topic_experiment.py`, `build_topic_map.py`, `topic_map/`, `topic_test/` | the topic research |
| `webapp/`, `map_web/`, `Dockerfile`, `render.yaml` | web apps and deploy |
| `test_*.py` | offline unit tests |
| `archive/` | old experiments and data (git-ignored, kept only on your Mac) |

Every file starts with a header saying what it does, where it sits in the pipeline and its
main functions.

---

## 8. Main settings (environment variables)

| Setting | Default | Meaning |
|---|---|---|
| `TERM_KEEP` | 0.55 | Jev fit a term link needs |
| `TERM_ONE_WORD_KEEP` | 0.63 | … for an ordinary one-word anchor |
| `LINK_DENSITY` | 1.0 | link budget, links per 100 words |
| `MAX_LINKS_PER_NODE` | 2 | links per paragraph |
| `FIRST_MENTION_SLACK` | 0.20 | a later mention wins only if this much better |
| `TERM_BULLET_NUDGE` / `TERM_ADJACENT_NUDGE` | 0.10 / 0.10 | placement nudges |
| `TERM_INTRO_LINK` | 1 | move the best intro mention into the intro |
| `CROWD_SPAN` / `CROWD_MAX` | 100 / 6 | at most 6 links in ~100 words |
| `JEV_FALLBACK` | 1 | 0 = term links only |
| `FALLBACK_MIN` / `FALLBACK_SHARE` | 0.85 / 0.30 | fallback bar and budget share |
| `TOPIC_PIPELINE` | 0 | 1 = topic order |
| `TOPIC_INTRO_MIN` | 0.40 | fit an intro page needs to take a first mention |
| `JEV_MOCK` | 0 | 1 = offline fake Jev (free, meaningless) |
| `MAX_ANCHOR_WORDS` / `MAX_REWORD_WORDS` | 5 / 6 | MiniMax anchor limits |

The full list, with the measurements behind each value, is in the headers of
`term_linker.py`, `jev_linker.py` and `topic_engine.py`.

## Setup

```bash
pip3 install -r requirements.txt
printf 'TYPESAFE_API_KEY=...\nMINIMAX_API_KEY=...\n' > .env    # then put your real keys in .env
```
`.env` is git-ignored; never commit it or paste keys anywhere else.
