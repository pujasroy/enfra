# Interlinking Engine

Adds internal links to a blog post the way a good editor would: short, natural anchors
pointing at the page that explains the term, without ever letting a language model
rewrite the post's HTML.

**Core idea:** the post is parsed into small pieces of text ("nodes"). Models only *propose*
edits as structured data ("link these words in node n7 to page 1234"). Plain code checks
every proposal, applies only the ones that pass to exactly those nodes, and checks the
result again before anything is written. Images, embeds, other paragraphs and external
links come out byte-identical.

**What a refresh is for:** when a new post of a cluster is published and the user refreshes an
older post, the older post should link the new one, and its hub. Wiring hubs and spokes
together is the core job (section 4). Phrase and intent matching per paragraph covers
everything outside the cluster. Only the post the user refreshes is ever edited.

Two models, two jobs:

| Model | Job | Why this model |
|---|---|---|
| **Jev** (TypeSafe) | *Decides*: which page a phrase or paragraph should link to | Cheap (~$0.042 per million input tokens), answers as probabilities and scores we can put thresholds on |
| **MiniMax** | *Writes*: anchor text for the few fallback links, and topic names for topic maps | Good at language; used as little as possible |

---

## 0. Folders

```
interlinking_engine/
├── core/               code both apps share (one copy - a fix here reaches both)
│     jev_client.py        the Jev client, its answer cache and cost counter
│     site_pages.py        reading a site: sitemap, a post's article, its internal links
│     parser.py, models.py, page_types.py, sitemap_source.py, llm_proposer_minimax.py,
│     data_dir.py          where caches and .env live (this top folder)
├── map_app/            APP 1 - the topical map on its own   (Render: topic-maps, + Netlify)
│     server.py            its server
│     web/                 its page: index.html, app.js, style.css, netlify.toml
│     topic_maps.py        the map logic (the interlinking app uses it too)
├── interlinking_app/   APP 2 - topical map + interlinking   (Render: interlinking)
│     server.py, static/   its server and page
│     pipeline.py ...      the linking engine (sections 1-4 below)
│     run_case.py ...      test tools, tests/, TESTING.md
├── Dockerfile, render.yaml, requirements.txt    one image; APP_DIR picks the app
└── .env, inventory/, maps/, runs/, *_cache.json  your keys and data (git-ignored)
```
Each app folder has its own README. Run scripts and tests from inside the app's folder
(`cd interlinking_app && python3 run_case.py ...`); every file there starts with `import _paths`,
which lets it find `core/` (and, for the interlinking app, `map_app/`).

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
    │    │      └─ topic order (topic_engine.py)            ┐ with the site's topic map
    │    ├─ C. cluster links (cluster_linker.py)  hub + spokes ┘ (TOPIC_PIPELINE=1)
    │    └─ B. fallback (Stages 1–3)        no phrase matched, but Jev is very sure
    │
 5 proposals ──────────── term links → INJECTION edits (anchor = the phrase, no LLM)
    │                     dead links → URL_REPLACE or REMOVE_LINK (no LLM)
    │                     fallback   → llm_proposer_minimax.py writes the anchor
    │                     cluster page no phrase names → MiniMax must link it there,
    │                                  rewording ≤6 words if needed (always reviewed)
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
   - anchor rules: no small word at either end ("across"), no filler alone; an anchor with a comma is
     linked only if Jev says the whole phrase is one name in that paragraph ("Frase for SEO, Marketing,
     and Tech" yes, "tracking, monitoring" no)
5. **The writer pointing at a page** wins first:
   - a paragraph quoting a page's **title word for word** ("The full walkthrough: how to make your website
     agent-ready") links exactly those words - titles of 4+ words, or any title right after a pointer phrase;
   - after a **pointer phrase** ("check out our guide on X", "read our post about X", "see also: X") the
     phrase needs a lower fit (−0.15) and that mention is used; with no phrase match there, the paragraph
     goes first in the fallback and MiniMax must link the reference.
6. **Placement nudges** (not bans) – a mention in a bullet counts 0.10 weaker; a link right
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

**Keeping the map current** (`topic_maps.place_pages`, runs at the start of every refresh):
pages published after the map was built are placed without a rebuild.
1. **Jev places** each new page the same way the build did: broad topic, then subtopic, with "none" allowed
2. only if **nothing fits**, MiniMax proposes a new subtopic (told the existing ones, so it doesn't duplicate)
3. **Jev re-checks** the older pages of that broad topic against the new subtopic, so they join it too

Over `TOPIC_PLACE_MAX` (300) new pages, the engine asks for a rebuild instead.

**Hub and spokes** (`cluster_linker.py`, `TOPIC_PIPELINE=1`): the post's subtopic(s) are its
cluster; the subtopic's intro page is the **hub**, the rest are **spokes**.
1. Jev rates each cluster page: "is it closely related to this article?" (one yes/no each)
2. a spoke post links its hub (fit ≥ 0.40) and up to 4 close spokes (fit ≥ 0.60);
   the hub post links up to 8 spokes. Pages the post already links count as done.
3. each missing one is linked on a phrase Jev already scored for it in the term step (a
   cluster page needs only 0.40 there); if no phrase names it, Jev picks the paragraph where it
   fits best and **MiniMax must link it there**, rewording up to 6 words if needed
   (GENERATED_INJECTION, always marked for human review). Crowding still applies.

**Topic order** (`TOPIC_PIPELINE=1`, post level only): after term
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
| Hub and spokes | being measured (`run_new_posts.py`) | off until measured |

The map is also a standalone web app (section 6).

---

## 5. Testing

A **test case** is a real published post with its internal links stripped; the editors'
original links are the answer key. Full guide: [interlinking_app/TESTING.md](interlinking_app/TESTING.md).

```bash
cd interlinking_app                                         # the keys come from ../.env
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
| `run_new_posts.py` | **the core test:** pretends the post's cluster pages were just published, refreshes the post, checks they get placed back in the map and linked |
| `topic_experiment.py`, `build_topic_map.py` | the original topic test and its viewer (`topic_map/`) |

---

## 6. Web apps and deploy

| App | Folder | Run locally | What it is |
|---|---|---|---|
| Topical map | `map_app/` | `cd map_app && uvicorn server:app --port 8001` | enter any site → its topical map; score any page |
| Topical map + interlinking | `interlinking_app/` | `cd interlinking_app && uvicorn server:app --port 8000` | paste a post's HTML + the site's domain → where it fits in the topical map → before / after, cluster links vs paragraph matches |

Deployed as **two separate Render services** (free plan, `render.yaml`, one `Dockerfile`; the
`APP_DIR` setting picks the folder):
- **topic-maps** (`APP_DIR=map_app`): the topical-map app on its own. Its page `map_app/web/` is
  also on **Netlify** (Base directory `map_app/web`), which forwards `/api/*` to this service
  (`map_app/web/netlify.toml`). Netlify needs no environment variables.
- **interlinking** (`APP_DIR=interlinking_app`): the topical map + interlinking app. Paid **Starter**
  instance (~$7/month) with a 1 GB disk at `/data` (~$0.25/month) and `ENGINE_DATA=/data`: it never
  sleeps and keeps every site's pages, maps and Jev / MiniMax answers on the disk, so a site is paid
  for once - for every user, across restarts and deploys.

The free **topic-maps** server sleeps after ~15 idle minutes and forgets saved maps and running
jobs when it restarts (sleep, redeploy). Both pages are built for that: requests are retried while it wakes
("Waking the server up…"), status checks ride out short drops ("Reconnecting…"), a job lost to
a restart says so and offers **Try again** with the same input, and an old map link explains
that the map needs building again. To stop one from sleeping, ping its `/api/config` every 10
minutes (e.g. a free UptimeRobot monitor); the free 750 hours a month cover one always-on service.

Keys live in `.env` locally (git-ignored) or in Render's environment settings – never in
the browser code: `TYPESAFE_API_KEY`, `MINIMAX_API_KEY`, optional `APP_PASSWORD` (sent as the
`X-App-Password` header).

---

## 7. Files

| File | Folder | Role |
|---|---|---|
| `pipeline.py` | interlinking_app | the whole refresh for one post (entry point) |
| `parser.py` | core | HTML → nodes |
| `models.py` | core | shared data shapes (`LinkableNode`, `LinkProposal`, `ValidatedEdit`, …) |
| `inventory.py` | interlinking_app | the site's pages, delta-synced |
| `wp_client.py` | interlinking_app | the only file that talks to WordPress |
| `sitemap_source.py` | core | pages from sitemaps (non-WordPress sites) |
| `site_pages.py` | core | reading a site: sitemaps, a post's article, its internal links |
| `page_types.py` | core | page type per URL |
| `site_settings.py` | interlinking_app | per-client switches |
| `site_anchors.py` | interlinking_app | the site's existing anchor → page links |
| `link_health.py` | interlinking_app | dead-link detection and fix |
| `jev_client.py` | core | the Jev client, answer cache, cost counter |
| `jev_linker.py` | interlinking_app | target selection with Jev (term route + fallback stages) |
| `term_linker.py` | interlinking_app | term index, matching, selection, placement nudges, crowding |
| `topic_engine.py` | interlinking_app | the map inside the engine: loading, placing new pages, topic order |
| `cluster_linker.py` | interlinking_app | hub-and-spoke links for the post's own cluster |
| `topic_maps.py` | map_app | build / score topical maps, page roles, place new pages (+ API routes) |
| `llm_proposer_minimax.py` | core | MiniMax anchors for fallback and cluster links |
| `validator.py` | interlinking_app | deterministic accept / reject |
| `patcher.py` | interlinking_app | apply edits to the tree |
| `render_report.py` | interlinking_app | before / after HTML report |
| `run_case.py`, `make_test_case.py`, `score_against_gold.py`, `replay_topics.py`, `run_new_posts.py` | interlinking_app | testing |
| `topic_experiment.py`, `build_topic_map.py`, `topic_map/`, `topic_test/` | interlinking_app | the topic research |
| `server.py` + `static/` / `web/` | each app | the two web apps |
| `Dockerfile`, `render.yaml`, `requirements.txt` | top | deploy |
| `test_*.py` | each app | offline unit tests (`python3 -m unittest` from that folder) |
| `archive/` | top | old experiments and data (git-ignored, kept only on your Mac) |

Every file starts with a header saying what it does, where it sits in the pipeline and its
main functions.

---

## 8. Main settings (environment variables)

| Setting | Default | Meaning |
|---|---|---|
| `TERM_KEEP` | 0.55 | Jev fit a term link needs |
| `TERM_ONE_WORD_KEEP` | 0.63 | … for an ordinary one-word anchor |
| `LINK_CEILING` | 2.0 | anti-spam ceiling only (links per 100 words); the quality bars decide how many links a post gets. `LINK_DENSITY` still works as the old name |
| `MAX_LINKS_PER_NODE` | 2 | links per paragraph |
| `FIRST_MENTION_SLACK` | 0.20 | a later mention wins only if this much better |
| `TERM_BULLET_NUDGE` / `TERM_ADJACENT_NUDGE` | 0.10 / 0.10 | placement nudges |
| `TERM_INTRO_LINK` | 1 | move the best intro mention into the intro |
| `TERM_TITLE_WORDS` | 4 | a page's title quoted word for word (this long, or after a pointer phrase) is linked as written, first |
| `TERM_CUE_DROP` / `FALLBACK_CUE_DROP` | 0.15 / 0.15 | after "check out our guide on X" / "the full walkthrough: X": a lower bar, and that mention wins |
| `CROWD_SPAN` / `CROWD_MAX` | 100 / 6 | at most 6 links in ~100 words |
| `JEV_FALLBACK` | 1 | 0 = term links only |
| `FALLBACK_MIN` / `FALLBACK_SHARE` | 0.85 / 0.30 | fallback bar and budget share |
| `TOPIC_PIPELINE` | 0 | 1 = topic order |
| `TOPIC_INTRO_MIN` | 0.40 | fit an intro page needs to take a first mention |
| `CLUSTER_LINKS` | 1 | hub-and-spoke links (with `TOPIC_PIPELINE=1`) |
| `CLUSTER_BROAD_MIN` | 0.60 | fit a same-broad-topic page (another subtopic) needs; every page of the post's own subtopic is aimed for regardless |
| `CLUSTER_WORDS_PER_LINK` | 50 | cap for huge clusters only: 1 cluster link per this many words of the post (min 3); cluster links don't count toward `LINK_CEILING` |
| `INBOUND` / `INBOUND_TOP` / `INBOUND_MIN` | 1 / 10 / 0.50 | part 3: older posts that should link to the new one - Jev scores every other post in the new post's subtopic against it; the top 10 scoring at least 0.50 are suggested, best first. Each gets the link through the normal pipeline (Jev picks the paragraph and words, MiniMax rewords when needed), its own links untouched (`interlinking_app/inbound.py`) |
| `INBOUND_COMMON_SHARE` | 0.30 | inbound anchors must name what sets the new post apart: a title word at least this share of the subtopic's titles have ("deepfake" in a deepfake cluster) doesn't count. Words that don't name it are reworded by MiniMax (2 tries, Jev checks each); if none works the older post is "not linked". Each run saves `inbound.json` |
| `NAMING_BROAD_SAMPLE` / `NAMING_SUB_SAMPLE` / `NAMING_PARALLEL` / `NAMING_DEADLINE` | 400 / 250 / 4 / 240 | building a map: MiniMax names the broad topics from a sample of titles, Jev sorts every page into them, then MiniMax names each broad topic's subtopics from its own titles (4 at a time) - no single answer is big enough to run out of room; a broad topic it can't name keeps one subtopic of its own name |
| `MAX_RUNS` | 2 | refreshes running at once on the server; more wait their turn and see their place in the queue (each run's log shows only its own lines) |
| `KEEP_EDITOR_LINKS` | 1 | web app: the editor's internal links stay (before and after), never repaired or linked twice; 0 = the old test mode (removed first) |
| `EDITOR_REVIEW` | 1 | Jev re-checks every editor link; it moves to another page only when that page fits the editor's words clearly better |
| `EDITOR_SWAP_MIN` / `EDITOR_SWAP_MARGIN` | 0.75 / 0.20 | how sure, and how much better than the editor's page, the new page must be (Jev's Choice must pick it too); always marked for review |
| `ANCHOR_CHECK` | 1 | Jev picks how many words each anchor covers (the matched words, or up to `ANCHOR_SHIFT`=3 words wider / narrower, same sentence) |
| `REWORD_CHECK` / `REWORD_KEEP` | 1 / 0.60 | Jev checks every MiniMax rewording (names the page, sentence still reads right) and drops it below this score |
| `ABOUT_CHECK` / `ABOUT_KEEP` | 1 / 0.50 | before MiniMax is asked to link a page in a paragraph, Jev checks the paragraph really discusses the page's subject (not just a related topic); below this it isn't asked - forcing those made MiniMax change what sentences say. Paragraphs where the writer points to a page ("check out our guide on X") skip it |
| `MINIMAX_MAX_OUTPUT_TOKENS` | 16000 | MiniMax's output budget per request (its thinking counts). MiniMax suggests, never forced: it links a page only if the paragraph discusses it, on 1-5 existing words or a rewritten phrase (up to 5 words added) whose 2-5 word part is the link |
| `MINIMAX_PARALLEL` | 4 | MiniMax requests at once - one paragraph each (`MINIMAX_PARAGRAPHS_PER_REQUEST`, default 1); a failure only costs that paragraph |
| `MINIMAX_TIMEOUT` | 300 | seconds without any streamed data before a request counts as stalled |
| `MINIMAX_PROMPT` | slim | `slim`: MiniMax only adds links (INJECTION / GENERATED_INJECTION) on Jev's page; `full`: the old six-operation prompt |
| `CLUSTER_PHRASE_DIRECT` | 0.60 | Jev picks the words for each cluster page in its paragraph; at this fit they are linked as they are (no MiniMax) |
| `CLUSTER_RETRY` | 1 | a cluster page MiniMax didn't link gets two quick rounds: the same words with the reason it failed, then Jev's runner-up paragraph (`MINIMAX_RETRY_DEADLINE`=60s, one try each) |
| `CLUSTER_RELATED_LINE` / `CLUSTER_RELATED_MIN` / `CLUSTER_RELATED_MAX` | 1 / 0.80 / 3 | the safety net: a cluster page at least this related that is still unlinked gets a "Related: <link>" line after its paragraph (always reviewed) - one page per line, the best Jev fit for that paragraph; at most 3 lines per post |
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
