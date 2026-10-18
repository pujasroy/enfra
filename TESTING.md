# Testing the interlinking engine on real posts

A **test case** is any published post with its internal links stripped out.
The links the editor originally placed are the answer key; we refresh the
stripped post and score how close we get.

## Run a case (one command, no server)

```bash
set -a; source .env; set +a          # TYPESAFE_API_KEY, MINIMAX_API_KEY
python3 run_case.py tests/zapier-ai-orchestration --label v3
open tests/zapier-ai-orchestration/report_v3.html
```
Prints Jev cost, the edits, and the score. Compare runs:
```bash
python3 run_case.py tests/zapier-ai-orchestration --compare v3 v4
```
Free offline check of the plumbing: `JEV_MOCK=1 python3 run_case.py ...`
(Jev is faked; MiniMax still runs for fallback paragraphs unless `JEV_FALLBACK=0`).

## Test across many sites at once

`tests/sites.json` lists sites (sitemap + filters). `discover-all` samples ~30 posts per
site, keeps the 2 with the most internal links as test cases, and fetches real titles +
meta descriptions for every page (cached in `tests/_page_meta_cache.json`). Needs normal
internet - run it in your own terminal. First run takes a while (thousands of pages).

```bash
python3 make_test_case.py discover-all tests/sites.json            # build the cases
python3 make_test_case.py discover-all --only backlinko --no-enrich  # one site, slug titles, fast
python3 run_case.py --all tests --label v4                          # run every case + summary
```
The summary prints recall / precision / placement / density / Jev cost per case, a
weighted total, and the miss reasons pooled across all sites - that's where to look for
what fails generally rather than on one post. Saved as `tests/summary_<label>.csv`.

Add a site: append `{"name", "sitemap" (string or list), "path_prefix", "exclude" (regex on
the URL path), "selector" (CSS for the article body, if `<article>` isn't it), "enrich"}`.

## Make a new test page

| From | Command |
|---|---|
| A post in a WordPress seed file | `python3 make_test_case.py from-seed --seed wp_seed_data.json --post 12 --name enfra-12` |
| Any live article + its sitemap | `python3 make_test_case.py from-url --url https://site.com/blog/post/ --sitemap https://site.com/sitemap.xml --name site-post --path-prefix /blog/` |
| Real titles + meta descriptions for every page (slow, cached, resumable) | `python3 make_test_case.py enrich tests/site-post` |

`from-url` guesses page titles from URL slugs; `enrich` replaces them with the
real `<title>` and meta description (what a WordPress site gives us for free).
After enriching, delete `inventory/<case-name>_testcase.json` so the next run re-reads them.

## Reading the score

| Metric | Meaning |
|---|---|
| page recall | the editor's target pages we also linked somewhere |
| page precision | our linked pages that the editor also linked (a floor - other links can be fine) |
| placement | same page **and** same paragraph |
| anchor match | for placement hits, exact / overlapping anchor words |
| density | links per 100 words, ours vs theirs |

`report_<label>_score.csv` lists every real link (HIT / MISS + why) and every extra link we added.
Miss reasons point at the knob to turn:

| Reason | Knob |
|---|---|
| term - real page scored below the bar | `TERM_KEEP` (default 0.70) |
| term - found, real page not among its candidates | `TERM_MAX_CANDIDATES`, better titles (`enrich`) |
| term - passed but lost to budget / another page | `LINK_DENSITY`, `MAX_LINKS_PER_NODE` |
| no term match | the anchor isn't in any page's title/slug - site anchors help on real sites |
| heading | `JEV_LINK_HEADINGS=1` |
| fallback - ... | `JEV_FALLBACK`, `FALLBACK_MIN`, `FALLBACK_SHARE` |

## How linking works now

1. **Term-first** (`term_linker.py`): terms from page titles/slugs and the site's own
   existing anchors (`site_anchors.py`) are matched verbatim in each paragraph; Jev judges
   term -> page (one call per paragraph); the best links across the post are kept within a
   budget (`LINK_DENSITY` links per 100 words), each page once, first mention preferred,
   up to `MAX_LINKS_PER_NODE` per paragraph. These are deterministic INJECTION edits.
2. **Fallback** (`jev_linker.py` Stages 1-3 + MiniMax): paragraphs no term covered, only when
   Jev is very sure (`FALLBACK_MIN`), capped at `FALLBACK_SHARE` of the budget. MiniMax writes
   the anchor (1-4 word noun phrase rules; anchors over `MAX_ANCHOR_WORDS` are rejected).
3. Dead links: repaired from Jev's pick or removed (only on a real 404/410).
