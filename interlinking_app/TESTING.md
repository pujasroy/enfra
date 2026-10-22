# Testing the interlinking engine on real posts

A **test case** is any published post with its internal links stripped out.
The links the editor originally placed are the answer key; we refresh the
stripped post and score how close we get.

**Run every command below from this folder** (`cd ~/Downloads/interlinking_engine/interlinking_app`).
The API keys are read from the `.env` in the top folder; caches and `inventory/` live there too.

## Run a case (one command, no server)

```bash
cd ~/Downloads/interlinking_engine/interlinking_app      # keys come from ../.env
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
| A post in a WordPress seed file | `python3 make_test_case.py from-seed --seed <seed.json> --post 12 --name enfra-12` |
| Any live article + its sitemap | `python3 make_test_case.py from-url --url https://site.com/blog/post/ --sitemap https://site.com/sitemap.xml --name site-post --path-prefix /blog/` |
| Real titles + meta descriptions for every page (slow, cached, resumable) | `python3 make_test_case.py enrich tests/site-post` |

`from-url` guesses page titles from URL slugs; `enrich` replaces them with the
real `<title>` and meta description (what a WordPress site gives us for free).
After enriching, delete `../inventory/<case-name>_testcase.json` so the next run re-reads them.

## Tune settings without spending anything

Every run saves each term Jev judged and its scores. `--sweep` replays the
link selection at several thresholds from those saved scores - no API calls:
```bash
python3 run_case.py --sweep v4        # pooled across every case that has a report_v4.json
```
Pick the `TERM_KEEP` / `LINK_CEILING` row with the recall / precision balance you
want, then set it in `.env` (e.g. `TERM_KEEP=0.55`). Each setting is shown with the
crowding rule off and on; "crowded spots" counts linked paragraphs that break the
rule - ours, and the editors' real links measured the same way.

## True precision

"Extra" links (pages the editor never linked) count against precision even when
they're good links. The first time a run is scored, `report_<label>_labels.csv`
lists those extra links - put `good` or `bad` in the `label` column and score
again; the output adds a **true precision** line.
```bash
python3 score_against_gold.py --case tests/zapier-ai-orchestration tests/zapier-ai-orchestration/report_v4.json
```

## A site that blocks downloads, or a single saved post

Save the post's page (browser: File > Save Page As > "HTML only") and the site's
sitemap, then:
```bash
python3 make_test_case.py from-url --url https://www.frase.io/blog/<post>/ \
    --html ~/Downloads/post.html --sitemap ~/Downloads/sitemap.xml \
    --path-prefix /blog/ --name frase-<post>
python3 make_test_case.py enrich tests/frase-<post>     # optional: real titles + metas
```
The article body is found automatically (WordPress, Webflow `.w-richtext`, Ghost,
HubSpot...); pass `--selector ".your-class"` if it picks the wrong block.

## Hub and spokes: does a newly published page get wired in? (the core test)

```bash
python3 topic_engine.py import-test-maps     # once, if the test maps aren't there yet
python3 run_new_posts.py                     # every case (a normal run's cost per case)
```
For each case it takes the editors' links into the post's own subtopic(s), removes those
pages from a copy of the map (as if just published), refreshes the post, and prints per page:
placed back in the cluster? linked? in the editor's paragraph? Saved in
`tests/summary_newpost.csv`; label extra links in `report_newpost_labels.csv` as usual.

## Topic order vs. today

```bash
python3 topic_engine.py import-test-maps     # once: the topic test's maps -> the engine
python3 replay_topics.py                     # free: replays saved runs both ways
python3 run_case.py --all tests --label base
TOPIC_PIPELINE=1 python3 run_case.py --all tests --label topics
```
Then label the new extra links in each `report_topics_labels.csv` and score again for
true precision.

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
| term - real page scored below the bar | `TERM_KEEP` (default 0.55 - check with `--sweep`) |
| term - found, real page not among its candidates | `TERM_MAX_CANDIDATES` (default 12), better titles (`enrich`) |
| term - passed but lost to the ceiling / another page | `LINK_CEILING`, `MAX_LINKS_PER_NODE` |
| no term match | the anchor isn't in any page's title/slug - site anchors help on real sites |
| heading | `JEV_LINK_HEADINGS=1` |
| fallback - ... | `JEV_FALLBACK`, `FALLBACK_MIN`, `FALLBACK_SHARE` |

## External links are never touched

Links to other websites, same-page `#section` anchors, `mailto:` and `tel:` links
come through every run exactly as they were. Enforced three times in `pipeline.py`:
dead-link repair only handles internal links; any edit aimed at a non-internal link
is rejected; and before anything is written, every such link is compared before vs
after (same URL, same text, same count) - one difference aborts the write.
Test pages are built the same way: only links to the site's own pages are removed
for the answer key.

## How linking works now

1. **Term-first** (`term_linker.py`): terms from page titles/slugs and the site's own
   existing anchors (`site_anchors.py`) are matched verbatim in each paragraph - also in
   another order or form ("automated workflows" finds "workflow automation", `TERM_VARIANTS`);
   anchors extend to their head noun ("RPA" -> "RPA tools", `ANCHOR_HEAD_NOUNS`); Jev judges
   term -> page (one call per paragraph); the best links across the post are kept within a
   anti-spam ceiling only (`LINK_CEILING`, 2 links per 100 words) - the quality bars decide the count - each page once, first mention preferred,
   up to `MAX_LINKS_PER_NODE` per paragraph. These are deterministic INJECTION edits.
   **Crowding:** a link never lands where the text is already piled up - counting the
   links already there (external, CTA, citations) too: at most 6 links in any ~100-word
   stretch (`CROWD_SPAN` / `CROWD_MAX`), at most `MAX_LINKS_PER_NODE` (2) per paragraph. A link
   whose spot is full moves to that page's next mention, or gives way to the next-best link.
   Short list items (<= 12 words) only get their own limit. `CROWD=0` turns it off. A calmer
   page: `CROWD_SPAN=150 CROWD_MAX=4 CROWD_WORDS_PER_LINK=20` (costs ~9 pts recall).
   **Anchor rules** (from labelling 62 extra links): never a comma inside or a small word at
   the end ("AI visibility across"), never filler alone ("both"), and an ordinary one-word
   anchor ("refresh", "Track") needs a surer Jev fit (`TERM_ONE_WORD_KEEP`, 0.63);
   acronyms and names (CRM, OAuth, GEO) don't. Jev's question for a term
   (`TERM_QUESTION=destination`) accepts the page that explains it **or** the site's own
   page for exactly that thing - a feature, integration or how-to ("Zoho Projects" ->
   the Zoho Projects integration post). `TERM_QUESTION=explainer` = explainer pages only. Old URLs of the post itself (same title,
   e.g. a redirected slug) are never link targets.
2. **Fallback** (`jev_linker.py` Stages 1-3 + MiniMax): paragraphs no term covered, only when
   Jev is very sure (`FALLBACK_MIN`), capped at `FALLBACK_SHARE` of the budget. MiniMax writes
   the anchor (1-4 word noun phrase rules; anchors over `MAX_ANCHOR_WORDS` are rejected).
   When the paragraph only talks about the page's topic in loose words, MiniMax may
   **reword** a short phrase (at most `MAX_REWORD_WORDS`, 6) into an anchor that names it
   ("pages losing traction" -> "decaying content pages"). Reworded links are always
   marked NEEDS HUMAN REVIEW and the post is never auto-published with one.
3. Dead links: repaired from Jev's pick or removed (only on a real 404/410).

## Any client site: page types and settings

Interlinking is a feature for every Enfra client, so nothing here is set up by
hand per site.

**What can be linked.** The inventory is the whole site, not just the blog:
- WordPress: every public content type (posts, pages, custom types such as use
  cases, solutions, integrations, docs) - found via `/wp-json/wp/v2/types`.
- Pages outside WordPress (a marketing site on Webflow, a help centre): add the
  sitemap to the client's `extra_sitemaps` setting. Title + meta are fetched once
  per URL (`inventory/<site>_page_meta.json`); new URLs only on later syncs.
- Every page gets a type from its WordPress type, the sitemap it's listed in, or
  its URL (`page_types.py`): blog, resource, docs, glossary, template, page,
  product, solution, use_case, integration, comparison, landing, company, junk.
  Anything under the blog stays a blog post ("/blog/zoho-projects-integration/").
- Junk is never in the inventory: login, legal, careers, thank-you pages, tag /
  category / author archives, pagination, search, listing pages like "/blog/".
- Jev is told what each non-blog page is ("integration page", "solution page"), so
  it can send "Zoho Projects" to the integration page. Blog posts are sent exactly
  as before, so a blog-only site keeps its cached Jev answers.

**Defaults, per client override** (`inventory/<site>_settings.json`, see `site_settings.py`):
- every page competes on the same terms - Jev's fit, the anti-spam ceiling, crowding,
  one link per page - whatever its type. No quota: a page published to be
  linked to must not lose to one. (`commercial_max` caps product / solution /
  use-case / integration / comparison / home links, but only if a client sets it.)
- company pages (about, contact, team) are off; everything else is on
- `link_types` switches types on/off, `exclude_urls` blocks URLs (regex),
  `extra_sitemaps` adds pages outside WordPress
- for a quick test: `LINK_TYPES_OFF=company COMMERCIAL_MAX=2 python3 run_case.py ...  (both optional)`

**Sites spread over several hosts** (HubSpot: posts on blog.hubspot.com, products
on www.hubspot.com). New links may go to any inventory page on the client's hosts;
links already in the post that point to another host stay locked, exactly like
external links. The safety check allows only the links we added and still aborts
if any existing external link changed. Test builder: `--also-host www.hubspot.com`.

**Language versions.** A post only links into its own language version of the
site: pages under "/de/", "/pt-br/", "/latam/", "/en-ca/" ... are never targets for
an English post (and vice versa) - also on multilingual WordPress sites.

**Test cases use the whole site too.** Give `from-url` / `discover` the site's
ROOT sitemap; `--path-prefix` (e.g. `/blog/`) now only picks which pages may be
test posts. The answer key then includes the editor's links to feature, use-case
and solution pages - before, those were misses we could never find. `--blog-only`
gives the old behaviour. Cases built before this change are blog-only: widen
them with `add-sitemap` (only new pages are fetched). CTA buttons, heading links
and one-line button blocks never go in the answer key - the engine doesn't link
there - so they stay in the post as they were.

