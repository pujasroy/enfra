# Interlinking app: topical map + interlinking

Paste a post's HTML and the domain of the site it's published on (a draft that isn't
published yet works too). The app finds the article (it ignores navigation, sidebars,
footers and CTA buttons), removes its current internal links, and shows two parts:

1. **Where the post fits:** the site's topical map now, and the map with the post placed in
   it (zoomed on its broad topic; a new subtopic is drawn dashed). Below it, the post's
   cluster: every other page of its subtopic, linked or not, and why.
2. **Before and after:** the post with no internal links, and refreshed. Blue links are
   **cluster links** (the post's own hub and spokes; MiniMax rewords up to 6 words where no
   words fit), green links are **paragraph matches** (any other page a paragraph names or is
   about). Lists under the panes give every link and how it was made.

The site's topical map is built once per site on the first run (a few minutes, ~$0.05 per
1,000 pages) and reused after that. Nothing is ever written to the site.

## Run it on your laptop

```bash
cd ~/Downloads/interlinking_engine && source .venv/bin/activate
pip install -r requirements.txt            # once (the list is in the top folder)
cd interlinking_app
uvicorn server:app --port 8000
```
Open http://localhost:8000. The keys come from the `.env` in the top folder (TYPESAFE_API_KEY,
MINIMAX_API_KEY). Free offline demo with simulated picks: `DEMO_MOCK=1 uvicorn server:app --port 8000`.

## What's in this folder

| | |
|---|---|
| `server.py`, `static/` | the web app (its server, and its page: HTML, JS, CSS) |
| `pipeline.py` and the files it calls | the linking engine - see the top folder's README |
| `cluster_linker.py`, `topic_engine.py` | hub-and-spoke links, and the topical map inside the engine |
| `run_case.py`, `run_new_posts.py`, `make_test_case.py`, `score_against_gold.py`, `replay_topics.py` | testing tools ([TESTING.md](TESTING.md)); run them from this folder |
| `tests/` | the test cases |
| `test_*.py` | offline unit tests: `python3 -m unittest` (from this folder) |

The map logic it uses lives in `../map_app/topic_maps.py`; code both apps share lives in `../core/`.

## Deploy it (Render)

The **interlinking** service in the top folder's `render.yaml`: Docker, **Starter** instance,
a 1 GB disk mounted at `/data`, and the environment `APP_DIR=interlinking_app`, `ENGINE_DATA=/data`,
`TYPESAFE_API_KEY`, `MINIMAX_API_KEY` and (recommended, so strangers can't spend your credits)
`APP_PASSWORD`. Health check path: `/api/config`.

Everything the app learns goes on the disk (`ENGINE_DATA`, see `../core/data_dir.py`): each site's
page list and titles, its topical map, every Jev and MiniMax answer, and every run. A second refresh
on a site reuses all of it - only a newly published post is placed into the map (and a new subtopic
made if nothing fits) - and that holds for every user, across restarts and deploys.

## What testers should know

- **Paste the whole page source** (View Page Source → select all → copy) and enter the site's
  domain. A draft with no address on the site gets one made from its title.
- **The first run on a new site is slow.** The app reads the sitemap, fetches every page's title and
  description once (up to `MAX_PAGES_TO_FETCH`, 1,500 by default) and builds the site's topical map.
  Later runs on the same site reuse both.
- **Cost:** Jev bills input tokens only; a typical post costs a few cents. The cost is shown after each run.
- **Reworded links** (where the wording was changed to fit the link) are marked "reworded, review".
- One refresh runs at a time; a second request waits for the first to finish.
- During a deploy the server is down for under a minute; a refresh running then is lost (the page
  says so and offers **Try again** - the work already done is on the disk, so the retry is cheap).
