# Internal link refresh: web app

Paste any blog post's HTML. The app finds the article (it ignores navigation,
sidebars, footers and CTA buttons), removes its current internal links, shows
that as **Before**, runs the full engine, and shows the refreshed post as
**After** with every new link highlighted. Nothing is ever written to the site.

## Run it on your laptop

```bash
cd ~/Downloads/interlinking_engine && source .venv/bin/activate
pip install -r webapp/requirements.txt
uvicorn webapp.server:app --port 8000
```
Open http://localhost:8000. The keys come from your `.env` (TYPESAFE_API_KEY, MINIMAX_API_KEY).
Free offline demo with simulated picks: `DEMO_MOCK=1 uvicorn webapp.server:app --port 8000`.

## Deploy it (Render)

1. Push the repo to GitHub (the API keys are not in the repo; `.env` is ignored).
2. On render.com: **New → Blueprint**, pick the repo. It reads `render.yaml` and builds the `Dockerfile`.
3. In the service's **Environment** settings, set:
   - `TYPESAFE_API_KEY`: your Jev key
   - `MINIMAX_API_KEY`: your MiniMax key
   - `APP_PASSWORD`: any password; give it to the people testing (recommended, so strangers can't spend your credits)
4. Open the URL Render gives you.

Any host that runs a Docker container works the same way (Railway, Fly.io, a VM):
build the `Dockerfile`, set the three environment variables, expose the port.

## What testers should know

- **Paste the whole page source** (View Page Source → select all → copy). If the HTML has no
  canonical link, also paste the page's URL.
- **The first run on a new site is slow.** The app reads the sitemap and fetches every page's title and
  description once (up to `MAX_PAGES_TO_FETCH`, 1,500 by default). Later runs on the same site reuse it.
- **Cost:** Jev bills input tokens only; a typical post costs a few cents. The cost is shown after each run.
- **Reworded links** (where the wording was changed to fit the link) are marked "reworded, review".
- One refresh runs at a time; a second request waits for the first to finish.
- On Render's free plan the server sleeps when idle and forgets its caches on restart, so the next
  run on a site is slow again. The starter plan keeps it awake.

## Topic maps (any site)

A separate app: enter any website, get its topical map, score any of its pages. No HTML
pasting. It runs as its own server, `webapp/map_server.py`, and its page is `map_web/`.

Run it on your laptop:
```bash
cd ~/Downloads/interlinking_engine && source .venv/bin/activate
uvicorn webapp.map_server:app --port 8001
```
Open http://localhost:8001. Same `.env` keys as the link refresh.

- **Build a map:** enter a domain. The server reads the sitemap and up to
  `MAX_PAGES_TO_FETCH` page titles, MiniMax names the topics, and Jev sorts every page
  (up to `MAP_MAX_PAGES`, default 6000). That's a few minutes once per site. The map is
  saved in `MAPS_DIR` (default `webapp/maps/`).
- **Score a page:** pick any page in the left list and press "Score this page". Jev rates
  every topic against the whole page, each section and each paragraph (up to a minute and a
  few cents), and the page's current internal links are placed on the map. Saved, so it's free
  to reopen.

### Deploy: Render (server) + Netlify (page)

1. Push the repo to GitHub. On render.com: **New → Blueprint**, pick the repo. `render.yaml` creates
   the **topic-maps** service (and the link-refresh one; delete that one if you don't need it).
   In topic-maps' **Environment**, set `TYPESAFE_API_KEY`, `MINIMAX_API_KEY` and `APP_PASSWORD`.
2. In `map_web/netlify.toml`, replace `YOUR-RENDER-SERVICE.onrender.com` with the topic-maps
   service's address (e.g. `topic-maps.onrender.com`).
3. On netlify.com: **Add new site → Deploy manually**, and drag the `map_web` folder in.
   Or connect the GitHub repo and set **Base directory** to `map_web` (no build command).
4. Open the Netlify address. Every `/api/...` call is forwarded to Render, so the API keys
   stay on Render. If `APP_PASSWORD` is set, the page asks for it.

Maps are files on the server's disk. `render.yaml` gives topic-maps a 1 GB persistent disk
(paid plans). Without one, maps are lost on every restart or deploy.
