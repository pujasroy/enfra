# Map app: the topical map of any website

Enter any website and get its topical map: broad topics, the subtopics inside them, and every page
sorted into them. Open any page to see how much each topic is discussed in the whole page, each
section and each paragraph, and where the page's current internal links point.

## What's in this folder

| | |
|---|---|
| `server.py` | the server (FastAPI) |
| `web/` | the page: `index.html`, `app.js`, `style.css`, `d3.min.js`, and `netlify.toml` for Netlify |
| `topic_maps.py` | the map logic: read the site, MiniMax names the topics, Jev sorts the pages, page roles, placing new pages, scoring a page |
| `test_topic_maps.py` | offline tests: `python3 -m unittest` (from this folder) |

Code it shares with the interlinking app (Jev client, reading a site, parser, MiniMax client) is
in `../core/`. The interlinking app uses this folder's `topic_maps.py` too.

## Run it on your laptop

```bash
cd ~/Downloads/interlinking_engine && source .venv/bin/activate
pip install -r requirements.txt            # once (the list is in the top folder)
cd map_app
uvicorn server:app --port 8001
```
Open http://localhost:8001. Same `.env` keys (top folder) as the interlinking app.

- **Build a map:** enter a domain. The server reads the sitemap and up to
  `MAX_PAGES_TO_FETCH` page titles, MiniMax names the topics, and Jev sorts every page
  (up to `MAP_MAX_PAGES`, default 6000). That's a few minutes once per site. The map is
  saved in `MAPS_DIR` (default `maps/` in the top folder).
- **Score a page:** pick any page in the left list and press "Score this page". Jev rates
  every topic against the whole page, each section and each paragraph (up to a minute and a
  few cents), and the page's current internal links are placed on the map. Saved, so it's free
  to reopen.

## Deploy: Render (server) + Netlify (page)

1. **Render:** the **topic-maps** service in the top folder's `render.yaml`: Docker,
   `APP_DIR=map_app`, plus `TYPESAFE_API_KEY`, `MINIMAX_API_KEY` and `APP_PASSWORD`.
   Health check path: `/api/config`.
2. **Netlify:** the site is connected to the GitHub repo with **Base directory** `map_app/web`
   (no build command). `web/netlify.toml` forwards every `/api/...` call to
   `topic-maps.onrender.com`, so the API keys stay on Render. If `APP_PASSWORD` is set, the page
   asks for it.

On Render's free plan maps are files on a disk that's wiped when the server restarts or
redeploys - the page says so and offers to build the map again.
