"""
webapp/map_server.py - the topic-map app on its own: enter any website, get its topical
map, score any of its pages. No paste-HTML screen, no link refresh.

Run locally (from the repo root):
    uvicorn webapp.map_server:app --port 8001
    open http://localhost:8001

Environment: the same as webapp/server.py (TYPESAFE_API_KEY, MINIMAX_API_KEY, APP_PASSWORD,
MAPS_DIR, MAX_PAGES_TO_FETCH, MAP_MAX_PAGES, DEMO_MOCK).
"""
from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from webapp import server          # shared: .env loading, article finder, sitemap finder, password check
import topic_maps                  # noqa: E402  (importable once server has set up the path)

app = FastAPI(title="Topic maps")
app.include_router(topic_maps.make_router(server._check, server.find_sitemaps, server.detect_page))


@app.get("/api/config")
def config():
    return {"needs_password": bool(server.APP_PASSWORD), "mock": os.environ.get("DEMO_MOCK") == "1"}


# the map page itself, at the root (index.html, app.js, style.css, d3)
app.mount("/", StaticFiles(directory=os.path.join(server.ROOT, "map_web"), html=True), name="map_web")
