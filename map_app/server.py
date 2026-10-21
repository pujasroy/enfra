"""
map_app/server.py - the topical-map app on its own (FastAPI).
==============================================================

WHAT IT DOES
  Enter any website -> its topical map (broad topics -> subtopics -> pages). Open any page of
  it -> how much each topic is discussed in the whole page, each section and each paragraph.
  The map logic is topic_maps.py (this folder); the page is web/ (also hosted on Netlify,
  which forwards /api/* to this server - web/netlify.toml).

Run locally (from this folder, with the keys in ../.env):
    cd map_app && uvicorn server:app --port 8001     # then open http://localhost:8001

ENVIRONMENT (on the server - never in the browser)
  TYPESAFE_API_KEY    Jev (required)
  MINIMAX_API_KEY     MiniMax names the topics (required)
  APP_PASSWORD        optional; testers send it as the X-App-Password header
  MAPS_DIR            where maps are saved (default <data folder>/maps)
  MAX_PAGES_TO_FETCH  titles + metas fetched per site (default 1500)
  MAP_PARALLEL / PAGE_PARALLEL  map builds / page scores at once (default 3 / 3)
  DEMO_MOCK=1         offline demo: fake Jev, made-up topics (free)

MAIN NAMES
  app            the FastAPI app: /api/config, /api/maps/... (topic_maps.make_router), and web/
  check(pw)      the password check every API route runs
"""
from __future__ import annotations

import os
import sys
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _paths  # noqa: E402,F401  (finds core/)
import data_dir  # noqa: E402

data_dir.load_env()
if os.environ.get("DEMO_MOCK") == "1":
    os.environ["JEV_MOCK"] = "1"

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

import topic_maps  # noqa: E402
from site_pages import detect_page, find_sitemaps  # noqa: E402

APP_PASSWORD = os.environ.get("APP_PASSWORD", "")
WEB = os.path.join(HERE, "web")

app = FastAPI(title="Topic maps")


def check(pw: Optional[str]) -> None:
    if APP_PASSWORD and pw != APP_PASSWORD:
        raise HTTPException(401, "Wrong or missing password.")


app.include_router(topic_maps.make_router(check, find_sitemaps, detect_page))


@app.get("/api/config")
def config():
    return {"needs_password": bool(APP_PASSWORD), "mock": os.environ.get("DEMO_MOCK") == "1"}


# the map page itself, at the root (index.html, app.js, style.css, d3)
app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
