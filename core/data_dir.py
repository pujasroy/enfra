"""
data_dir.py - where the engine keeps its data, and loading the API keys from .env.
===================================================================================

WHERE IT SITS
  core/ (shared by both apps). Every module that reads or writes a cache or a saved file
  builds its path from DATA, so all of that lives in ONE place: the top folder of the repo
  (interlinking_engine/), whichever app or tool is running.

WHAT LIVES IN DATA (all git-ignored)
  .env                        your API keys (TYPESAFE_API_KEY, MINIMAX_API_KEY, ...)
  inventory/                  each site's pages, page titles + metas, site anchors, settings
  maps/                       topical maps (topic_maps.py)
  runs/                       every web-app refresh, saved as a test case
  jev_answer_cache.json       every Jev answer (a repeated question costs nothing)
  jev_stage1_cache.json       section shortlists
  llm_proposal_cache.json     MiniMax anchors

  ENGINE_DATA=/some/folder moves all of it (the tests point it at a temporary folder).

MAIN NAMES
  DATA                 the data folder
  path(*parts)         a path inside it
  load_env()           read DATA/.env into the environment (never overrides what's already set)
"""
import os

CORE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("ENGINE_DATA") or os.path.dirname(CORE)


def path(*parts: str) -> str:
    return os.path.join(DATA, *parts)


def load_env(file: str = "") -> None:
    file = file or path(".env")
    if not os.path.exists(file):
        return
    for line in open(file, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
