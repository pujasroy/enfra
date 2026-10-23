"""
inventory.py - step 2: the pages a post may link to, as title + meta description only.
======================================================================================

WHERE IT SITS
  pipeline.py syncs it at the start of every refresh; jev_linker.py and
  term_linker.py read pages from it. Never full content, never an LLM summary.

HOW IT WORKS
  Stored once per site (inventory/<site>.json) and kept current by DELTA sync:
  fetch the light list (id, url, title, meta, modified) -> compare with what's stored
  -> added / changed / removed ids -> save, bumping a version only when something changed.
  jev_linker.py uses the delta so cached shortlists pick up new pages and drop removed ones.

  Meta description, first one found: Yoast -> a meta_description field -> the excerpt.

MAIN NAMES
  Inventory.for_site(base_url)    load (or start) a site's inventory
  .sync_from_wp(wp) -> SyncDelta  refresh it from WordPress (+ extra sitemaps)
  .get(id), .ids(), .changed_since(version), .removed_since(version)
  Page                            id, url, title, meta, type, ...
"""
from __future__ import annotations

import _paths  # noqa: F401  (finds the shared core/ folder)
import data_dir
import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from urllib.parse import urlparse

INVENTORY_DIR = os.environ.get("INVENTORY_DIR", data_dir.path("inventory"))


@dataclass
class Page:
    id: int
    url: str
    title: str
    meta: str = ""
    modified: str = ""
    # blog / resource / product / solution / use_case / integration / ... (page_types.py)
    page_type: str = "blog"
    # what the page covers, for Jev: "Sections: ... | Opens: ..." (sitemap_source.page_outline).
    # Not in the fingerprint: adding outlines must not mark every page as edited.
    outline: str = ""

    @property
    def fingerprint(self) -> str:
        return hashlib.sha1(f"{self.url}|{self.title}|{self.meta}".encode()).hexdigest()[:16]


@dataclass
class SyncDelta:
    added: List[int] = field(default_factory=list)
    changed: List[int] = field(default_factory=list)
    removed: List[int] = field(default_factory=list)

    @property
    def any(self) -> bool:
        return bool(self.added or self.changed or self.removed)

    def summary(self) -> str:
        return f"+{len(self.added)} new, ~{len(self.changed)} edited, -{len(self.removed)} removed"


def _clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = re.sub(r"&hellip;|\[&hellip;\]|\[…\]", "…", text)
    text = re.sub(r"&#8217;|&rsquo;", "'", text)
    text = re.sub(r"&amp;", "&", text)
    return re.sub(r"\s+", " ", text).strip()


def page_from_wp(post: Dict) -> Page:
    """Build a Page from one WordPress REST post object."""
    title = _clean((post.get("title") or {}).get("rendered", "") if isinstance(post.get("title"), dict)
                   else post.get("title", ""))
    meta = ""
    yoast = post.get("yoast_head_json") or {}
    if isinstance(yoast, dict):
        meta = _clean(yoast.get("description") or yoast.get("og_description") or "")
    if not meta:
        meta = _clean(post.get("meta_description") or "")
    if not meta:
        exc = post.get("excerpt")
        meta = _clean(exc.get("rendered", "") if isinstance(exc, dict) else (exc or ""))
    if meta.rstrip(".… ").lower() == title.lower():
        meta = ""
    import page_types
    url = post.get("link") or post.get("url", "")
    ptype = post.get("_page_type") or page_types.classify(url, post.get("_wp_type"), post.get("_sitemap"))
    return Page(id=int(post["id"]), url=url, title=title, meta=meta[:320],
                modified=str(post.get("modified") or ""), page_type=ptype,
                outline=re.sub(r"\s+", " ", post.get("_outline") or "").strip())


class Inventory:
    def __init__(self, site_key: str, path: Optional[str] = None):
        os.makedirs(INVENTORY_DIR, exist_ok=True)
        safe = re.sub(r"[^a-z0-9]+", "_", site_key.lower()).strip("_") or "site"
        self.path = path or os.path.join(INVENTORY_DIR, f"{safe}.json")
        self.version = 0
        self.synced_at = 0.0
        self.pages: Dict[int, Page] = {}
        # version at which each page was last added or edited
        self.page_version: Dict[int, int] = {}
        # removals by version, so a cache built at version v can drop them
        self.removed_log: Dict[int, List[int]] = {}
        self._load()

    @classmethod
    def for_site(cls, base_url: str) -> "Inventory":
        return cls(urlparse(base_url).netloc or base_url)

    # ------------------------------------------------------------- storage
    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as fh:
            data = json.load(fh)
        self.version = data.get("version", 0)
        self.synced_at = data.get("synced_at", 0.0)
        known = set(Page.__dataclass_fields__)
        self.pages = {int(k): Page(**{f: x for f, x in v.items() if f in known})
                      for k, v in data.get("pages", {}).items()}
        self.page_version = {int(k): v for k, v in data.get("page_version", {}).items()}
        self.removed_log = {int(k): v for k, v in data.get("removed_log", {}).items()}

    def save(self) -> None:
        data = {
            "version": self.version, "synced_at": self.synced_at,
            "pages": {str(k): vars(p) for k, p in self.pages.items()},
            "page_version": {str(k): v for k, v in self.page_version.items()},
            "removed_log": {str(k): v for k, v in self.removed_log.items()},
        }
        tmp = f"{self.path}.{os.getpid()}.{threading.get_ident()}.tmp"   # two runs may save at once
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        os.replace(tmp, self.path)

    # ---------------------------------------------------------------- sync
    def sync(self, fresh: List[Page]) -> SyncDelta:
        """Replace the stored inventory with `fresh`, recording what changed."""
        delta = SyncDelta()
        fresh_by_id = {p.id: p for p in fresh if p.title}
        for pid, page in fresh_by_id.items():
            old = self.pages.get(pid)
            if old is None:
                delta.added.append(pid)
            elif old.fingerprint != page.fingerprint:
                delta.changed.append(pid)
        delta.removed = [pid for pid in self.pages if pid not in fresh_by_id]

        if delta.any:
            self.version += 1
            for pid in delta.added + delta.changed:
                self.page_version[pid] = self.version
            for pid in delta.removed:
                self.page_version.pop(pid, None)
            if delta.removed:
                self.removed_log[self.version] = delta.removed
        self.pages = fresh_by_id
        self.synced_at = time.time()
        self.save()
        return delta

    def sync_from_wp(self, wp) -> SyncDelta:
        # junk pages (login, legal, archives, ...) never enter the inventory
        return self.sync([p for p in (page_from_wp(r) for r in wp.list_inventory()) if p.page_type != "junk"])

    # ------------------------------------------------------------- queries
    def changed_since(self, version: int) -> List[int]:
        """Pages added or edited after `version` (need a re-check)."""
        return [pid for pid, v in self.page_version.items() if v > version and pid in self.pages]

    def removed_since(self, version: int) -> List[int]:
        out: List[int] = []
        for v, ids in self.removed_log.items():
            if v > version:
                out.extend(ids)
        return out

    def ids(self, exclude: Optional[int] = None) -> List[int]:
        return [pid for pid in self.pages if pid != exclude]

    def get(self, pid: int) -> Optional[Page]:
        return self.pages.get(pid)
