"""
site_settings.py - per-client switches (optional; everyone starts on the defaults).
===================================================================================

WHERE IT SITS
  pipeline.py loads them at the start of a refresh; jev_linker.py applies them.

FILE: inventory/<site>_settings.json
  {
    "link_types":     {"product": false, "company": true},  # switch page types on / off
    "commercial_max": 3,             # optional cap on product / solution / use-case /
                                     # integration / comparison / home links per post
    "exclude_urls":   ["/pricing/"], # regexes - never link these
    "extra_sitemaps": ["https://www.acme.com/sitemap.xml"]  # pages outside WordPress
  }

Test overrides (environment): LINK_TYPES_OFF=company,product  COMMERCIAL_MAX=1

MAIN NAMES
  load(site_key) -> SiteSettings     save(site_key, settings)
"""
from __future__ import annotations

import _paths  # noqa: F401  (finds the shared core/ folder)
import data_dir
import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import page_types

INVENTORY_DIR = os.environ.get("INVENTORY_DIR", data_dir.path("inventory"))


@dataclass
class SiteSettings:
    link_types: Dict[str, bool] = field(default_factory=dict)
    commercial_max: Optional[int] = None     # None = no cap (default); every page competes on merit
    exclude_urls: List[str] = field(default_factory=list)
    extra_sitemaps: List[str] = field(default_factory=list)

    def __post_init__(self):
        self._rx = [re.compile(p, re.I) for p in self.exclude_urls]

    def type_on(self, page_type: str) -> bool:
        t = page_type or "blog"
        if t == "junk":
            return False                       # never, whatever the settings say
        return self.link_types.get(t, t not in page_types.OFF_BY_DEFAULT)

    def allowed(self, page) -> bool:
        """May `page` (inventory.Page) be a link target at all?"""
        return self.type_on(getattr(page, "page_type", "blog")) and not any(r.search(page.url) for r in self._rx)

    @staticmethod
    def commercial(page) -> bool:
        return getattr(page, "page_type", "blog") in page_types.COMMERCIAL


def _path(site_key: str) -> str:
    safe = re.sub(r"[^a-z0-9]+", "_", site_key.lower()).strip("_") or "site"
    return os.path.join(INVENTORY_DIR, f"{safe}_settings.json")


def load(site_key: str) -> SiteSettings:
    data = {}
    p = _path(site_key)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
    s = SiteSettings(link_types=dict(data.get("link_types", {})),
                     commercial_max=(int(data["commercial_max"]) if data.get("commercial_max") is not None else None),
                     exclude_urls=list(data.get("exclude_urls", [])),
                     extra_sitemaps=list(data.get("extra_sitemaps", [])))
    for t in filter(None, os.environ.get("LINK_TYPES_OFF", "").split(",")):
        s.link_types[t.strip()] = False
    if os.environ.get("COMMERCIAL_MAX"):
        s.commercial_max = int(os.environ["COMMERCIAL_MAX"])
    return s


def save(site_key: str, settings: SiteSettings) -> str:
    os.makedirs(INVENTORY_DIR, exist_ok=True)
    p = _path(site_key)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump({"link_types": settings.link_types, "commercial_max": settings.commercial_max,
                   "exclude_urls": settings.exclude_urls, "extra_sitemaps": settings.extra_sitemaps}, fh, indent=1)
    return p
