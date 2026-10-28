"""
site_pages.py - reading a website: its sitemap, a post's article body, and the post's internal links.
=====================================================================================================

WHERE IT SITS
  core/ (shared). Both apps start here:
    map app           which pages a site has (site_inventory), the article of a page it scores
                      (detect_page), and where that page's current links sit (locate_links)
    interlinking app  the pasted post (detect_page), the site's pages, and stripping the post's
                      internal links to get BEFORE (strip_internal_links)
  The test-case builder (interlinking_app/make_test_case.py) and scorer (score_against_gold.py)
  use the same functions, so a test case is built exactly the way the apps read a live page.

MAIN NAMES
  find_sitemaps(site, given)       the site's sitemap(s): robots.txt, then the usual addresses
  site_inventory(sitemaps, post_url)  [(url, page type)] for every page of the post's site and
                                   language version; junk (login, legal, archives...) left out
  detect_page(html, url, domain)   the post's url, title, meta description and article body
  article_body(soup)               the article itself, without nav / sidebars / footers / CTAs
  strip_internal_links(html, base, linkable)  the post without its internal links + those links
  locate_links(nodes, links, pool, site)  which paragraph each link sat in
  norm(url), slug_title(url), site_root(domain)
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple
from urllib.parse import urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup

import sitemap_source

# --------------------------------------------------------------------------
# A site's pages, a post's article and its internal links
# --------------------------------------------------------------------------
UA = {"User-Agent": "Mozilla/5.0 (compatible; EnfraTestCaseBuilder/1.0)"}


ACRONYMS = {"ai": "AI", "crm": "CRM", "api": "API", "apis": "APIs", "seo": "SEO", "llm": "LLM", "llms": "LLMs",
            "saas": "SaaS", "ipaas": "iPaaS", "rpa": "RPA", "bpm": "BPM", "mcp": "MCP", "gtm": "GTM", "roi": "ROI",
            "kpi": "KPI", "kpis": "KPIs", "ui": "UI", "ux": "UX", "sql": "SQL", "html": "HTML", "css": "CSS",
            "it": "IT", "hr": "HR", "b2b": "B2B", "b2c": "B2C", "faq": "FAQ", "pdf": "PDF", "aiops": "AIOps",
            "revops": "RevOps", "devops": "DevOps", "chatgpt": "ChatGPT", "openai": "OpenAI", "hubspot": "HubSpot"}


def norm(url: str) -> str:
    return urldefrag(url or "")[0].rstrip("/")


def slug_title(url: str) -> str:
    slug = urlparse(url).path.rstrip("/").rsplit("/", 1)[-1]
    words = [w for w in slug.split("-") if w]
    return " ".join(ACRONYMS.get(w.lower(), w.capitalize() if i == 0 else w.lower()) for i, w in enumerate(words))


# Link styling some sites put INSIDE the <a> (Zapier wraps link text in <u>).
# Left behind after unwrapping, it makes plain text still look like a link.
LINK_STYLE_TAGS = ("u",)


def _editorial(a) -> bool:
    """
    Is this <a> an editor's in-text link (vs a CTA button, a heading link or a
    one-line button block)? Only those go in the answer key - the engine never
    links CTAs or headings, so counting them would be an unfair miss. The rest
    stay in the post exactly as they were.
    """
    import types as _t
    from jev_client import CTA_RE, is_linkable
    block = a.find_parent(_BLOCKS)
    text = re.sub(r"\s+", " ", block.get_text(" ", strip=True)) if block else ""
    anchor = a.get_text(" ", strip=True)
    node = _t.SimpleNamespace(tag_name=block.name if block else "p", text=text)
    button_like = len(text.split()) <= 6 and anchor.strip().lower() == text.strip().lower()
    # a button inside a bigger promo box: "Start your free trial →", "Book Demo ->"
    cta_anchor = bool(CTA_RE.search(anchor)) or bool(re.search(r"(→|->|»|›)\s*$", anchor)) or \
        bool(re.search(r"\b(free trial|book (a )?demo|see (\w+ )?pricing|try \w+ free)\b", anchor, re.I))
    return is_linkable(node) and not button_like and not cta_anchor


def strip_internal_links(html: str, base_url: str, linkable: Dict[str, str],
                         unwrap: bool = True) -> Tuple[str, List[Dict]]:
    """Unwrap every <a> pointing at a linkable page; return (stripped html, gold links in order).
    unwrap=False: the editor's links stay in the html (the web app keeps them); they are only listed."""
    soup = BeautifulSoup(html, "html.parser")
    # scripts never belong in a test page; the site's own <style> blocks stay -
    # they draw the post's CTA boxes and callouts (reports render each post in
    # an isolated frame, so that CSS can't leak)
    for t in soup.find_all("script"):
        t.decompose()
    gold = []
    for a in soup.find_all("a", href=True):
        resolved = urljoin(base_url, a["href"].strip())
        target = linkable.get(norm(resolved))
        if target is None or norm(target) == norm(base_url):
            continue
        if not _editorial(a):
            continue                     # a CTA button / heading link: the engine never links there
        block = a.find_parent(_BLOCKS)
        gold.append({"anchor_text": a.get_text(" ", strip=True), "href": a["href"], "resolved_url": target,
                     # the paragraph the link sat in - so scoring knows WHERE it was, not just its words
                     "context": re.sub(r"\s+", " ", block.get_text(" ", strip=True))[:400] if block else ""})
        if unwrap:
            for inner in a.find_all(LINK_STYLE_TAGS):
                inner.unwrap()
            a.unwrap()
    return str(soup), gold


def _fetch(url: str, timeout=20) -> str:
    import requests
    r = requests.get(url, headers=UA, timeout=timeout)
    r.raise_for_status()
    return r.text


def _sitemap_urls(sitemap: str, depth=0) -> List[str]:
    # same reader (and per-run download cache) as the inventory, so each sitemap downloads once
    import sitemap_source
    return [u for u, _ in sitemap_source.sitemap_entries(sitemap, fetcher=_fetch)]


# Parts of an article page that are not the editor's writing: their links are
# site furniture (nav, related-post widgets, share bars), not editorial choices.
_NOISE = re.compile(r"related|share|social|newsletter|subscribe|author|comment|breadcrumb|"
                    r"table-of-contents|\btoc\b|sidebar|promo|signup|sign-up|footer|cookie|"
                    # "Previous post / Next post" links between posts (WordPress, Elementor, Divi, Astra...)
                    r"post-nav|post_nav|postnav|nav-links|nav-previous|nav-next|navigation|pagination|"
                    r"prev-next|previous-post|next-post|adjacent-post", re.I)
# a short block that starts "Previous ..." / "Next ..." and links to another post
_PREV_NEXT = re.compile(r"^\s*(previous|prev|next|older|newer)\b(\s+(post|article|story|entry))?\s*[:»«›‹→←-]?", re.I)
# ... or the block is only that label next to the link ("Previous" + <a>Post title</a>)
_PREV_NEXT_LABEL = re.compile(r"^\s*(previous|prev|next|older|newer)(\s+(post|article|story|entry))?\s*[:»«›‹→←-]?\s*$", re.I)


# where CMSs put the post body: WordPress, Webflow (.w-richtext), Ghost, HubSpot, schema.org
_BODY_CANDIDATES = ("article, main, [itemprop=articleBody], .entry-content, .post-content, .article-content, "
                    ".w-richtext, .rich-text, .blog-content, .post-body, .gh-content, .hs_cos_wrapper_type_rich_text, "
                    ".elementor-widget-theme-post-content, .et_pb_post_content, .wp-block-post-content")


def _p_text(t) -> int:
    return sum(len(p.get_text(" ", strip=True)) for p in t.find_all(["p", "li"]))


# Headings that start page furniture, not the editor's writing. Many sites use
# utility CSS (Tailwind: "mx-auto rounded-2xl") so class names say nothing -
# the wording and structure do.
_FURNITURE_HEADING = re.compile(
    r"^\s*(related( articles| posts| reading| content| resources| guides)?|recent( articles| posts)?|"
    r"popular( articles| posts)?|latest( articles| posts)?|more (from|articles|posts|on|like this)\b.*|"
    r"you (may|might) also (like|enjoy)|read next|keep reading|recommended( for you| reading| articles)?|"
    r"categories|tags|topics|on this page|table of contents|contents|in this (article|post|guide)|"
    r"jump to|about the author|about (the )?authors?|share( this( post| article)?)?|"
    r"subscribe\b.*|newsletter|join (our|the) newsletter\b.*|comments?|leave a (reply|comment)|"
    r"discussion|similar (articles|posts))\s*[:.]?\s*$", re.I)


_CTA_TEXT = re.compile(r"\b(sign up|start (your )?free|free trial|get started|book (a )?demo|request a demo|"
                       r"try \w+( \w+)? free|see (\w+ )?pricing|talk to sales|contact sales|create (a )?free account)\b|"
                       r"(→|->|»)\s*$", re.I)


def _strip_furniture(body) -> None:
    """Remove related-post cards, TOCs, author boxes, share/subscribe blocks and CTA boxes."""
    total = len(body.get_text(" ", strip=True)) or 1
    # 1. sections introduced by a furniture heading: the heading + the block it heads
    for h in list(body.find_all(["h2", "h3", "h4", "h5", "h6", "p", "div", "span", "strong"])):
        if getattr(h, "decomposed", False) or h.attrs is None:
            continue
        text = h.get_text(" ", strip=True)
        if not text or len(text) > 60 or not _FURNITURE_HEADING.match(text):
            continue
        if h.name in ("p", "div", "span", "strong"):
            if h.find(["p", "div", "li", "img"]):
                continue                               # a container, not a label
            parent_text = h.parent.get_text(" ", strip=True) if h.parent is not None else text
            if parent_text != text and h.name in ("span", "strong"):
                continue                               # a word inside a sentence, not a standalone label
        box = h
        while box.parent is not None and box.parent is not body:
            up = box.parent
            heads = up.find_all(["h1", "h2"])
            if len(up.get_text(" ", strip=True)) > 0.35 * total or len(heads) > 1:
                break
            box = up
        box.decompose()
    # 2. post cards: a link wrapping a heading is never an editor's in-text link
    for a in list(body.find_all("a")):
        if getattr(a, "decomposed", False) or a.attrs is None:
            continue
        if a.find(["h1", "h2", "h3", "h4", "h5", "h6"]):
            a.decompose()
    # 3. "Previous post / Next post" links: rel=prev/next, or a short link block starting "Previous..."
    for a in list(body.find_all("a")):
        if getattr(a, "decomposed", False) or a.attrs is None:
            continue
        rel = " ".join(a.get("rel") or []).lower()
        block = a
        while block.parent is not None and block.parent is not body and block.parent.name in (
                "span", "div", "p", "li", "strong", "em", "b"):
            if len(block.parent.get_text(" ", strip=True).split()) > 30:
                break
            block = block.parent
        label = block.get_text(" ", strip=True)
        own = a.get_text(" ", strip=True)
        rest = label.replace(own, "", 1).strip()          # the block's text besides the link itself
        is_nav = _PREV_NEXT.match(own) or (rest and _PREV_NEXT_LABEL.match(rest))
        if "prev" in rel or "next" in rel or (len(label.split()) <= 30 and is_nav):
            block.decompose()
    # 4. CTA boxes: a short block with a heading and a sign-up / trial / demo button
    for box in list(body.find_all(["div", "section", "aside"])):
        if getattr(box, "decomposed", False) or box.attrs is None:
            continue
        words = len(box.get_text(" ", strip=True).split())
        if words == 0 or words > 80 or not box.find(["h2", "h3", "h4"]):
            continue
        if any(_CTA_TEXT.search(x.get_text(" ", strip=True)) for x in box.find_all(["a", "button"])):
            box.decompose()


_FAQ_CLASS = re.compile(r"faq|accordion|question|toggle|collaps|expand|tab-title|disclosure", re.I)
_ARROWS = re.compile(r"^[\s+\-\u2212\u2013\u203a\u00bb\u25bc\u25b2\u25b8\u2304\u2303\u2228\u2227xX\u00d7]*$")


def _faq_questions_to_headings(body) -> None:
    """FAQ / accordion questions are often <button>s (the answer opens when it's clicked). Buttons
    are removed as page furniture, which took the questions with them and left only the answers.
    A button that opens an answer becomes an <h3> with the question's text (arrow icons dropped);
    other buttons (menus, table-of-contents jumps, "copy") are still removed."""
    for b in list(body.find_all("button")):
        if getattr(b, "decomposed", False) or b.attrs is None:
            continue
        for x in b.find_all(["svg", "img", "i"]):
            x.decompose()
        for x in b.find_all("span"):
            if _ARROWS.match(x.get_text()):
                x.decompose()
        text = b.get_text(" ", strip=True)
        if len(text.split()) < 3:
            continue
        marks = " ".join(b.get("class", []) or []) + " " + (b.get("id") or "")
        for anc in (b.parent, getattr(b.parent, "parent", None)):
            if anc is not None and getattr(anc, "attrs", None) is not None:
                marks += " " + " ".join(anc.get("class", []) or [])
        nxt = b.find_next_sibling(True)
        opens = (b.get("aria-controls") or b.get("aria-expanded") is not None or b.get("data-target")
                 or b.get("data-bs-target") or b.get("data-toggle") or b.get("data-bs-toggle"))
        answer_next = nxt is not None and nxt.name in ("div", "section", "dd", "p") and len(nxt.get_text(" ", strip=True).split()) >= 5
        if (_FAQ_CLASS.search(marks) or opens) and answer_next or (text.endswith("?") and answer_next):
            h = body.new_tag("h3") if hasattr(body, "new_tag") else None
            if h is None:
                root = body
                while getattr(root, "parent", None) is not None:
                    root = root.parent
                h = root.new_tag("h3")
            h.string = text
            b.replace_with(h)


def article_body(soup: BeautifulSoup, selector: Optional[str] = None):
    """
    The post body. With no selector: among the usual CMS containers, the most
    SPECIFIC one that still holds most of the article's text - so <main> that
    also wraps related posts and a CTA loses to the rich-text block inside it.
    """
    if selector:
        body = soup.select_one(selector)
    else:
        cands = [t for t in soup.select(_BODY_CANDIDATES) if _p_text(t) > 200]
        if cands:
            top = max(_p_text(t) for t in cands)
            body = min((t for t in cands if _p_text(t) >= 0.8 * top), key=lambda t: len(t.get_text()))
        else:
            body = soup.find("article") or soup.find("main") or soup.body
    if body is None:
        return None
    _faq_questions_to_headings(body)
    for t in body.find_all(["nav", "aside", "footer", "form", "script", "style", "noscript", "iframe", "button"]):
        t.decompose()
    for t in list(body.find_all(True)):
        if getattr(t, "decomposed", False) or t.attrs is None:
            continue
        attrs = " ".join(t.get("class", []) or []) + " " + (t.get("id") or "")
        if attrs.strip() and _NOISE.search(attrs) and t.name not in ("p", "li", "span", "a", "strong", "em", "body"):
            t.decompose()
    _strip_furniture(body)
    return body


def filter_urls(urls: List[str], path_prefix: Optional[str] = None, exclude: Optional[str] = None) -> List[str]:
    out = []
    for u in urls:
        path = urlparse(u).path
        if path in ("", "/"):
            continue
        if path_prefix and not path.startswith(path_prefix):
            continue
        if exclude and re.search(exclude, path):
            continue
        out.append(u)
    return list(dict.fromkeys(out))


def _host(u: str) -> str:
    return re.sub(r"^www\.", "", urlparse(u).netloc.lower())


def site_inventory(sitemaps, post_url: str, path_prefix: Optional[str] = None, exclude: Optional[str] = None,
                   blog_only: bool = False, also_hosts=()) -> List[Tuple[str, str]]:
    """
    [(url, page_type)] - every page on the post's site listed in `sitemaps`,
    typed, junk left out. Pages on other hosts (an app subdomain, an
    externals-sitemap) aren't the site's content and are skipped - unless the
    host is in also_hosts (a site spread over hosts: blog.hubspot.com links
    into www.hubspot.com). Pages in another language version ("/de/",
    "/pt-br/") than the post are skipped too.
    blog_only: the old behaviour - only URLs under path_prefix.
    """
    import page_types
    import sitemap_source
    sms = sitemaps if isinstance(sitemaps, list) else [sitemaps]
    hosts = {_host(post_url)} | {re.sub(r"^www\.", "", h.lower()) for h in also_hosts or ()}
    lang = page_types.locale(post_url)
    out: Dict[str, str] = {}
    seen = set()
    for sm in sms:
        for u, src in sitemap_source.sitemap_entries(sm, fetcher=_fetch):
            path = urlparse(u).path
            if _host(u) not in hosts or page_types.locale(u) != lang:
                continue
            if blog_only and path_prefix and not path.startswith(path_prefix):
                continue
            if exclude and re.search(exclude, path):
                continue
            t = page_types.classify(u, sitemap=src)
            if t != "junk" and norm(u) not in seen:       # "/experts" and "/experts/" are one page
                seen.add(norm(u))
                out.setdefault(u, t)
    return list(out.items())


_BLOCKS = ["p", "li", "td", "th", "blockquote", "figcaption", "h1", "h2", "h3", "h4", "h5", "h6", "div", "section"]


# --------------------------------------------------------------------------
# A pasted page
# --------------------------------------------------------------------------
def _meta(soup, **attrs) -> str:
    t = soup.find("meta", attrs=attrs)
    return (t.get("content") or "").strip() if t else ""


def site_root(domain: str) -> str:
    """'frase.io', 'www.frase.io/blog', 'https://frase.io/' -> 'https://frase.io'"""
    d = (domain or "").strip()
    if not d:
        return ""
    if "//" not in d:
        d = "https://" + d
    p = urlparse(d)
    if not p.netloc or "." not in p.netloc:
        raise ValueError(f"'{domain}' doesn't look like a domain - enter it like example.com")
    return f"{p.scheme or 'https'}://{p.netloc.lower()}"


def _same_site(a: str, b: str) -> bool:
    strip = lambda h: re.sub(r"^www\.", "", (h or "").lower())
    return strip(urlparse(a).netloc) == strip(urlparse(b).netloc)


def _base_domain(u: str) -> str:
    """example.com for https://blog.example.com/x - staging / blog subdomains count as the same site."""
    host = (urlparse(u).netloc or u).lower().split(":")[0]
    parts = [p for p in host.split(".") if p]
    two_level = len(parts) >= 3 and parts[-2] in ("co", "com", "org", "net", "gov", "ac", "edu") and len(parts[-1]) == 2
    return ".".join(parts[-3:] if two_level else parts[-2:])


def detect_page(html: str, page_url: str = "", domain: str = "") -> Dict:
    """The post's URL, title, meta and article body. domain: the site it is (or will be) published on."""
    soup = BeautifulSoup(html, "html.parser")
    canon = soup.find("link", rel=lambda v: v and "canonical" in (v if isinstance(v, list) else [v]))
    url = (page_url or (canon.get("href") if canon else "") or _meta(soup, property="og:url")).strip()
    url_from = "given" if page_url else "page" if url else ""
    title = (_meta(soup, property="og:title") or
             (soup.find("h1").get_text(" ", strip=True) if soup.find("h1") else "") or
             (soup.title.get_text(strip=True) if soup.title else url))
    title = re.split(r"\s+[|–—-]\s+[^|–—-]+$", title)[0].strip()
    root = site_root(domain)
    if root and url_from == "page" and urlparse(url).netloc and _base_domain(url) != _base_domain(root):
        # the HTML says it's another site's post: the domain box is most likely left over from a
        # previous run (refreshing it against the wrong site gives nothing useful)
        raise ValueError(f"This HTML is a page from {urlparse(url).netloc} (its canonical link), but the site box "
                         f"says {urlparse(root).netloc}. Clear the site box, or set it to "
                         f"{re.sub(r'^www[.]', '', urlparse(url).netloc)}, and run it again.")
    if root and (not url or not urlparse(url).netloc or not _same_site(url, root)):
        # an unpublished draft, or HTML saved from elsewhere: give it an address on the site
        url = f"{root}/{re.sub(r'[^a-z0-9]+', '-', (title or 'new-post').lower()).strip('-')[:80] or 'new-post'}/"
        url_from = "made up"
    if not url or not urlparse(url).netloc:
        raise ValueError("Couldn't tell which site this page is from. Enter the site's domain "
                         "(the HTML has no canonical link or og:url).")
    body = article_body(soup)
    if body is None or len(body.get_text(" ", strip=True)) < 200:
        # a bare content fragment (no <article>/<main>): use all of it, minus page furniture
        body = BeautifulSoup(html, "html.parser")
        _faq_questions_to_headings(body)
        for t in body.find_all(["nav", "aside", "footer", "header", "form", "script", "style", "noscript",
                                "iframe", "button"]):
            t.decompose()
    return {"url": url, "url_from": url_from, "title": title, "meta": _meta(soup, name="description"),
            "body_html": body.decode_contents() if hasattr(body, "decode_contents") else str(body)}


def find_sitemaps(site: str, given: str = "") -> List[str]:
    if given:
        return [given]
    out = []
    try:
        for line in sitemap_source.fetch(urljoin(site, "/robots.txt"), timeout=10).splitlines():
            if line.lower().startswith("sitemap:"):
                out.append(line.split(":", 1)[1].strip())
    except Exception:
        pass
    if out:
        return list(dict.fromkeys(out))
    for path in ("/sitemap_index.xml", "/sitemap.xml", "/wp-sitemap.xml", "/post-sitemap.xml"):
        try:
            if "<loc>" in sitemap_source.fetch(urljoin(site, path), timeout=10):
                return [urljoin(site, path)]
        except Exception:
            continue
    raise ValueError("Couldn't find this site's sitemap. Paste its URL in the 'Sitemap URL' box "
                     "(usually https://<site>/sitemap.xml or /sitemap_index.xml).")


# --------------------------------------------------------------------------
# Where a page's links sit (the map's page scorer and the test scorer)
# --------------------------------------------------------------------------
def link_key(url: str, site: str) -> str:
    """A URL as a comparison key: absolute against `site`, no #fragment / trailing slash, lower case."""
    url = urldefrag(urljoin(site + "/", (url or "").strip()))[0]
    p = urlparse(url)
    return f"{p.netloc.lower()}{p.path.rstrip('/').lower()}"


def words(s: str):
    return set(re.findall(r"[a-z0-9]+", (s or "").lower()))


def alias_same_titles(pool: Dict[str, Dict]) -> None:
    """
    Pages sharing a title are one page under several URLs (an old slug that redirects).
    Every alias gets the same "canon" key, so linking either URL counts as the same page.
    """
    groups: Dict[str, List[str]] = {}
    for key, p in pool.items():
        t = re.sub(r"\W+", " ", (p.get("title") or "").lower()).strip()
        if t:
            groups.setdefault(t, []).append(key)
    for keys in groups.values():
        c = min(keys)
        for k in keys:
            pool[k]["canon"] = c


def canon(pool: Dict[str, Dict], key: str) -> str:
    return (pool.get(key) or {}).get("canon", key)


def locate_links(nodes, links: List[Dict], pool: Dict[str, Dict], site: str):
    """(node_id, anchor, page key) for each link (from strip_internal_links), found by its anchor
    text and saved paragraph text, in order. Returns (found, anchors not found)."""
    out, missing, cursor = [], [], 0
    for g in links:
        key = link_key(g.get("resolved_url") or g.get("href"), site)
        page = pool.get(key)
        if page is None:
            missing.append(g["anchor_text"])
            continue
        key = canon(pool, key)
        anchor = g["anchor_text"].strip()
        low = anchor.lower()
        hit = None
        ctx = words(g.get("context", ""))
        if ctx:
            # the paragraph the link actually sat in: contains the anchor and best matches its saved text
            cands = [i for i in range(len(nodes)) if low and low in nodes[i].text.lower()]
            if cands:
                hit = max(cands, key=lambda i: (len(ctx & words(nodes[i].text)) / max(1, len(ctx | words(nodes[i].text))),
                                                -abs(i - cursor)))
        if hit is None:
            hit = next((i for i in list(range(cursor, len(nodes))) + list(range(0, cursor))
                        if low and low in nodes[i].text.lower()), None)
        if hit is None:
            missing.append(anchor)
            continue
        cursor = hit
        out.append((nodes[hit].node_id, anchor, key))
    return out, missing
