"""
page_types.py
=============
What kind of page is each inventory URL? Enfra offers interlinking to every
client, so this can't be configured by hand per site: it is worked out from
signals every site already gives, for free:

  1. the WordPress content type (post, page, or a custom type such as
     "use_case" / "integration") when the page comes from WordPress,
  2. the sitemap it was listed in (post-sitemap.xml, product-sitemap.xml, ...),
  3. words in the URL path (/solutions/, /use-cases/, /integrations/, ...).

Types:
  blog         articles, news, insights                 linked freely
  resource     guides, ebooks, case studies, webinars    linked freely
  docs         help centre, documentation                linked freely
  glossary     glossary / dictionary entries             linked freely
  template     templates                                 linked freely
  page         a site page we can't place more exactly   linked freely (Jev judges)
  product      product, features, pricing                linked freely
  solution     solutions, industries, teams              linked freely
  use_case     use cases                                 linked freely
  integration  integrations, apps, connectors            linked freely
  comparison   "X vs Y", alternatives                    linked freely
  landing      the home page                             linked freely
  company      about, contact, team, press               off by default
  junk         login, legal, careers, archives, ...      never a link target

Every page competes on the same terms (Jev's fit, the link budget, crowding,
one link per page) - a page published to BE linked to must not lose to a quota.
The type only tells Jev what the page is. A client who wants to limit
product / solution / use-case / integration / comparison / home links (the
COMMERCIAL set) can set commercial_max in site_settings.py; there is no cap
by default.
"""
from __future__ import annotations

import re
from typing import Optional
from urllib.parse import urlparse

TYPES = ("blog", "resource", "docs", "glossary", "template", "page", "product", "solution",
         "use_case", "integration", "comparison", "landing", "company", "junk")
COMMERCIAL = {"product", "solution", "use_case", "integration", "comparison", "landing"}
OFF_BY_DEFAULT = {"company", "junk"}

# How Jev is told what a non-blog page is ("" for blog posts, so blog-only
# sites send exactly the same requests as before and keep their cache).
LABEL = {"resource": "resource page", "docs": "help / documentation page", "glossary": "glossary entry",
         "template": "template page", "page": "site page", "product": "product / feature page",
         "solution": "solution page", "use_case": "use-case page", "integration": "integration page",
         "comparison": "comparison page", "landing": "home page", "company": "company page"}

# never link targets, on any site
_JUNK = re.compile(
    r"(^|/)(wp-admin|wp-login(\.php)?|wp-json|feed|rss|xmlrpc|login|log-in|signin|sign-in|logout|signup|sign-up|"
    r"register|account|my-account|dashboard|cart|basket|checkout|order-received|privacy(-policy)?|"
    r"cookie(-policy|s)?|terms(-of-(service|use))?|tos|legal|gdpr|imprint|impressum|disclaimer|"
    r"accessibility|careers?|jobs|thank-?you|thanks|confirmation|confirm|unsubscribe|subscribe|"
    r"search|tag|tags|category|categories|author|authors|page/\d+|attachment|sitemap(\.html|\.xml)?|404)(/|$)", re.I)

# (type, path pattern) - first match wins; matched against /path/ segments
_PATH_RULES = [
    ("company", r"(^|/)(about(-us)?|contact(-us)?|team|our-team|leadership|press|media|newsroom|partners?|investors?|company)(/|$)"),
    ("comparison", r"(^|/)(compare|comparison|alternatives?|vs)(/|$)|-vs-|-alternatives?(/|$)"),
    ("use_case", r"(^|/)(use-?cases?)(/|$)"),
    ("solution", r"(^|/)(solutions?|industr(y|ies)|for-[a-z-]+|teams?-[a-z-]+)(/|$)"),
    ("integration", r"(^|/)(integrations?|apps|app-directory|connectors?|marketplace)(/|$)"),
    ("product", r"(^|/)(products?|features?|platform|pricing|plans|demo|tour|how-it-works)(/|$)"),
    ("template", r"(^|/)(templates?)(/|$)"),
    ("glossary", r"(^|/)(glossary|dictionary|terms-glossary|wiki)(/|$)"),
    ("docs", r"(^|/)(docs|documentation|help|help-center|support|kb|knowledge-?base|faq|api-reference)(/|$)"),
    ("resource", r"(^|/)(resources?|guides?|ebooks?|e-books?|whitepapers?|white-papers?|webinars?|"
                 r"case-stud(y|ies)|customers?|customer-stories|stories|academy|learn|courses?|reports?|"
                 r"research|library|tools)(/|$)"),
    ("blog", r"(^|/)(blog|blogs|articles?|news|insights|posts?|magazine|journal|updates)(/|$)|(^|/)20\d\d/"),
]
_PATH_RULES = [(t, re.compile(p, re.I)) for t, p in _PATH_RULES]

# WordPress content type (post type slug / rest_base) -> page type
_WP_TYPES = {"post": "blog", "posts": "blog", "page": "page", "pages": "page"}
_TYPE_WORDS = [("use_case", r"use[-_]?case"), ("solution", r"solution|industr"), ("integration", r"integration|connector|app"),
               ("product", r"product|feature|pricing"), ("comparison", r"compar|alternative|versus|vs"),
               ("template", r"template"), ("glossary", r"glossary|term"), ("docs", r"doc|help|kb|knowledge"),
               ("resource", r"resource|guide|ebook|webinar|case[-_]?stud|customer|story|report|course|lesson"),
               ("blog", r"blog|article|news|insight|story|post")]
_TYPE_WORDS = [(t, re.compile(p, re.I)) for t, p in _TYPE_WORDS]


def _from_words(name: str) -> Optional[str]:
    for t, rx in _TYPE_WORDS:
        if rx.search(name or ""):
            return t
    return None


_BLOG_ROOT = re.compile(r"^/(blog|blogs|articles?|news|insights|posts?|magazine|journal|20\d\d)/", re.I)


_LISTING = {"blog", "blogs", "articles", "article", "news", "insights", "posts", "resources", "use-cases",
            "solutions", "integrations", "templates", "glossary", "docs", "customers", "case-studies"}


def is_junk(url: str) -> bool:
    u = urlparse(url)
    if _JUNK.search(u.path or "/"):
        return True
    # a listing / index page ("/blog/", "/blog/blog/", "/use-cases/") - not content
    segs = [x for x in (u.path or "/").lower().split("/") if x]
    if segs and all(x in _LISTING for x in segs):
        return True
    return any(kv.split("=", 1)[0] in ("s", "q", "search", "page", "paged", "replytocom")
               for kv in (u.query or "").split("&") if kv)


def classify(url: str, wp_type: Optional[str] = None, sitemap: Optional[str] = None) -> str:
    """The page type of `url` (see the table at the top)."""
    if is_junk(url):
        return "junk"
    path = (urlparse(url).path or "/").rstrip("/") + "/"
    if path == "/":
        return "landing"
    # anything under the blog is a blog post, even "/blog/geo-vs-seo/" or
    # "/blog/zoho-projects-integration/" - it's an article about the thing
    blog_root = _BLOG_ROOT.match(path)
    if blog_root and path.count("/") > 2 and (not wp_type or wp_type in _WP_TYPES):
        return "blog"
    # a blog on its own host (blog.hubspot.com/marketing/...) - everything there is a post
    if urlparse(url).netloc.lower().startswith(("blog.", "blogs.")) and (not wp_type or wp_type in _WP_TYPES):
        return "blog"
    by_path = next((t for t, rx in _PATH_RULES if rx.search(path)), None)
    # 1. a custom WordPress type names itself ("use_case", "integration")
    if wp_type and wp_type not in _WP_TYPES:
        t = _from_words(wp_type)
        if t:
            return t
    # 2. a typed sitemap (product-sitemap.xml); post-/page-sitemaps say little
    if sitemap:
        name = urlparse(sitemap).path.rsplit("/", 1)[-1].lower()
        if not re.match(r"^(post|page|wp-sitemap-posts-(post|page))", name):
            t = _from_words(name.replace("sitemap", ""))
            if t and t != "blog":
                return t
    # 3. the URL path
    if by_path:
        return by_path
    if wp_type in _WP_TYPES:
        return _WP_TYPES[wp_type]
    if sitemap and re.search(r"post", urlparse(sitemap).path.rsplit("/", 1)[-1], re.I):
        return "blog"
    return "page"


def label(page_type: Optional[str]) -> str:
    return LABEL.get(page_type or "blog", "")


# Language / region folders ("/de/", "/pt-br/", "/web-guide/es/", "/latam/"). A
# post only links to pages in its own language version of the site.
_LOCALES = set("""de fr es it pt nl sv da no nb fi ja jp ko kr zh cn tw hk ru pl tr cs hu ro el he ar th vi uk
pt-br pt-pt es-mx es-es es-419 fr-fr fr-ca de-de de-at de-ch it-it nl-nl ja-jp ko-kr zh-cn zh-tw zh-hk
en-gb en-ca en-au en-in en-nz en-ie en-sg en-us latam apac emea""".split())


def locale(url: str) -> str:
    """'' for the default language version, else the locale folder ('de', 'pt-br', 'latam')."""
    for seg in (urlparse(url).path or "/").lower().split("/"):
        if seg in _LOCALES:
            return seg
    return ""

