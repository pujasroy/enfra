"""
render_report.py
=================
Turns a RefreshResult (pipeline.py) into a single self-contained HTML file
you can open in a browser: the actual post rendered before/after, side by
side, with the specific links that changed highlighted right in place -
plus the same accepted/rejected/review list run_live_demo.py already
prints to the terminal, laid out for someone reading over your shoulder
rather than a terminal.

WHY THIS EXISTS: run_live_demo.py's terminal output (operation name, old
anchor -> new anchor, reason) is accurate but isn't something you'd show
someone in a meeting - it's a diagnostic log, not a demo. This is the
"show, don't tell" version: your manager sees the actual paragraph, with
the actual link, actually changed, in the actual post.

HOW THE HIGHLIGHTING WORKS (no changes needed to patcher.py/pipeline.py):
this doesn't hook into the patch process at all - it just diffs the two
already-produced HTML strings (original_html vs new_html) at the anchor
level:
  - every (visible text, href) pair that exists in the BEFORE html but not
    the AFTER html is a link that got removed or changed -> highlighted
    red/struck-through in the BEFORE pane.
  - every (visible text, href) pair that exists in the AFTER html but not
    the BEFORE html is a link that got added or changed -> highlighted
    green in the AFTER pane.
A link whose text+href are identical in both (untouched) is left alone.
This naturally covers URL_REPLACE, STRING_REPLACE, URL_STRING_REPLACE,
INJECTION, and the GENERATED_* ops - anything that changes what an anchor
says or points to shows up as a removed+added pair. A REMOVE_LINK edit
only produces a removed entry (the text stays, just unwrapped from the
<a>), which is exactly the right visual: the plain text is there, the red
strikethrough one is gone.
"""

from __future__ import annotations
from typing import Set, Tuple
from html import escape

from bs4 import BeautifulSoup

from pipeline import RefreshResult
from models import Operation


def _anchor_set(soup: BeautifulSoup) -> Set[Tuple[str, str]]:
    return {
        (a.get_text(strip=True), a.get("href"))
        for a in soup.find_all("a")
        if a.get("href")
    }


def _highlight(html: str, keys_to_mark: Set[Tuple[str, str]], style: str, title: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for a in soup.find_all("a"):
        key = (a.get_text(strip=True), a.get("href"))
        if key in keys_to_mark:
            a["style"] = style
            a["title"] = title
    return str(soup)


_REMOVED_STYLE = (
    "background:#fee2e2;color:#991b1b;text-decoration:line-through;"
    "padding:1px 4px;border-radius:3px;"
)
_ADDED_STYLE = (
    "background:#dcfce7;color:#166534;padding:1px 4px;border-radius:3px;"
    "font-weight:600;text-decoration:none;"
)


def _edit_row(e, kind: str) -> str:
    review = (
        '<span class="badge badge-review">NEEDS HUMAN REVIEW</span>'
        if getattr(e, "requires_review", False)
        else ""
    )
    if e.operation.value == "GENERATED_INJECTION" and e.match_anchor_text:
        # the LLM reworded a short phrase of the editor's text into the anchor
        was = (f'<div class="was">reworded: <code>{escape(e.match_anchor_text)}</code> '
               f'&rarr; <code>{escape(e.new_anchor_text or "")}</code> (plain text before, link now)</div>')
    elif e.match_anchor_text:
        was = (f'<div class="was">was: <code>{escape(e.match_anchor_text or "")}</code> '
               f'&rarr; <code>{escape(e.match_href or "")}</code></div>')
    else:
        was = ""
    return f"""
    <div class="edit-row edit-{kind}">
      <div class="edit-head">
        <span class="badge badge-op">{escape(e.operation.value)}</span>
        <span class="node-id">node {escape(e.node_id)}</span>
        {review}
      </div>
      {was}
      <div class="now">now: <code>{escape(e.new_anchor_text or "")}</code> &rarr; <code>{escape(e.new_href or "")}</code></div>
      <div class="reason">{escape(e.reason or "")}</div>
    </div>
    """


def _rejected_row(proposal, reason: str) -> str:
    return f"""
    <div class="edit-row edit-rejected">
      <div class="edit-head">
        <span class="badge badge-op">{escape(proposal.operation.value)}</span>
        <span class="node-id">node {escape(proposal.node_id)}</span>
      </div>
      <div class="reason">rejected: {escape(reason)}</div>
    </div>
    """


# Default article typography inside each frame. Comes BEFORE the post's own
# <style> blocks, so the site's CSS wins wherever it says something.
_ARTICLE_BASE_CSS = """
  html, body { margin: 0; background: #ffffff; }
  body { color: #1a1a1a; padding: 32px 36px; font-size: 17px; line-height: 1.7;
         font-family: Georgia, "Times New Roman", serif; }
  h1, h2, h3, h4 { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
                   color: #0f172a; line-height: 1.3; margin: 1.4em 0 .5em; }
  h1 { font-size: 30px; margin-top: 0; } h2 { font-size: 24px; } h3 { font-size: 19px; }
  p { margin: 0 0 1.1em; } ul, ol { margin: 0 0 1.1em; padding-left: 1.4em; } li { margin-bottom: .4em; }
  blockquote { border-left: 3px solid #cbd5e1; margin: 1.2em 0; padding: .2em 1em; color: #475569; }
  code { background: #f1f5f9; padding: 1px 5px; border-radius: 4px; }
  a { color: #2563eb; }
  img { max-width: 100%; height: auto; }
  table { border-collapse: collapse; width: 100%; margin: 1.2em 0; font-size: 15px; }
  th, td { border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }
"""


def _post_frame(body_html: str, label: str) -> str:
    """The post, in an isolated frame (no scripts; links open in a new tab)."""
    doc = ("<!doctype html><html><head><meta charset='utf-8'><base target='_blank'>"
           f"<style>{_ARTICLE_BASE_CSS}</style></head><body>{body_html}</body></html>")
    return (f'<iframe class="post-frame" title="{escape(label)}" '
            f'sandbox="allow-popups allow-popups-to-escape-sandbox" '
            f'srcdoc="{escape(doc, quote=True)}"></iframe>')


def render_html_report(result: RefreshResult, post_title: str, mode_label: str, output_path: str) -> None:
    """
    Writes a single self-contained HTML file to output_path. Open it in
    any browser - no server, no build step.
    """
    orig_soup = BeautifulSoup(result.original_html, "html.parser")
    new_soup = BeautifulSoup(result.new_html, "html.parser")

    orig_keys = _anchor_set(orig_soup)
    new_keys = _anchor_set(new_soup)
    removed_keys = orig_keys - new_keys
    added_keys = new_keys - orig_keys

    before_html = _highlight(
        str(orig_soup), removed_keys, _REMOVED_STYLE, "Removed or changed by this run"
    )
    after_html = _highlight(
        str(new_soup), added_keys, _ADDED_STYLE, "Added or changed by this run"
    )

    accepted_rows = "".join(
        _edit_row(e, "generated" if e.requires_review else "accepted")
        for e in result.applied_edits
    )
    rejected_rows = "".join(_rejected_row(p, r) for p, r in result.rejected)

    safety_notes = "".join(f"<li>{escape(n)}</li>" for n in result.safety_check_notes)
    safety_class = "safety-pass" if result.safety_check_passed else "safety-fail"
    safety_label = "PASSED" if result.safety_check_passed else "FAILED"

    write_status = (
        "Nothing written (dry run)"
        if not result.written_to_wp and not result.requires_review
        else "Written to WordPress" if result.written_to_wp
        else "NOT written - contains a generated edit that needs human review first"
    )

    stats = getattr(result, "jev_stats", None)
    jev_chip = (f'<div class="status-chip">Jev cost: <strong>${stats.cost:.4f}</strong> '
                f'({stats.total_tokens:,} tokens)</div>') if stats else ""
    jev_lines = "".join(f"<li>{escape(l)}</li>" for l in stats.lines()) if stats else ""
    extra_notes = "".join(f"<li>{escape(n)}</li>" for n in getattr(result, "notes", []))
    inv_delta = escape(getattr(result, "inventory_delta", "") or "")
    jev_section = (f"""
  <section>
    <h2>Jev candidate selection</h2>
    <ul>{jev_lines}{f"<li>inventory sync: {inv_delta}</li>" if inv_delta else ""}{extra_notes}</ul>
  </section>""" if (jev_lines or extra_notes) else "")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Internal Linking Refresh - {escape(post_title)}</title>
<style>
  :root {{
    --bg: #0b0f14; --panel: #121821; --border: #232c38; --text: #e6edf3;
    --muted: #8b98a5; --accent: #4f8cff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    line-height: 1.55;
  }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }}
  .subtitle {{ color: var(--muted); margin: 0 0 20px; font-size: 14px; }}
  .badge {{
    display: inline-block; font-size: 11px; font-weight: 700; padding: 2px 8px;
    border-radius: 999px; letter-spacing: .02em; text-transform: uppercase;
  }}
  .badge-op {{ background: #1e293b; color: #93c5fd; }}
  .badge-review {{ background: #451a03; color: #fdba74; margin-left: 6px; }}
  .status-row {{ display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 24px; }}
  .status-chip {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 14px; font-size: 13px;
  }}
  .safety-pass {{ color: #4ade80; }}
  .safety-fail {{ color: #f87171; }}
  .columns {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 28px; }}
  @media (max-width: 900px) {{ .columns {{ grid-template-columns: 1fr; }} }}
  .panel {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    overflow: hidden;
  }}
  .panel-header {{
    padding: 10px 16px; border-bottom: 1px solid var(--border); font-weight: 700;
    font-size: 13px; text-transform: uppercase; letter-spacing: .03em; color: var(--muted);
    background: var(--panel); color: var(--muted);
  }}
  /* The article itself - styled to actually read like the real blog post
     (light page, real article typography), not like the dark dashboard
     chrome around it. That's the point of this view: someone should be
     able to look at either column and see "this is the post", not "this
     is a debug panel". */
  /* Each column renders the post in its own sandboxed frame: the post's own
     CSS (CTA boxes, callouts, fonts) styles the post exactly as on the site,
     and can't leak into this report's layout - or the other column. */
  .panel-body {{ background: #ffffff; padding: 0; }}
  .post-frame {{ display: block; width: 100%; height: 80vh; border: 0; background: #ffffff; }}
  .legend {{ font-size: 12px; color: var(--muted); margin-bottom: 20px; }}
  .legend span {{ display: inline-block; padding: 1px 6px; border-radius: 3px; margin-right: 6px; }}
  section {{ margin-bottom: 24px; }}
  section > h2 {{ font-size: 15px; margin: 0 0 10px; color: var(--muted); text-transform: uppercase; letter-spacing: .03em; }}
  .edit-row {{
    background: var(--panel); border: 1px solid var(--border); border-left-width: 4px;
    border-radius: 8px; padding: 12px 14px; margin-bottom: 10px; font-size: 13px;
  }}
  .edit-accepted {{ border-left-color: #4ade80; }}
  .edit-generated {{ border-left-color: #fb923c; }}
  .edit-rejected {{ border-left-color: #6b7280; opacity: .85; }}
  .edit-head {{ margin-bottom: 6px; }}
  .node-id {{ color: var(--muted); font-size: 12px; margin-left: 8px; }}
  .was {{ color: var(--muted); margin-bottom: 2px; }}
  .now code, .was code {{ background: #0d1117; padding: 1px 5px; border-radius: 4px; }}
  .reason {{ color: var(--muted); margin-top: 4px; font-style: italic; }}
  .empty {{ color: var(--muted); font-size: 13px; font-style: italic; }}
</style>
</head>
<body>
  <h1>Internal Linking Refresh</h1>
  <p class="subtitle">{escape(post_title)} &middot; {escape(mode_label)}</p>

  <div class="status-row">
    <div class="status-chip">Accepted edits: <strong>{len(result.applied_edits)}</strong></div>
    <div class="status-chip">Rejected proposals: <strong>{len(result.rejected)}</strong></div>
    <div class="status-chip">Needs human review: <strong>{"Yes" if result.requires_review else "No"}</strong></div>
    <div class="status-chip {safety_class}">Safety checks: <strong>{safety_label}</strong></div>
    <div class="status-chip">{escape(write_status)}</div>
    {jev_chip}
  </div>

  <div class="legend">
    <span style="{_REMOVED_STYLE}">red strikethrough</span> = link removed or changed (before)
    &nbsp;&nbsp;
    <span style="{_ADDED_STYLE}">green</span> = link added or changed (after)
  </div>

  <div class="columns">
    <div class="panel">
      <div class="panel-header">Before</div>
      <div class="panel-body">{_post_frame(before_html, "Before")}</div>
    </div>
    <div class="panel">
      <div class="panel-header">After</div>
      <div class="panel-body">{_post_frame(after_html, "After")}</div>
    </div>
  </div>

  <section>
    <h2>Accepted edits ({len(result.applied_edits)})</h2>
    {accepted_rows if accepted_rows else '<p class="empty">None.</p>'}
  </section>

  <section>
    <h2>Rejected proposals ({len(result.rejected)})</h2>
    {rejected_rows if rejected_rows else '<p class="empty">None.</p>'}
  </section>

{jev_section}
  <section>
    <h2>Safety checks</h2>
    <ul>{safety_notes}</ul>
  </section>
</body>
</html>
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(page)