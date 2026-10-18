"""
run_live_demo.py
=================
The script to actually run live: a full, real refresh pass (parser ->
candidates -> real Gemini call -> validator -> patcher -> safety checks)
against local_wp_server.py, using real Gemini and the real Enfra post
seeded there. Prints a readable before/after so you can talk through
exactly what changed and why.

Setup (two terminals):

    Terminal 1 (leave running):
        pip3 install fastapi uvicorn requests --break-system-packages
        python3 local_wp_server.py

    Terminal 2:
        export GEMINI_API_KEY=your-key-here
        python3 run_live_demo.py            # dry run - shows the diff, writes nothing
        python3 run_live_demo.py --live     # actually writes to local_wp_server.py

Post id 1 (the real "Best Content Optimization Tools" post) is the default
target. Pass a different id as the first argument to refresh a different
seeded post, e.g. `python3 run_live_demo.py 5 --live`.

By default the visual before/after always writes to demo_report.html,
which means a second run (e.g. switching CANDIDATES_EMBEDDING_MODEL to
compare the fine-tuned model against the base one) silently overwrites the
first run's report - exactly what you don't want when the whole point is
to compare them side by side. Pass --report <path> to give each run its
own file instead, e.g.:
    python3 run_live_demo.py 12 --report demo_report_base.html
    export CANDIDATES_EMBEDDING_MODEL=".../finetuned-interlinking-model"
    python3 run_live_demo.py 12 --report demo_report_finetuned.html

To reset the demo back to a clean slate (undo any --live writes), stop
local_wp_server.py, delete wp_live_state.json, and restart it - it reloads
straight from the untouched wp_seed_data.json.
"""

from __future__ import annotations
import sys
import requests

from wp_client import WordPressClient
from pipeline import refresh_internal_links
from render_report import render_html_report

import os
BASE_URL = os.environ.get("WP_BASE_URL", "http://127.0.0.1:8000")
REPORT_PATH = "demo_report.html"


def _fetch_page_titles(base_url: str) -> dict:
    """
    Real WP REST behavior: the posts-list endpoint already returns each
    post's title.rendered, so building page_titles is just one real GET,
    exactly as it would be against production WordPress.
    """
    r = requests.get(f"{base_url}/wp-json/wp/v2/posts", params={"per_page": 100}, timeout=10)
    r.raise_for_status()
    return {p["id"]: p["title"]["rendered"] for p in r.json()}


def main():
    args = sys.argv[1:]
    live = "--live" in args

    report_path = REPORT_PATH
    if "--report" in args:
        idx = args.index("--report")
        try:
            report_path = args[idx + 1]
        except IndexError:
            print("--report needs a filename, e.g. --report demo_report_base.html")
            sys.exit(1)
        # Strip both the flag and its value out before reading the post id.
        args = args[:idx] + args[idx + 2:]

    positional = [a for a in args if a != "--live"]
    post_id = int(positional[0]) if positional else 1
    dry_run = not live

    try:
        wp = WordPressClient(base_url=BASE_URL)
        # Only this post's title is needed for display - candidate titles
        # now come from the inventory (titles + metas), not from here.
        r = requests.get(f"{BASE_URL}/wp-json/wp/v2/posts/{post_id}", timeout=10)
        r.raise_for_status()
        page_titles = {post_id: r.json()["title"]["rendered"]}
    except requests.ConnectionError:
        print(f"Could not reach {BASE_URL} - is local_wp_server.py running in another terminal?")
        sys.exit(1)

    title = page_titles.get(post_id, "(unknown)")
    print(f"Refreshing internal links for post {post_id}: {title!r}")
    print(f"Mode: {'LIVE - will write to WordPress' if live else 'DRY RUN - preview only, nothing written'}\n")

    result = refresh_internal_links(post_id, wp, dry_run=dry_run)

    for note in result.notes:
        print(f"!! {note}")
    if result.jev_stats:
        print(f"--- Jev candidate selection (inventory: {result.inventory_delta}) ---")
        for line in result.jev_stats.lines():
            print(f"  {line}")
        print()

    print(f"--- Accepted edits: {len(result.applied_edits)} ---")
    for e in result.applied_edits:
        review_flag = "  [NEEDS HUMAN REVIEW]" if e.requires_review else ""
        print(f"  [{e.operation.value}] node={e.node_id}{review_flag}")
        if e.match_anchor_text:
            print(f"      was: {e.match_anchor_text!r} -> {e.match_href}")
        print(f"      now: {e.new_anchor_text!r} -> {e.new_href}")
        if e.reason:
            print(f"      why: {e.reason}")

    print(f"\n--- Rejected proposals: {len(result.rejected)} ---")
    for p, reason in result.rejected:
        print(f"  [{p.operation.value}] node={p.node_id}: {reason}")

    print(f"\n--- Safety checks: {'PASSED' if result.safety_check_passed else 'FAILED'} ---")
    for note in result.safety_check_notes:
        print(f"  - {note}")

    print(f"\nrequires_review={result.requires_review}")
    print(f"written_to_wp={result.written_to_wp}")
    if dry_run:
        print("\n(dry run - nothing was written. Re-run with --live to actually push.)")
    elif result.requires_review:
        print("\n(NOT written - this run contains a generated edit that needs a human look first.)")

    # The visual before/after - this is what you'd actually show someone,
    # not the terminal log above. Renders the real post content with the
    # changed links highlighted right in place. See render_report.py for
    # how the highlighting is derived.
    mode_label = "LIVE - written to WordPress" if live else "DRY RUN - preview only"
    render_html_report(result, title, mode_label, report_path)
    import json
    json_path = os.path.splitext(report_path)[0] + ".json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(result.to_json(), fh, indent=1)
    print(f"Run data (for score_against_gold.py) written to {json_path}")
    print(f"\nVisual before/after written to {report_path} - open it in your browser.")


if __name__ == "__main__":
    main()