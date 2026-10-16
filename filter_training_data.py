"""
filter_training_data.py
========================
Cleans up an ALREADY-HARVESTED training_data.jsonl by dropping rows that
aren't real article paragraphs, without re-running the scraper. Three
checks, each catching a different kind of page-chrome that parser.py has
no way to distinguish from genuine body text:

1. OVERSIZED (> MAX_TEXT_CHARS). A real run showed average "paragraph"
   length at 7699 characters (max 25341) - whole articles with a "Read
   Next" sidebar and author bio glued on by a parser edge case on
   certain themes. Training on those teaches the model "this entire
   multi-topic blob maps to one page," worse than having less data.

2. BYLINE BLOCKS ("Written by: ... Edited By: ..."). Varies per-post
   (different author names each time), so it doesn't repeat identically
   across posts and slips past exact-duplicate dedup - confirmed on a
   real run: 96 of 1399 rows (6.9%).

3. BREADCRUMB / CATEGORY-TAG LISTS (e.g. "SEO Events | Career Growth |
   Moz News", or the same thing separated by blank lines instead of
   "|"). Also varies per-post (different categories each time) for the
   same reason. Detected heuristically: short text, split into 2+ short
   segments, none of which end in real sentence punctuation - a real
   paragraph almost always ends in one.

Drops a row (whichever label it has) if its "text" field trips any of
these - a negative example built from a bad positive's text is just as
useless as the positive itself was, so both get removed.

Run (in the same folder as training_data.jsonl):
    python3 filter_training_data.py

Writes the cleaned result back to training_data.jsonl IN PLACE, after
first saving the untouched original to training_data.raw.jsonl (so
nothing is lost - delete that backup once you're happy with the result,
or just re-run build_training_data.py again later to start fresh).
"""
from __future__ import annotations
import json
import os
import re
import shutil

INPUT_FILE = "training_data.jsonl"
BACKUP_FILE = "training_data.raw.jsonl"

# Keep this in sync with MAX_NODE_CHARS_FOR_TRAINING in build_training_data.py -
# it's the same cutoff, just applied after the fact instead of during harvesting.
MAX_TEXT_CHARS = 800

# A tag-list segment longer than this is almost certainly real prose,
# not a short category label - keeps this check from misfiring on a
# short-but-real paragraph that happens to contain a line break.
_MAX_TAG_LIST_SEGMENT_CHARS = 40
_MAX_TAG_LIST_TOTAL_CHARS = 150


def _is_byline(text: str) -> bool:
    return text.strip().lower().startswith("written by")


def _is_tag_list(text: str) -> bool:
    """True for a short breadcrumb/category-tag list like
    "SEO Events | Career Growth | Moz News" or the same thing separated
    by blank lines instead of "|" - real paragraphs end in sentence
    punctuation (., !, ?); a list of tags doesn't."""
    if len(text) > _MAX_TAG_LIST_TOTAL_CHARS:
        return False
    if text.rstrip().endswith((".", "!", "?")):
        return False
    segments = [s.strip() for s in re.split(r"[\n|]+", text) if s.strip()]
    if len(segments) < 2:
        return False
    return all(len(seg) <= _MAX_TAG_LIST_SEGMENT_CHARS for seg in segments)


def _reason_to_drop(row: dict) -> str | None:
    text = row.get("text", "")
    if len(text) > MAX_TEXT_CHARS:
        return "oversized"
    if _is_byline(text):
        return "byline"
    if _is_tag_list(text):
        return "tag-list"
    return None


def main():
    if not os.path.exists(INPUT_FILE):
        print(f"{INPUT_FILE} not found in this folder - nothing to filter.")
        return

    kept = []
    dropped_counts = {"oversized": 0, "byline": 0, "tag-list": 0}
    total = 0

    with open(INPUT_FILE) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            row = json.loads(line)
            reason = _reason_to_drop(row)
            if reason:
                dropped_counts[reason] += 1
                continue
            kept.append(row)

    total_dropped = sum(dropped_counts.values())
    if total_dropped == 0:
        print(f"Checked {total} row(s) - nothing to drop. File left unchanged.")
        return

    shutil.copy(INPUT_FILE, BACKUP_FILE)
    print(f"Backed up untouched original to {BACKUP_FILE}.")

    with open(INPUT_FILE, "w") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")

    print(f"Checked {total} row(s): dropped {total_dropped} "
          f"(oversized={dropped_counts['oversized']}, byline={dropped_counts['byline']}, "
          f"tag-list={dropped_counts['tag-list']}), kept {len(kept)}. "
          f"Wrote cleaned result back to {INPUT_FILE}.")


if __name__ == "__main__":
    main()