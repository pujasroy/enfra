"""
training_data_to_excel.py
==========================
Converts training_data.jsonl into a readable .xlsx so you can eyeball
the dataset in Excel/Sheets instead of scrolling through raw JSON lines.

Each row becomes one spreadsheet row with clearly labeled columns, the
label spelled out in plain English instead of 1/0, source/target URLs
as clickable hyperlinks, wrapped text so paragraphs are readable, and a
light color tint (green = positive, red = negative) so you can scan the
balance of the dataset at a glance.

Run:
    pip3 install openpyxl --break-system-packages
    python3 training_data_to_excel.py
    # or point it at a different file:
    python3 training_data_to_excel.py --input training_data.jsonl --output training_data.xlsx
"""
from __future__ import annotations
import argparse
import json

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

HEADER_FILL = PatternFill(start_color="2F5496", end_color="2F5496", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True)
POSITIVE_FILL = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")  # light green
NEGATIVE_FILL = PatternFill(start_color="FCE4E4", end_color="FCE4E4", fill_type="solid")  # light red
WRAP_TOP_LEFT = Alignment(wrap_text=True, vertical="top", horizontal="left")

COLUMNS = [
    ("#", 5),
    ("Label", 20),
    ("Paragraph (text)", 70),
    ("Linked Page Title (target_title)", 45),
    ("Source URL", 45),
    ("Target URL", 45),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="training_data.jsonl")
    ap.add_argument("--output", default="training_data.xlsx")
    args = ap.parse_args()

    rows = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    wb = Workbook()
    ws = wb.active
    ws.title = "Training Data"

    # Header row
    for col_idx, (title, width) in enumerate(COLUMNS, start=1):
        cell = ws.cell(row=1, column=col_idx, value=title)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(vertical="center", horizontal="center")
        ws.column_dimensions[get_column_letter(col_idx)].width = width
    ws.freeze_panes = "A2"  # header stays visible while scrolling

    for i, row in enumerate(rows, start=1):
        excel_row = i + 1
        label = row.get("label")
        label_text = "✓ Positive (real link)" if label == 1 else "✗ Negative (not linked)"
        fill = POSITIVE_FILL if label == 1 else NEGATIVE_FILL

        values = [
            i,
            label_text,
            row.get("text", ""),
            row.get("target_title", ""),
            row.get("source_url", ""),
            row.get("target_url", ""),
        ]
        for col_idx, value in enumerate(values, start=1):
            cell = ws.cell(row=excel_row, column=col_idx, value=value)
            cell.fill = fill
            cell.alignment = WRAP_TOP_LEFT

        # Clickable hyperlinks for the two URL columns (5 = Source, 6 = Target)
        for col_idx in (5, 6):
            url = values[col_idx - 1]
            if url:
                link_cell = ws.cell(row=excel_row, column=col_idx)
                link_cell.hyperlink = url
                link_cell.font = Font(color="0563C1", underline="single")

        # A reasonable row height so wrapped paragraph text isn't squashed.
        ws.row_dimensions[excel_row].height = 60

    wb.save(args.output)
    print(f"Wrote {len(rows)} row(s) to {args.output}")


if __name__ == "__main__":
    main()