"""
report.py — render reviewed tickets into the official Shablon.xlsx report.

Shablon.xlsx is the Central Bank corporate-card expense report. It has an
approval header (balances, top-ups), three ticket sections — "Avia chiptasi",
"Temir yo'l chiptasi" and "Бошқа харажатлар" — and a signature footer, all wired
together with SUM formulas plus a grand reconciliation at K89
(=K16+..+K21-I38-J68-L88-J86) that references every section.

We load it as a base and fill the "Avia chiptasi -> Sotib olingan avia
chiptalar" block. That block ships with 10 demo rows; we right-size it to the
exact number of scanned tickets by inserting/deleting rows and then shifting
every merged range and every formula row-reference below the block so the
totals and the K89 reconciliation stay correct. The other sections' demo rows
are blanked out so nothing fictitious survives.

The scan only knows date / route / ticket number / amount, so the columns it
can't see (employee name, trip-certificate number, Toifa) are left blank for
the operator to fill in Excel.
"""

import math
import re
from copy import copy
from datetime import datetime
from pathlib import Path

import openpyxl
from openpyxl.cell.cell import MergedCell

from extract import _to_amount

# --- ticket-row column layout in Shablon.xlsx (1-based) --------------------
COL_NUM = 1      # A  №
COL_NAME = 2     # B  Xizmat safariga borgan xodimning F.I.Sh.  (not scanned)
COL_CERT = 3     # C  Xizmat safari guvohnomasi nomeri          (not scanned)
COL_DATE = 4     # D  Sotib olingan sana
COL_ROUTE = 5    # E  Yo'nalish
COL_TICK = 6     # F  chipta raqami (ticket number)
COL_CAT = 7      # G  Toifa  (G:H merged)                       (not scanned)
COL_PRICE = 9    # I  Chiptaning bahosi (so'mda)
COL_RECEIPT = 10  # J  Chekda ko'rsatilgan summa (so'mda)
COL_REFUND = 11   # K  Qaytariladigan summa (so'mda)
COL_RETURNED = 12  # L  2026 yilda qaytarilgan chiptalar ...
LAST_COL = COL_RETURNED

MONEY_FMT = "#,##0.00"  # so'm amount format, matching the template's I/J columns

# --- "Sotib olingan avia chiptalar" block in the pristine template ---------
AVIA_FIRST = 26          # first demo data row
AVIA_LAST = 35           # last demo data row
AVIA_COUNT = AVIA_LAST - AVIA_FIRST + 1   # 10
AVIA_SUMMARY = 36        # "Sotib olingan avia chiptalar summasi :" row
SHIFT_PIVOT = AVIA_SUMMARY  # everything at/below this moves when the block resizes

# Demo-data row ranges in the template's OTHER blocks (train + other expenses).
# They sit below the avia block, so after a resize they live at range + delta.
# Interior label/total rows are deliberately excluded so they're left intact.
DEMO_BLOCKS = [
    (42, 53),  # train: returned
    (56, 65),  # train: purchased
    (75, 77),  # other: returned
    (80, 83),  # other: services
]

MAX_ROWS = 150  # safety cap; tickets beyond this are reported as overflow

_REF_RE = re.compile(r"(\$?)([A-Z]{1,3})(\$?)(\d+)")


def _parse_date(s: str):
    """'09.04.2026' -> datetime so the D-column date format renders it. Falls
    back to the raw string, or None when empty/unparseable."""
    for fmt in ("%d.%m.%Y", "%d.%m.%y"):
        try:
            return datetime.strptime((s or "").strip(), fmt)
        except ValueError:
            continue
    return (s or "").strip() or None


def _shift_formula(formula: str, pivot: int, delta: int) -> str:
    """Mirror Excel's row-insert/delete reference adjustment: every row-ref at
    or below `pivot` moves by `delta`. '#REF!' has no row digits, so it's left
    untouched (we don't introduce or fix the template's pre-existing #REF)."""
    def repl(m):
        d1, col, d2, row = m.groups()
        n = int(row)
        if n >= pivot:
            n += delta
        return f"{d1}{col}{d2}{n}"
    return _REF_RE.sub(repl, formula)


def _set_text(cell, value: str) -> None:
    """Write a literal string, even one starting with '=' '+' '-' '@'. openpyxl
    treats a leading '=' as a formula, which would silently turn scanned text
    (or hostile operator input) into a live, evaluated cell — corrupting the
    value and enabling formula injection. Force the string data type instead."""
    cell.value = value
    if cell.data_type == "f":
        cell.data_type = "s"


def _unmerge_within(ws, first: int, last: int) -> None:
    """Drop every merge fully inside [first, last] (avia block demo groupings:
    per-row G:H, vertical C/J merges) so the rows become freely writable."""
    for rng in list(ws.merged_cells.ranges):
        if rng.min_row >= first and rng.max_row <= last:
            ws.unmerge_cells(str(rng))


def _safe_clear(ws, first: int, last: int) -> None:
    """Blank cell values in [first, last] while keeping styling and merges
    (anchor-only writes; merged non-anchor cells are read-only)."""
    for r in range(first, last + 1):
        for c in range(1, LAST_COL + 1):
            cell = ws.cell(r, c)
            if not isinstance(cell, MergedCell):
                cell.value = None


def _copy_style(src, dst) -> None:
    dst.font = copy(src.font)
    dst.border = copy(src.border)
    dst.fill = copy(src.fill)
    dst.alignment = copy(src.alignment)
    dst.protection = copy(src.protection)
    dst.number_format = src.number_format


def _resize_avia(ws, delta: int, style_src: int) -> None:
    """Grow/shrink the avia block by `delta` rows, keeping the rest of the sheet
    consistent. insert_rows/delete_rows move cell values+styles but leave merges
    and formulas pointing at old rows, so we shift both manually around
    SHIFT_PIVOT. Inserted rows are restyled from `style_src`."""
    if delta == 0:
        return

    # 1. detach merges that live at/below the pivot (re-added shifted afterwards)
    below = [(r.min_row, r.min_col, r.max_row, r.max_col)
             for r in ws.merged_cells.ranges if r.min_row >= SHIFT_PIVOT]
    for r1, c1, r2, c2 in below:
        ws.unmerge_cells(start_row=r1, start_column=c1, end_row=r2, end_column=c2)

    # 2. structural move: insert at the summary row, or delete trailing blanks
    if delta > 0:
        ws.insert_rows(AVIA_SUMMARY, delta)
    else:
        ws.delete_rows(AVIA_FIRST + (AVIA_COUNT + delta), -delta)

    # 3. re-add the merges, shifted
    for r1, c1, r2, c2 in below:
        ws.merge_cells(start_row=r1 + delta, start_column=c1,
                       end_row=r2 + delta, end_column=c2)

    # 4. fix every formula row-reference at/below the pivot
    for row in ws.iter_rows():
        for cell in row:
            v = cell.value
            if isinstance(v, str) and v.startswith("="):
                cell.value = _shift_formula(v, SHIFT_PIVOT, delta)

    # 5. style the freshly inserted (blank, unstyled) rows like the block
    if delta > 0:
        height = ws.row_dimensions[style_src].height
        for r in range(AVIA_SUMMARY, AVIA_SUMMARY + delta):
            if height is not None:
                ws.row_dimensions[r].height = height
            for c in range(1, LAST_COL + 1):
                _copy_style(ws.cell(style_src, c), ws.cell(r, c))


def build_report(template: Path, out: Path, tickets: list[dict]) -> dict:
    """Fill `template` with `tickets` (date/route/number/amount dicts), saving to
    `out`. Returns {'rows': written, 'overflow': dropped}."""
    wb = openpyxl.load_workbook(template)
    ws = wb.active

    rows = min(len(tickets), MAX_ROWS)
    overflow = len(tickets) - rows
    eff = max(rows, 1)                 # keep at least one (blank) data row
    delta = eff - AVIA_COUNT

    _unmerge_within(ws, AVIA_FIRST, AVIA_LAST)
    _resize_avia(ws, delta, style_src=AVIA_FIRST)

    new_last = AVIA_FIRST + eff - 1
    summary_row = new_last + 1

    # clear the (resized) avia block and restore the per-row G:H (Toifa) merge.
    # The template's vertical J merges hide unformatted ('General') cells; once
    # unmerged and filled they'd render without thousands separators, so pin the
    # money format on the price/receipt columns of every block row.
    for r in range(AVIA_FIRST, new_last + 1):
        for c in range(1, LAST_COL + 1):
            cell = ws.cell(r, c)
            if not isinstance(cell, MergedCell):
                cell.value = None
        ws.cell(r, COL_PRICE).number_format = MONEY_FMT
        ws.cell(r, COL_RECEIPT).number_format = MONEY_FMT
        ws.merge_cells(start_row=r, start_column=COL_CAT,
                       end_row=r, end_column=COL_CAT + 1)

    for i, t in enumerate(tickets[:rows]):
        r = AVIA_FIRST + i
        ws.cell(r, COL_NUM).value = i + 1
        date = _parse_date(t.get("date", ""))
        if isinstance(date, str):          # unparseable date kept as literal text
            _set_text(ws.cell(r, COL_DATE), date)
        elif date is not None:
            ws.cell(r, COL_DATE).value = date
        if route := (t.get("route") or "").strip():
            _set_text(ws.cell(r, COL_ROUTE), route)
        if number := (t.get("number") or "").strip():
            _set_text(ws.cell(r, COL_TICK), number)
        amount = _to_amount(t["amount"]) if t.get("amount") else None
        if amount is not None and math.isfinite(amount):
            ws.cell(r, COL_PRICE).value = amount
            ws.cell(r, COL_RECEIPT).value = f"=I{r}"   # receipt = ticket price
        ws.cell(r, COL_REFUND).value = 0
        ws.cell(r, COL_RETURNED).value = 0

    # re-point the avia subtotal at the exact, resized block
    ws.cell(summary_row, COL_PRICE).value = f"=SUM(I{AVIA_FIRST}:I{new_last})"
    ws.cell(summary_row, COL_RECEIPT).value = f"=SUM(J{AVIA_FIRST}:J{new_last})"

    # blank out the train + other-expenses demo rows (shifted by the resize)
    for first, last in DEMO_BLOCKS:
        _safe_clear(ws, first + delta, last + delta)

    # openpyxl drops cached formula results on load, so force Excel to recompute
    # every total on open instead of showing blanks until a manual recalc.
    wb.calculation.fullCalcOnLoad = True

    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return {"rows": rows, "overflow": overflow}
