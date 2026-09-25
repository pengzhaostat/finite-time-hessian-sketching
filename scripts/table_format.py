"""Bold the best iteration count among comparable cells of a generated table.

A cell is comparable when it reports a full-success mean: ``4.7 [4--5]``, ``$12.0\\!\\pm\\!0.0$``,
``56.0`` or ``1,125``. Misses (``no hit``, ``$>120$``, ``--``), partial successes (``1/3 hit``,
``14.0 (2/3)``) and methods not run (``\\textemdash``) never count, and ties are all bold. Presentation
only: the numbers themselves are unchanged.
"""
from __future__ import annotations

import re

RULE = ("Bold marks the smallest mean iteration count among the comparable cells of a column or row; "
        "misses, partial successes and methods not run are never bold.")
_NUMBER = re.compile(r"[0-9][0-9,]*(?:\.[0-9]+)?")


def mean_value(cell: str) -> float | None:
    """The leading mean of a comparable cell, or None."""
    text = cell.strip()
    if not text or "hit" in text or "/3" in text or text.startswith(("$>", "--", "\\textemdash")):
        return None
    match = _NUMBER.match(text.lstrip("$").lstrip())
    return float(match.group(0).replace(",", "")) if match else None


def bold(cell: str) -> str:
    text = cell.strip()
    if text.startswith("$") and text.endswith("$"):
        return "$" + _NUMBER.sub(lambda m: r"\mathbf{" + m.group(0) + "}", text[1:-1]) + "$"
    return r"\textbf{" + text + "}"


def bold_best(cells: list[str]) -> list[str]:
    """Bold every cell attaining the smallest mean among the comparable cells of one group."""
    values = [mean_value(c) for c in cells]
    eligible = [v for v in values if v is not None]
    if not eligible:
        return list(cells)
    best = min(eligible)
    return [bold(c) if v is not None and v == best else c for c, v in zip(cells, values)]


def bold_rows(rows: list[list[str]], first: int) -> list[list[str]]:
    """Bold per row, comparing the cells from index ``first`` on."""
    return [row[:first] + bold_best(row[first:]) for row in rows]


def bold_columns(rows: list[list[str]], first: int) -> list[list[str]]:
    """Bold per column, comparing the cells from index ``first`` on across all rows."""
    width = len(rows[0])
    columns = {j: bold_best([row[j] for row in rows]) for j in range(first, width)}
    return [row[:first] + [columns[j][i] for j in range(first, width)] for i, row in enumerate(rows)]
