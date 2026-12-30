"""A small column table. Values stay text until a test asks for numbers."""

from __future__ import annotations

import csv
import hashlib
import io
import math

MISSING = {"", "na", "n/a", "nan", "null", "none", "."}


def is_missing(v: str) -> bool:
    return v.strip().lower() in MISSING


def number(v: str) -> float | None:
    """The finite number in ``v``, or None when it is missing or not a number."""
    if is_missing(v):
        return None
    try:
        x = float(v)
    except ValueError:
        return None
    if "_" in v:  # Python reads 1_2 as 12, but in data it is a label
        return None
    return x if math.isfinite(x) else None


class Table:
    def __init__(self, columns: list[str], rows: list[list[str]]):
        self.columns, self.rows = columns, rows
        self._at = {c: i for i, c in enumerate(columns)}

    @classmethod
    def parse(cls, text: str) -> Table:
        reader = csv.reader(io.StringIO(text.removeprefix("\ufeff"), newline=""))
        try:
            lines = [r for r in reader if any(c.strip() for c in r)]
        except csv.Error as e:
            raise ValueError(f"The CSV cannot be read near line {reader.line_num}: {e}") from e
        if len(lines) < 2:
            raise ValueError("The file needs a header line and at least one row.")
        head = [c.strip() for c in lines[0]]
        if "" in head or len(set(head)) != len(head):
            raise ValueError("Every column needs its own name in the header line.")
        for n, r in enumerate(lines[1:], 2):
            if len(r) != len(head):
                raise ValueError(f"Row {n} has {len(r)} values, but the header has {len(head)} columns.")
        return cls(head, [[c.strip() for c in r] for r in lines[1:]])

    def text(self) -> str:
        out = io.StringIO(newline="")
        w = csv.writer(out, lineterminator="\n")
        w.writerow(self.columns)
        w.writerows(self.rows)
        return out.getvalue()

    def sha256(self) -> str:
        return hashlib.sha256(self.text().encode()).hexdigest()

    def __len__(self) -> int:
        return len(self.rows)

    def __contains__(self, column: str) -> bool:
        return column in self._at

    def col(self, name: str) -> list[str]:
        i = self._at[name]
        return [r[i] for r in self.rows]

    def take(self, keep) -> Table:
        return Table(self.columns, [r for r, k in zip(self.rows, keep, strict=True) if k])

    def stray_text(self) -> dict[str, str]:
        """Columns that are mostly numbers but not only, with one of the cells that is not."""
        out = {}
        for c in self.columns:
            v = [x for x in self.col(c) if not is_missing(x)]
            text = [x for x in v if number(x) is None]
            if text and len(text) <= len(v) / 5:
                out[c] = text[0]
        return out

    def describe(self) -> list[dict]:
        out = []
        for c in self.columns:
            v = [x for x in self.col(c) if not is_missing(x)]
            nums = [number(x) for x in v]
            d = {"column": c, "missing": len(self) - len(v)}
            if v and all(x is not None for x in nums):
                d |= {"type": "number", "min": min(nums), "mean": sum(nums) / len(nums), "max": max(nums)}
            else:
                d["type"] = "text"
            levels = sorted(set(v))
            d["distinct"] = len(levels)
            if len(levels) <= 8:
                d["levels"] = levels
            out.append(d)
        return out
