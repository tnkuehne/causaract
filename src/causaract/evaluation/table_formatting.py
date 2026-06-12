"""Formatting helpers for generated evaluation tables."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypeGuard


@dataclass(frozen=True)
class WinnerColumn:
    """Definition of one comparable table column."""

    value_key: str
    tex_key: str
    markdown_key: str | None = None
    direction: Literal["higher", "lower"] = "higher"


def add_winner_bold(
    rows: list[dict[str, Any]],
    columns: list[WinnerColumn],
    *,
    tolerance: float = 1e-12,
) -> list[dict[str, Any]]:
    """Return rows with winning comparable cells wrapped in bold markup."""
    formatted_rows = [row.copy() for row in rows]
    for column in columns:
        values = [
            float(row[column.value_key])
            for row in formatted_rows
            if _is_numeric(row.get(column.value_key))
        ]
        if not values:
            continue

        winning_value = max(values) if column.direction == "higher" else min(values)
        for row in formatted_rows:
            value = row.get(column.value_key)
            if not _is_numeric(value):
                continue
            if abs(float(value) - winning_value) > tolerance:
                continue
            row[column.tex_key] = _tex_bold(str(row[column.tex_key]))
            if column.markdown_key is not None:
                row[column.markdown_key] = _markdown_bold(str(row[column.markdown_key]))
    return formatted_rows


def _is_numeric(value: object) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _tex_bold(value: str) -> str:
    return rf"\textbf{{{value}}}"


def _markdown_bold(value: str) -> str:
    return f"**{value}**"
