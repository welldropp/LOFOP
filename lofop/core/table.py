"""Box-drawn summary tables in the layout of Keras 3's ``model.summary()``.

Torch-free: :func:`render_summary_table` lays out rows that callers have
already measured, so the PyTorch summary (:mod:`lofop.utils.model_summary`)
and the torch-free ONNX summary (:class:`lofop.api.OnnxModel`) print the
same table::

    Model: "lofop-n" (detect, input: (1, 3, 640, 640), device: cpu, fused: no)
    ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
    ┃ Layer (type)              ┃ Output Shape           ┃       Param # ┃
    ┡━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
    │ backbone (RidgeNetV2)     │ [(None, 32, 80, 80),   │       722,144 │
    │                           │  (None, 64, 40, 40)]   │               │
    ├───────────────────────────┼────────────────────────┼───────────────┤
    │ neck (DeltaFusionV2)      │ ...                    │       567,040 │
    └───────────────────────────┴────────────────────────┴───────────────┘
     Total params: 1,785,567 (6.81 MB)

With ``ascii=True`` the borders become ``=`` and ``-`` lines, for terminals
and log files that cannot show box-drawing characters.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Any, TextIO

__all__ = [
    "DEFAULT_COLUMNS",
    "format_bytes",
    "render_summary_table",
    "stream_supports_unicode",
]

# Header and minimum content width of each column (Keras 3's defaults);
# a column grows to fit its longest line.
DEFAULT_COLUMNS: tuple[tuple[str, int], ...] = (
    ("Layer (type)", 31), ("Output Shape", 22), ("Param #", 13),
)
_RIGHT_ALIGNED = frozenset({"Param #"})

# Box-drawing characters: (left, fill, joint, right) for each kind of line.
_UNICODE = {
    "top": ("┏", "━", "┳", "┓"),
    "header": ("┃", " ", "┃", "┃"),
    "under_header": ("┡", "━", "╇", "┩"),
    "row": ("│", " ", "│", "│"),
    "between": ("├", "─", "┼", "┤"),
    "bottom": ("└", "─", "┴", "┘"),
}


def format_bytes(size: float) -> str:
    """``1536`` -> ``"1.50 KB"``: two decimals in 1024-based units, as Keras prints."""
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    raise AssertionError("unreachable")


def stream_supports_unicode(stream: TextIO | None = None) -> bool:
    """Whether ``stream`` (default ``sys.stdout``) can print box-drawing characters."""
    stream = stream if stream is not None else sys.stdout
    encoding = getattr(stream, "encoding", None) or "ascii"
    try:
        "┏━┳┓┃┡╇┩│├─┼┤└┴┘".encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def render_summary_table(
    title: str,
    rows: Sequence[Sequence[Sequence[str] | str]],
    footer: Sequence[str] = (),
    *,
    columns: Sequence[tuple[str, int]] = DEFAULT_COLUMNS,
    ascii: bool = False,
) -> str:
    """Lay out a Keras-3-style summary table.

    Args:
        title: The first line, printed as is (``Model: "..." (...)``).
        rows: One entry per table row, one cell per column. A cell is a
            string or a sequence of strings for a cell that spans several
            lines (a list of output shapes).
        footer: Lines printed under the table, each indented by one space.
        columns: ``(header, minimum width)`` per column. ``Param #`` and any
            header in the right-aligned set are right-aligned.
        ascii: Draw the borders with ``=`` and ``-`` instead of Unicode
            box characters.
    """
    cells = [[_lines(cell) for cell in row] for row in rows]
    widths = []
    for index, (header, minimum) in enumerate(columns):
        longest = max((len(line) for row in cells for line in row[index]), default=0)
        widths.append(max(minimum, len(header), longest))
    right = [header in _RIGHT_ALIGNED for header, _ in columns]

    def text_line(parts: Sequence[str], left: str, joint: str, end: str) -> str:
        padded = [
            f" {part.rjust(width) if align else part.ljust(width)} "
            for part, width, align in zip(parts, widths, right)
        ]
        return left + joint.join(padded) + end

    headers = [header for header, _ in columns]
    out = [title]
    if ascii:
        total = sum(widths) + 3 * len(widths) - 1
        out.append("=" * total)
        out.append(text_line(headers, "", " ", "").rstrip())
        out.append("=" * total)
        for index, row in enumerate(cells):
            if index:
                out.append("-" * total)
            out.extend(line.rstrip() for line in _row_lines(row, text_line, "", " ", ""))
        out.append("=" * total)
    else:
        def rule(kind: str) -> str:
            left, fill, joint, end = _UNICODE[kind]
            return left + joint.join(fill * (width + 2) for width in widths) + end

        out.append(rule("top"))
        out.append(text_line(headers, *_edges("header")))
        out.append(rule("under_header"))
        for index, row in enumerate(cells):
            if index:
                out.append(rule("between"))
            out.extend(_row_lines(row, text_line, *_edges("row")))
        out.append(rule("bottom"))
    out.extend(f" {line}" for line in footer)
    return "\n".join(out)


def _edges(kind: str) -> tuple[str, str, str]:
    left, _, joint, end = _UNICODE[kind]
    return left, joint, end


def _lines(cell: Any) -> list[str]:
    if isinstance(cell, str):
        return [cell]
    return [str(line) for line in cell] or [""]


def _row_lines(row: list[list[str]], text_line: Any, left: str, joint: str,
               end: str) -> list[str]:
    height = max(len(cell) for cell in row)
    return [
        text_line([cell[i] if i < len(cell) else "" for cell in row], left, joint, end)
        for i in range(height)
    ]
