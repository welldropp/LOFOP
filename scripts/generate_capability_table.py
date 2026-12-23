#!/usr/bin/env python3
"""Print the table of what each model family can do, or write it into the docs.

::

    python scripts/generate_capability_table.py                    # print it
    python scripts/generate_capability_table.py --write            # README.md, SDK_BOOK.md
    python scripts/generate_capability_table.py --check            # fail when out of date

The table comes from :data:`lofop.capabilities.FAMILIES`; it replaces the text
between ``<!-- capabilities:start -->`` and ``<!-- capabilities:end -->``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lofop.capabilities import capability_table  # noqa: E402

START, END = "<!-- capabilities:start -->", "<!-- capabilities:end -->"
FILES = ("README.md", "SDK_BOOK.md")


def embed(text: str, table: str) -> str:
    """``text`` with its capability block replaced by ``table``."""
    before, rest = text.split(START, 1)
    after = rest.split(END, 1)[1]
    return f"{before}{START}\n{table}{END}{after}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--write", action="store_true", help="update the docs")
    parser.add_argument("--check", action="store_true", help="fail when the docs are out of date")
    args = parser.parse_args(argv)
    if not (args.write or args.check):
        sys.stdout.write(capability_table())
        return 0
    stale = []
    for name in FILES:
        current = (ROOT / name).read_text(encoding="utf-8")
        updated = embed(current, capability_table())
        if updated != current:
            stale.append(name)
            if args.write:
                (ROOT / name).write_text(updated, encoding="utf-8")
                print(f"updated {name}")
    if stale and args.check:
        print("capability table out of date in: " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
