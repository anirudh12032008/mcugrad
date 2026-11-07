#!/usr/bin/env python3
"""Fail if a documented number drifted from paper/tables/numbers.tex.

A doc annotates a volatile number as `<!-- macro:NAME -->VALUE` (VALUE = the number immediately
after the comment, commas allowed, e.g. `1,302` or `3.05`). Scans docs/*.md, know/*.md and README.md.

    python3 bench/check_doc_numbers.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MACROS = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", (ROOT / "paper/tables/numbers.tex").read_text()))
ANNOT = re.compile(r"<!--\s*macro:(\w+)\s*-->\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)")


def main() -> int:
    bad, n = [], 0
    for f in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), *sorted((ROOT / "know").glob("*.md"))]:
        for i, line in enumerate(f.read_text().splitlines(), 1):
            for name, val in ANNOT.findall(line):
                n += 1
                if name not in MACROS:
                    bad.append(f"{f.relative_to(ROOT)}:{i}: unknown macro {name}")
                elif MACROS[name] != val:
                    bad.append(f"{f.relative_to(ROOT)}:{i}: {name} doc={val} numbers.tex={MACROS[name]}")
    print("\n".join(bad) or f"check_doc_numbers: {n} annotated numbers match numbers.tex")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
