#!/usr/bin/env python3
"""Render paper/main.tex to Markdown without a TeX engine (stdlib only).

Expands \\input, substitutes the generated \\newcommand macros, turns booktabs tabulars
into pipe tables, and strips the remaining markup. Good enough to read and review the
text; it is not a typesetter. Usage: python3 bench/tex2md.py [paper/main.tex] [out.md]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper" / "main.tex"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "paper" / "build" / "main.md"
PAPER = SRC.parent


def expand_inputs(s: str) -> str:
    def sub(m: re.Match[str]) -> str:
        p = PAPER / (m.group(1) + ".tex")
        return p.read_text() if p.exists() else f"[missing {m.group(1)}]"
    return re.sub(r"\\input\{([^}]+)\}", sub, s)


def macros(s: str) -> dict[str, str]:
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", s))


def tabular(m: re.Match[str]) -> str:
    body = m.group(1)
    rows = [r.strip() for r in body.split(r"\\") if r.strip() and not r.strip().startswith("\\")]
    rows = [re.sub(r"\\(top|mid|bottom)rule", "", r).strip() for r in rows]
    rows = [r for r in rows if r]
    cells = [[c.strip() for c in r.split("&")] for r in rows]
    if not cells:
        return ""
    w = max(len(r) for r in cells)
    cells = [r + [""] * (w - len(r)) for r in cells]
    out = ["| " + " | ".join(cells[0]) + " |", "|" + "---|" * w]
    out += ["| " + " | ".join(r) + " |" for r in cells[1:]]
    return "\n" + "\n".join(out) + "\n"


def render(s: str) -> str:
    s = expand_inputs(s)
    m = macros(s)
    s = re.sub(r"\\newcommand\{\\\w+\}\{[^}]*\}\n?", "", s)
    s = re.sub(r"(?<!\\)%[^\n]*", "", s)  # comments
    for k in sorted(m, key=len, reverse=True):
        s = re.sub(rf"\\{k}(?![A-Za-z])", m[k], s)
    s = s.replace("\\ ", " ")  # control space after a macro or "vs.\\"
    s = s[s.find(r"\begin{document}") + len(r"\begin{document}"):]
    s = s.replace(r"\maketitle", "")
    s = re.sub(r"\\title\{(.*?)\}\n", lambda x: "# " + " ".join(x.group(1).split()) + "\n", s, flags=re.S)
    s = re.sub(r"\\author\{.*?\}\n\n", "", s, flags=re.S)
    s = re.sub(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", r"## Abstract\1", s, flags=re.S)
    s = re.sub(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", r"**Keywords:**\1", s, flags=re.S)
    s = re.sub(r"\\section\{(.*?)\}", r"## \1", s)
    s = re.sub(r"\\subsection\{(.*?)\}", r"### \1", s)
    s = re.sub(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", tabular, s, flags=re.S)
    s = re.sub(r"\\caption\{(.*?)\}", lambda x: "**" + " ".join(x.group(1).split()) + "**", s, flags=re.S)
    s = re.sub(r"\\figorpending\{(\w+)\}\{[^}]*\}", r"*[figure: results/figures/\1.pdf]*", s)
    s = re.sub(r"\\resizebox\{[^}]*\}\{[^}]*\}\{", "", s)
    s = re.sub(r"\\label\{[^}]*\}", "", s)
    s = re.sub(r"\\(ref|eqref)\{(?:tab|fig|sec):([^}]*)\}", r"[\2]", s)
    s = re.sub(r"~?\\cite\{([^}]*)\}", r" [\1]", s)
    s = re.sub(r"\\(begin|end)\{(table|figure|itemize|center)\}(\[[^\]]*\])?", "", s)
    s = re.sub(r"\\centering", "", s)
    s = re.sub(r"\\item\s*", "- ", s)
    s = re.sub(r"\\(textbf|emph)\{([^}]*)\}", r"**\2**", s)
    s = re.sub(r"\\texttt\{([^}]*)\}", r"`\1`", s)
    s = re.sub(r"\\(bibliographystyle|bibliography)\{[^}]*\}", "", s)
    s = s.replace(r"\end{document}", "")
    s = s.replace(r"\$", "\x00").replace(r"\_", "_").replace(r"\%", "%").replace(r"\&", "&").replace(r"\,", " ").replace("~", " ")
    s = s.replace("``", '"').replace("''", '"').replace("---", " -- ").replace("--", "-")
    s = re.sub(r"\$([^$]*)\$", r"\1", s).replace("\x00", "$")
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip() + "\n"


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(SRC.read_text()))
    print(f"wrote {OUT} ({len(OUT.read_text().split())} words)")
