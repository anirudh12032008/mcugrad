"""JSONL run logger. First line is a header with run metadata; each `log()` is one line."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any


def git_sha() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


class RunLogger:
    def __init__(self, path: str, meta: dict[str, Any] | None = None) -> None:
        meta = dict(meta or {})
        meta.setdefault("git", git_sha())
        meta.setdefault("argv", sys.argv)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._f = open(path, "a", encoding="utf-8")
        self._write({"header": True, "meta": meta})

    def _write(self, d: dict[str, Any]) -> None:
        self._f.write(json.dumps({"ts": time.time(), **d}) + "\n")
        self._f.flush()

    def log(self, **kv: Any) -> None:
        self._write(kv)

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> RunLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read_log(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
