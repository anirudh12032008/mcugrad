"""EmuRatioMin/Max must come from the unrounded instruction ratio (not the 2-dp macro string)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bench import make_tables as mt  # noqa: E402


def _row(rt, n):
    return {"isa": "armv6m", "runtime": rt, "model": "m", "instr_median": str(n),
            "logits_identical_vs_host": "1/1"}


def test_ratio_min_not_double_rounded(tmp_path, monkeypatch):
    monkeypatch.setattr(mt, "TABLES", tmp_path)
    (tmp_path / "numbers.tex").write_text("")
    # 49151339 / 16101414 = 3.0525: prints 3.05 at 2 dp, but is 3.1 (not 3.0) at 1 dp
    mt.emulated_numbers([_row("mcugrad", 16101414), _row("tflm", 49151339)])
    out = (tmp_path / "numbers.tex").read_text()
    assert r"\EmuArmRatioM}{3.05}" in out
    assert r"\EmuRatioMin}{3.1}" in out
