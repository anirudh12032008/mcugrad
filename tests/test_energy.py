"""bench/energy.py: marker-window energy integration, checks, idempotent CSV update."""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import energy  # noqa: E402

DT = 1e-5  # 100 kS/s
# Windows of 200 / 300 / 100 marker-high samples at 10 mA, 1 mA idle between. A window is
# [first high sample, first low sample] (see energy.py), so the sample that sees the marker fall
# carries the in-window current here and each window spans n_high * DT: 2 ms, 3 ms, 1 ms.
WINDOWS = [200, 300, 100]
I_ON, I_IDLE, V = 10e-3, 1e-3, 3.3


def _samples(windows, v):
    """Rows (t, i, v, marker)."""
    k = 0
    for w in [0, *windows]:
        for _ in range(50):
            yield k * DT, I_IDLE, v, 0
            k += 1
        for _ in range(w):
            yield k * DT, I_ON, v, 1
            k += 1
        if w:
            yield k * DT, I_ON, v, 0  # the falling-edge sample
            k += 1
    for _ in range(50):
        yield k * DT, I_IDLE, v, 0
        k += 1


def _write(path: Path, fmt: str, windows=WINDOWS, v=V, with_v=False):
    rows = list(_samples(windows, v))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        if fmt == "generic":
            w.writerow(["t_s", "i_a", *(["v_v"] if with_v else []), "marker"])
            for t, i, vv, m in rows:
                w.writerow([f"{t:.8f}", f"{i:.9f}", *([f"{vv:.4f}"] if with_v else []), m])
        elif fmt == "ppk2":
            w.writerow(["Timestamp(ms)", "Current(uA)", *[f"D{k}" for k in range(8)]])
            for t, i, _, m in rows:
                w.writerow([f"{t * 1e3:.5f}", f"{i * 1e6:.4f}", m, *([0] * 7)])
        else:  # joulescope
            f.write("# exported by a test\n")
            w.writerow(["#time", "current", "voltage", "power", "gpi0"])
            for t, i, vv, m in rows:
                w.writerow([f"{t:.8f}", f"{i:.9f}", f"{vv:.4f}", f"{i * vv:.9f}", m])
    return path


def _uj(n_high, v=V):
    return I_ON * v * (n_high * DT) * 1e6


def _argv(raw, out, fmt, *extra, model="m"):
    return ["--board", "rp2040", "--runtime", "mcugrad", "--model", model, "--raw", str(raw),
            "--instrument", "joulescope" if fmt == "joulescope" else "ppk2", "--format", fmt,
            "--csv", str(out), "--date", "2026-01-01", "--commit", "abc1234", *extra]


def _run(tmp_path, fmt, *extra, windows=WINDOWS):
    raw = _write(tmp_path / "raw.csv", fmt, windows)
    out = tmp_path / "energy.csv"
    return energy.main(_argv(raw, out, fmt, *extra)), out


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("fmt", ["generic", "ppk2", "joulescope"])
def test_energies_exact(tmp_path, fmt):
    extra = ["--expect-n", "3", "--expect-runs", "1"]
    if fmt == "ppk2":
        extra += ["--supply-v", "3.3"]
    rc, out = _run(tmp_path, fmt, *extra)
    assert rc == 0
    (row,) = _rows(out)
    assert list(row) == energy.HEADER
    assert float(row["energy_uj_median"]) == pytest.approx(66.0, rel=1e-6)
    assert float(row["energy_uj_min"]) == pytest.approx(33.0, rel=1e-6)
    assert float(row["energy_uj_max"]) == pytest.approx(99.0, rel=1e-6)
    assert float(row["power_mw_mean"]) == pytest.approx(33.0, rel=1e-6)
    assert float(row["supply_v"]) == pytest.approx(3.3)
    assert int(row["sample_rate_hz"]) == pytest.approx(100000, rel=1e-3)
    got = (row["n"], row["runs"], row["commit"], row["date"])
    assert got == ("3", "1", "abc1234", "2026-01-01")
    assert row["log"] == str(tmp_path / "raw.csv")  # outside the repo: kept as given


def test_voltage_column_beats_supply_flag(tmp_path):
    raw = _write(tmp_path / "v.csv", "generic", windows=[200], v=3.0, with_v=True)
    out = tmp_path / "e.csv"
    rc = energy.main(_argv(raw, out, "generic", "--supply-v", "3.3",
                           "--expect-n", "1", "--expect-runs", "1"))
    assert rc == 0
    (row,) = _rows(out)
    assert float(row["energy_uj_median"]) == pytest.approx(60.0, rel=1e-6)  # 10 mA * 3.0 V * 2 ms
    assert float(row["supply_v"]) == pytest.approx(3.0)


def test_window_count_mismatch_is_error(tmp_path):
    rc, out = _run(tmp_path, "generic", "--expect-n", "2", "--expect-runs", "2")
    assert rc != 0 and not out.exists()


def test_refuses_write_without_expectations(tmp_path):
    rc, out = _run(tmp_path, "generic")
    assert rc != 0 and not out.exists()


def test_dry_run_prints_row_and_writes_nothing(tmp_path, capsys):
    rc, out = _run(tmp_path, "generic", "--dry-run")
    assert rc == 0
    assert not out.exists() and not (tmp_path / "raw.summary.json").exists()
    assert "energy_uj_median" in capsys.readouterr().out


def test_width_check_vs_us_median(tmp_path):
    # median window is 200 high samples -> 2000 us
    extra = ["--expect-n", "3", "--expect-runs", "1"]
    assert _run(tmp_path, "generic", *extra, "--us-median", "2010")[0] == 0
    assert json.loads((tmp_path / "raw.summary.json").read_text())["warnings"] == []
    assert _run(tmp_path, "generic", *extra, "--us-median", "2500")[0] == 0  # warning only
    warnings = json.loads((tmp_path / "raw.summary.json").read_text())["warnings"]
    assert any("us_median" in w for w in warnings)


def test_idempotent_replace_keeps_other_rows(tmp_path):
    out = tmp_path / "energy.csv"
    one = ["--expect-n", "3", "--expect-runs", "1"]
    raw = _write(tmp_path / "raw.csv", "generic")
    assert energy.main(_argv(raw, out, "generic", *one)) == 0
    assert energy.main(_argv(raw, out, "generic", *one)) == 0
    assert len(_rows(out)) == 1
    raw2 = _write(tmp_path / "raw2.csv", "generic", windows=[200])
    assert energy.main(_argv(raw2, out, "generic", "--expect-n", "1", "--expect-runs", "1",
                             model="other")) == 0
    raw3 = _write(tmp_path / "raw3.csv", "generic", windows=[200, 200, 200])
    assert energy.main(_argv(raw3, out, "generic", *one)) == 0
    rows = {r["model"]: r for r in _rows(out)}
    assert set(rows) == {"m", "other"}
    assert float(rows["m"]["energy_uj_median"]) == pytest.approx(66.0, rel=1e-6)
    assert rows["m"]["log"] == str(raw3)


def _bad(tmp_path, body):
    raw = tmp_path / "bad.csv"
    raw.write_text("t_s,i_a,marker\n" + "".join(
        f"{k * DT:.6f},0.01,{m}\n" for k, m in enumerate(body)))
    return energy.main(_argv(raw, tmp_path / "e.csv", "generic", "--dry-run"))


def test_no_marker_edges_fails(tmp_path, capsys):
    assert _bad(tmp_path, [0] * 50) != 0
    assert "no marker" in capsys.readouterr().err


def test_single_sample_window_fails(tmp_path):
    assert _bad(tmp_path, [0, 0, 1, 0, 0]) != 0


def test_truncated_capture_fails(tmp_path):
    assert _bad(tmp_path, [0, 0, 1, 1, 1, 1]) != 0
