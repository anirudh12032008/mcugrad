#!/usr/bin/env python3
"""Energy per inference from a bench-instrument capture and the firmware's marker GPIO.

Procedure and wiring: docs/ENERGY_PROCEDURE.md. Row schema: results/schema.md (energy.csv).

    python3 bench/energy.py --board rp2040 --runtime mcugrad --model mnist_cnn \\
        --raw results/logs/energy/rp2040_mcugrad_mnist_cnn.csv --instrument ppk2 \\
        --expect-n 1000 --expect-runs 5 --us-median <from the same session's serial log>

The firmware drives the marker pin HIGH right before each timed inference and LOW right after.
A window is [first marker-high sample, first marker-low sample after it]; its energy is the
trapezoid integral of v*i over that interval (v = measured voltage column if the file has one,
else --supply-v). Every number in the output row comes from the raw file; none is typed here.

Raw formats (--format; default follows --instrument):
  generic     header `t_s,i_a[,v_v],marker`: seconds, amperes, volts, marker 0/1. VERIFIED (ours).
  ppk2        nRF Power Profiler export, `Timestamp(ms),Current(uA),D0..D7`. UNVERIFIED against a
              real export: Nordic's docs do not publish the header and none was available to
              check. Columns are found by name and the unit is read from the parenthesised suffix;
              marker is D0 unless --marker-col says otherwise.
  joulescope  `#time,current,voltage,...,<gpi column>`, SI units assumed unless the header carries
              a `(unit)` suffix. UNVERIFIED (the UI's CSV columns vary by version; full-rate CSV
              may need `python -m pyjls export` instead). Marker column: --marker-col, else the
              first of gpi0/gpi/in0/in.
If a real export does not parse, convert it to `generic` (one awk line) rather than editing here.
"""
import argparse
import csv
import datetime
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ["board", "runtime", "model", "n", "runs", "energy_uj_median", "energy_uj_min",
          "energy_uj_max", "power_mw_mean", "supply_v", "instrument", "sample_rate_hz", "commit",
          "date", "log"]
SCALE = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "a": 1.0, "ma": 1e-3, "ua": 1e-6,
         "na": 1e-9, "v": 1.0, "mv": 1e-3}
# format -> (time names, current names, voltage names, marker names, default units t/i/v)
FORMATS = {
    "generic": (("t_s",), ("i_a",), ("v_v",), ("marker",), ("s", "a", "v")),
    "ppk2": (("timestamp",), ("current",), (), ("d0",), ("ms", "ua", "v")),
    "joulescope": (("time",), ("current",), ("voltage",), ("gpi0", "gpi", "in0", "in"),
                   ("s", "a", "v")),
}
DEFAULT_FORMAT = {"ppk2": "ppk2", "joulescope": "joulescope"}


class EnergyError(Exception):
    pass


def _cell(text):
    """`Current(uA)` -> ('current', 'ua'); `#time` -> ('time', '')."""
    m = re.match(r"^#?\s*([^()]*?)\s*(?:\(([^)]*)\))?\s*$", text.replace("µ", "u"))
    return m.group(1).lower(), (m.group(2) or "").strip().lower()


def _columns(header, fmt, marker_col):
    tn, cn, vn, mn, du = FORMATS[fmt]
    cells = [_cell(h) for h in header]
    names = [c[0] for c in cells]

    def find(cands, what, required=True):
        for c in cands:
            if c in names:
                return names.index(c)
        if required:
            raise EnergyError(f"{fmt}: no {what} column among {cands} in header {header}")
        return None

    def scale(idx, default):
        unit = cells[idx][1] or default
        if unit not in SCALE:
            raise EnergyError(f"{fmt}: unknown unit '{unit}' in column '{header[idx]}'")
        return SCALE[unit]

    ti, ci = find(tn, "time"), find(cn, "current")
    vi = find(vn, "voltage", required=False) if vn else None
    mi = find((marker_col.lower(),) if marker_col else mn, "marker")
    return (ti, scale(ti, du[0])), (ci, scale(ci, du[1])), \
        (None if vi is None else (vi, scale(vi, du[2]))), mi


def _rows(path, fmt, marker_col):
    """Stream (t_s, i_a, v_v or None, marker_high) from a raw export."""
    tn = FORMATS[fmt][0]
    with open(path, newline="") as f:
        rd = csv.reader(f)
        cols = None
        for ln, row in enumerate(rd, 1):
            if not row or not "".join(row).strip():
                continue
            if cols is None:
                if any(_cell(c)[0] in tn for c in row):
                    cols = _columns(row, fmt, marker_col)
                continue
            if row[0].lstrip().startswith("#"):
                continue
            (ti, ts), (ci, cs), vc, mi = cols
            try:
                t, i = float(row[ti]) * ts, float(row[ci]) * cs
                v = None if vc is None else float(row[vc[0]]) * vc[1]
                m = float(row[mi]) > 0.5
            except (ValueError, IndexError) as e:
                raise EnergyError(f"{path}:{ln}: unparsable row {row[:6]}: {e}") from None
            yield t, i, v, m
        if cols is None:
            raise EnergyError(f"{path}: no header row naming a {fmt} time column {tn}")


def windows(rows, supply_v):
    """Marker windows -> (list of dicts, rows seen, first t, last t)."""
    out, cur, prev = [], None, False
    n = 0
    t0 = tl = 0.0
    for t, i, v, m in rows:
        if n == 0:
            t0 = t
        n, tl = n + 1, t
        p = (supply_v if v is None else v) * i
        if m and not prev:
            cur = {"t": [t], "p": [p], "v": [supply_v if v is None else v]}
        elif cur is not None:
            cur["t"].append(t)
            cur["p"].append(p)
            cur["v"].append(supply_v if v is None else v)
            if not m:  # falling edge: this sample closes the window
                ts, ps = cur["t"], cur["p"]
                e = sum((ps[k] + ps[k + 1]) / 2 * (ts[k + 1] - ts[k]) for k in range(len(ts) - 1))
                out.append({"energy_j": e, "width_s": ts[-1] - ts[0], "n_high": len(ts) - 1,
                            "v_mean": sum(cur["v"]) / len(cur["v"])})
                cur = None
        prev = m
    if cur is not None:
        raise EnergyError("capture ends with the marker still high: truncated capture")
    return out, n, t0, tl


def summarize(wins, n_rows, t0, tl, expect_n, expect_runs, us_median):
    if not wins:
        raise EnergyError("no marker edges found (marker never went high then low): check the "
                          "marker wiring / --marker-col / that the firmware drives the pin")
    warnings = []
    short = [k for k, w in enumerate(wins) if w["n_high"] < 2]
    if short:
        raise EnergyError(f"{len(short)} window(s) have fewer than 2 marker-high samples "
                          f"(first: #{short[0]}): sample rate too low for this inference time")
    if expect_n is not None and expect_runs is not None and len(wins) != expect_n * expect_runs:
        raise EnergyError(f"found {len(wins)} windows, expected {expect_n}*{expect_runs}="
                          f"{expect_n * expect_runs}: capture incomplete, extra marker edges, or "
                          "wrong --expect-n/--expect-runs")
    widths_us = [w["width_s"] * 1e6 for w in wins]
    med_w = statistics.median(widths_us)
    if us_median is not None and abs(med_w - us_median) > 0.01 * us_median:
        warnings.append(f"median window width {med_w:.1f} us differs from serial us_median "
                        f"{us_median:.1f} by {100 * (med_w / us_median - 1):+.2f}% (limit 1%)")
    energies = [w["energy_j"] * 1e6 for w in wins]
    tot_e, tot_t = sum(w["energy_j"] for w in wins), sum(w["width_s"] for w in wins)
    return {
        "windows": len(wins), "energy_uj_median": statistics.median(energies),
        "energy_uj_min": min(energies), "energy_uj_max": max(energies),
        "power_mw_mean": tot_e / tot_t * 1e3,
        "supply_v": sum(w["v_mean"] for w in wins) / len(wins),
        "sample_rate_hz": round((n_rows - 1) / (tl - t0)),
        "width_us_median": med_w, "width_us_min": min(widths_us), "width_us_max": max(widths_us),
        "warnings": warnings,
    }


def _git_sha():
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def _rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def update_csv(path, row):
    """Replace the row with the same board/runtime/model, else append; header is enforced."""
    rows = []
    if path.exists():
        with open(path, newline="") as f:
            rd = csv.DictReader(f)
            if rd.fieldnames != HEADER:
                raise EnergyError(f"{path}: header {rd.fieldnames} != {HEADER}")
            rows = list(rd)
    key = ("board", "runtime", "model")
    for k, r in enumerate(rows):
        if all(r[c] == row[c] for c in key):
            rows[k] = row
            break
    else:
        rows.append(row)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, HEADER, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--board", required=True)
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--instrument", required=True, choices=["ppk2", "joulescope"])
    ap.add_argument("--format", choices=list(FORMATS), help="default: follows --instrument")
    ap.add_argument("--marker-col", help="marker column name (default per format)")
    ap.add_argument("--supply-v", type=float, default=3.3)
    ap.add_argument("--expect-n", type=int)
    ap.add_argument("--expect-runs", type=int)
    ap.add_argument("--us-median", type=float, help="us_median from the same session's serial log")
    ap.add_argument("--commit", default=None, help="firmware commit (default: git HEAD)")
    ap.add_argument("--date", default=None, help="YYYY-MM-DD (default: today)")
    ap.add_argument("--csv", type=Path, default=ROOT / "results" / "energy.csv")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        fmt = a.format or DEFAULT_FORMAT.get(a.instrument, "generic")
        wins, n_rows, t0, tl = windows(_rows(a.raw, fmt, a.marker_col), a.supply_v)
        s = summarize(wins, n_rows, t0, tl, a.expect_n, a.expect_runs, a.us_median)
        have_expect = a.expect_n is not None and a.expect_runs is not None
        if not have_expect and not a.dry_run:
            raise EnergyError("refusing to write: n and runs unknown, pass --expect-n/--expect-runs"
                              " (the window count cannot be validated otherwise)")
        row = {
            "board": a.board, "runtime": a.runtime, "model": a.model,
            "n": a.expect_n if have_expect else "", "runs": a.expect_runs if have_expect else "",
            "energy_uj_median": f"{s['energy_uj_median']:.3f}",
            "energy_uj_min": f"{s['energy_uj_min']:.3f}",
            "energy_uj_max": f"{s['energy_uj_max']:.3f}",
            "power_mw_mean": f"{s['power_mw_mean']:.3f}", "supply_v": f"{s['supply_v']:.3f}",
            "instrument": a.instrument, "sample_rate_hz": s["sample_rate_hz"],
            "commit": a.commit if a.commit is not None else _git_sha(),
            "date": a.date or datetime.date.today().isoformat(), "log": _rel(a.raw),
        }
        for w in s["warnings"]:
            print(f"warning: {w}", file=sys.stderr)
        if a.dry_run:
            print(",".join(HEADER))
            print(",".join(str(row[c]) for c in HEADER))
            print(f"# {s['windows']} windows, width us min/median/max = {s['width_us_min']:.1f}/"
                  f"{s['width_us_median']:.1f}/{s['width_us_max']:.1f}, format={fmt}")
            return 0
        update_csv(a.csv, row)
        a.raw.with_suffix(".summary.json").write_text(
            json.dumps({"format": fmt, **s}, indent=2) + "\n")
        print(f"wrote {_rel(a.csv)}: {a.board}/{a.runtime}/{a.model} "
              f"median {row['energy_uj_median']} uJ over {s['windows']} windows")
        return 0
    except EnergyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
