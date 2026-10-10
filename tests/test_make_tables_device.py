"""Device-latency / accuracy / stack / energy macros: real numbers when device.csv has them,
\\todo{MEASURE} while a cell is PENDING DEVICE; the generator is idempotent."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bench import make_tables as mt  # noqa: E402

HDR = ("board,runtime,model,quant,fusion,planner,n,acc,cycles_median,us_median,arena_bytes,"
       "static_ram_bytes,flash_bytes,stack_bytes,clock_hz\n")
P = "PENDING DEVICE"
TODO = r"\todo{MEASURE}"
TODO_DEF = r"\AtBeginDocument{\providecommand{\todo}[1]{\textbf{[#1]}}}"
ENERGY_HDR = ("board,runtime,model,n,runs,energy_uj_median,energy_uj_min,energy_uj_max,power_mw_mean,"
              "supply_v,instrument,sample_rate_hz,commit,date,log\n")
MEAS = [
    "rp2040,mcugrad,mnist_cnn,int8,on,on,100,0.9912,1500000,12000,7840,23880,838112,2048,125000000",
    f"rp2040,tflm,mnist_cnn,int8,on,on,100,0.9900,3000000,24000,{P},66536,961368,4096,125000000",
]
PEND = f"rp2040,mcugrad,mnist_cnn,int8,on,on,{P},{P},{P},{P},7840,23880,838112,{P},{P}"


COLS = HDR.strip().split(",") + ["correct", "us_run_medians", "out_hash", "stack_infer_bytes",
                                 "clock_measured_khz", "harness_version"]
HDR2 = ",".join(COLS) + "\n"


def drow(board, runtime, model, fusion="on", **kw):
    """A full device.csv row (all PENDING DEVICE unless overridden) as a dict."""
    r = {c: P for c in COLS}
    r.update(board=board, runtime=runtime, model=model, quant="int8", fusion=fusion, planner="on")
    alias = {"us": "us_median", "runs": "us_run_medians", "static": "static_ram_bytes",
             "stack": "stack_bytes", "hash": "out_hash", "runs_eq": "out_hash_runs_equal"}
    r.update({alias.get(k, k): str(v) for k, v in kw.items()})
    return r


def _csv(r):
    return ",".join(r[c] for c in COLS)


def _setup(base, device_rows, energy_rows=(), hdr=HDR):
    res, tab = base / "results", base / "tables"
    res.mkdir(parents=True), tab.mkdir()
    (res / "device.csv").write_text(hdr + "".join(r + "\n" for r in device_rows))
    (res / "energy.csv").write_text(ENERGY_HDR + "".join(r + "\n" for r in energy_rows))
    (tab / "numbers.tex").write_text("% generated\n")
    return res, tab


def _run(base, monkeypatch, device_rows, energy_rows=(), hdr=HDR):
    res, tab = _setup(base, device_rows, energy_rows, hdr)
    monkeypatch.setattr(mt, "RESULTS", res)
    monkeypatch.setattr(mt, "TABLES", tab)
    mt.device_numbers()
    return (tab / "numbers.tex").read_text()


def test_measured_values_exact(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, MEAS)
    for line in (r"\DevRpMcugradMnistCnnUsMedian}{12,000}", r"\DevRpMcugradMnistCnnMsMedian}{12.0}",
                 r"\DevRpMcugradMnistCnnAcc}{99.12}",
                 r"\DevRpMcugradMnistCnnN}{100}", r"\DevRpMcugradMnistCnnStackBytes}{2,048}",
                 r"\DevRpMcugradMnistCnnClockMhz}{125}", r"\DevRpMcugradMnistCnnArenaKb}{8}",
                 r"\DevRpTflmMnistCnnUsMedian}{24,000}",
                 r"\DevLatRatioRpTflmMnistCnn}{2.00}",
                 r"\DevPeakRamRpMcugradMnistCnn}{25}",  # (23880 + 2048) / 1024 KiB, integer like StaticRamKb
                 r"\DevRowsMeasured}{2}", r"\DevRowsTotal}{2}"):
        assert line in out, line
    assert r"\DevRpTflmMnistCnnArenaKb}{" + TODO + "}" in out  # PENDING arena
    assert "CyclesMedian" not in out  # RP2040 has no DWT: cycles are derived from the us timer, no macro


def test_pending_is_todo(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, [
        PEND,
        f"rp2040,mcugrad,mnist_cnn,int8,off,on,{P},{P},{P},{P},12544,28584,840032,{P},{P}",
        f"rp2040,tflm,mnist_cnn,int8,on,on,{P},{P},{P},{P},{P},66536,961368,{P},{P}",
    ])
    for f in ("UsMedian", "MsMedian", "Acc", "N", "StackBytes", "ClockMhz"):
        assert r"\DevRpMcugradMnistCnn" + f + "}{" + TODO + "}" in out, f
        assert r"\DevRpMcugradMnistCnnNofuse" + f + "}{" + TODO + "}" in out, f
    assert "CyclesMedian" not in out
    assert r"\DevLatRatioRpTflmMnistCnn}{" + TODO + "}" in out
    assert r"\DevPeakRamRpMcugradMnistCnn}{" + TODO + "}" in out
    assert r"\DevRowsMeasured}{0}" in out and r"\DevRowsTotal}{3}" in out
    assert r"\DevRpMcugradMnistCnnFlashKb}{818}" in out  # static fields still print


def test_energy_todo_then_value(tmp_path, monkeypatch):
    out = _run(tmp_path / "a", monkeypatch, [PEND])
    assert r"\EnergyRpMcugradMnistCnnUj}{" + TODO + "}" in out
    assert r"\EnergyRpMcugradMnistCnnMw}{" + TODO + "}" in out
    e = "rp2040,mcugrad,mnist_cnn,100,5,812.4,790.1,840.0,66.5,3.3,Nordic PPK2,100000,abc1234,2026-10-10,x.csv"
    out = _run(tmp_path / "b", monkeypatch, [PEND], [e])
    assert r"\EnergyRpMcugradMnistCnnUj}{812}" in out
    assert r"\EnergyRpMcugradMnistCnnMw}{66.5}" in out


def test_generator_idempotent_and_single_providecommand(tmp_path):
    res, tab = _setup(tmp_path, MEAS)
    cmd = [sys.executable, str(ROOT / "bench" / "make_tables.py"), str(res), str(tab)]
    outs = []
    for _ in range(2):
        subprocess.run(cmd, check=True, capture_output=True, cwd=ROOT)
        outs.append({p.name: p.read_bytes() for p in tab.glob("*.tex")})
    assert outs[0] == outs[1]
    nums = (tab / "numbers.tex").read_text()
    assert nums.count(TODO_DEF) == 1
    lat = (tab / "device_latency.tex").read_text()
    assert "Latency (ms) & Acc (\\%) & Stack (B)" in lat
    assert "---" not in lat


def test_val_accepts_only_plain_decimals():
    ok = lambda v: v * 2  # noqa: E731
    for good in ("0", "12", "12.5", "0.9912", "1500000"):
        assert mt._val(good, lambda v: f"{v:g}") != TODO, good
    for bad in ("nan", "inf", "-inf", "NaN", "-1", "1e5", "", " 5", "5 ", "5.", ".5", "0x10", "1,000",
                "PENDING DEVICE", None, "\u0663"):
        assert mt._val(bad, ok) == TODO, bad


def test_nan_inf_cells_are_todo_not_numbers(tmp_path, monkeypatch):
    row = "rp2040,mcugrad,mnist_cnn,int8,on,on,100,nan,inf,12000,7840,23880,838112,nan,125000000"
    out = _run(tmp_path, monkeypatch, [row])
    assert r"\DevRpMcugradMnistCnnAcc}{" + TODO + "}" in out
    assert r"\DevRpMcugradMnistCnnStackBytes}{" + TODO + "}" in out
    assert r"\DevPeakRamRpMcugradMnistCnn}{" + TODO + "}" in out


def test_cycles_median_only_for_esp32s3(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, [
        "rp2040,mcugrad,mnist_cnn,int8,on,on,100,0.99,1500000,12000,7840,23880,838112,2048,125000000",
        "esp32s3,mcugrad,mnist_cnn,int8,on,on,100,0.99,2400000,10000,7840,29956,989967,3000,240000000"])
    assert r"\DevEspMcugradMnistCnnCyclesMedian}{2,400,000}" in out
    assert "DevRpMcugradMnistCnnCyclesMedian" not in out


def test_lat_ratio_is_inconclusive_text_when_run_ranges_overlap(tmp_path, monkeypatch):
    rows = [
        _csv(drow("rp2040", "mcugrad", "mnist_cnn", us="12000", runs="11000;11500;12000;12500;13000")),
        _csv(drow("rp2040", "tflm_ref", "mnist_cnn", us="12600", runs="12000;12300;12600;12900;13200")),
        _csv(drow("rp2040", "tflm", "mnist_cnn", us="24000", runs="23000;23500;24000;24500;25000")),
    ]
    out = _run(tmp_path, monkeypatch, rows, hdr=HDR2)
    assert r"\DevLatRatioRpTflmRefMnistCnn}{inconclusive}" in out
    assert r"\DevLatRatioRpTflmMnistCnn}{2.00}" in out  # disjoint ranges: a number


def test_peak_ram_integer_kib_same_divisor_as_static_ram(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, [MEAS[0]])
    assert r"\DevRpMcugradMnistCnnStaticRamKb}{23}" in out  # 23880 / 1024
    assert r"\DevPeakRamRpMcugradMnistCnn}{25}" in out  # 25928 / 1024


# --- pre-registered verdicts: \DevClaim<Board><Model><Leg> (SPEC 2, DESIGN 6.4) ----------------

def lm(board, rt, model, model_b, runtime_b, platform_b=100, testset_b=1000):
    return [{"target": board, "runtime": rt, "model": model, "group": g, "flash_bytes": str(b),
             "ram_bytes": "0", "source": "linkmap"}
            for g, b in (("model", model_b), ("runtime", runtime_b), ("platform", platform_b),
                         ("testset", testset_b))]


def cell(board="rp2040", model="mnist_cnn", mc=None, tf=None, tr=None):
    """mcugrad / tflm / tflm_ref rows of one cell; defaults make every leg hold."""
    def runs(c, d=50):
        return ";".join(str(c + k * d) for k in (-2, -1, 0, 1, 2))
    base = dict(correct=990, hash="deadbeef")
    return [
        drow(board, "mcugrad", model, us=12000, runs=runs(12000), static=23880, stack=2048, **{**base, **(mc or {})}),
        drow(board, "tflm", model, us=20000, runs=runs(20000), static=29160, stack=4096, **{**base, **(tf or {})}),
        drow(board, "tflm_ref", model, us=24000, runs=runs(24000), static=66468, stack=4096, **{**base, **(tr or {})}),
    ]


def lmcell(board="rp2040", model="mnist_cnn", mc=(9, 5), tf=(13, 80), tr=(13, 59)):
    return (lm(board, "mcugrad", model, *[x * 1024 for x in mc]) + lm(board, "tflm", model, *[x * 1024 for x in tf])
            + lm(board, "tflm_ref", model, *[x * 1024 for x in tr]))


def claims(rows=(), lmrows=()):
    return mt.claim_macros(list(rows), list(lmrows))


def leg(m, leg_, board="Rp", model="MnistCnn"):
    return m[f"DevClaim{board}{model}{leg_}"]


def test_all_legs_hold_for_one_cell_others_pending():
    m = claims(cell(), lmcell())
    assert [leg(m, x) for x in "LRFA"] == ["holds"] * 4
    assert leg(m, "L", "Esp", "CifarMobilenet") == TODO
    assert (m["DevClaimLegsHolds"], m["DevClaimLegsRefuted"], m["DevClaimLegsPending"]) == ("4", "0", "12")
    assert m["DevClaimOverall"] == TODO  # 12 legs unmeasured: nothing is decided
    assert len([k for k in m if k.startswith("DevClaim") and k[-1] in "LRFA" and "Legs" not in k]) == 16


def test_leg_l_holds_refuted_inconclusive_pending():
    assert leg(claims(cell()), "L") == "holds"
    slow = dict(us=30000, runs="29900;29950;30000;30050;30100")
    assert leg(claims(cell(mc=slow)), "L") == "refuted"
    # the median is lower but the run-median ranges overlap -> inconclusive, not holds
    assert leg(claims(cell(mc=dict(us=12000, runs="11000;11500;12000;12500;24500"))), "L") == "inconclusive"
    # ranges that merely touch overlap too (holds needs max < min)
    assert leg(claims(cell(mc=dict(us=23000, runs="22000;22500;23000;23500;23900"))), "L") == "inconclusive"
    # equal medians, overlapping ranges
    assert leg(claims(cell(mc=dict(us=24000, runs="23900;23950;24000;24050;24100"))), "L") == "inconclusive"
    # ordered the wrong way but overlapping: inconclusive, not refuted
    assert leg(claims(cell(mc=dict(us=25000, runs="24000;24500;25000;25500;26000"))), "L") == "inconclusive"
    # pending when either side is
    assert leg(claims(cell(tr=dict(us=P))), "L") == TODO
    assert leg(claims(cell(mc=dict(runs=P))), "L") == TODO
    assert leg(claims(cell(tr=dict(runs="1;2;nan;4;5"))), "L") == TODO
    assert leg(claims(cell()[:2]), "L") == TODO  # no tflm_ref row at all


def test_leg_l_ignores_tflm_optimised_kernels():
    assert leg(claims(cell(tf=dict(us=1000, runs="900;950;1000;1050;1100"))), "L") == "holds"


def test_leg_r_peak_ram_against_both_tflm_builds():
    assert leg(claims(cell()), "R") == "holds"
    # mcugrad 23880+2048 = 25928; beat tflm_ref but not tflm
    assert leg(claims(cell(tf=dict(static=20000, stack=4096))), "R") == "refuted"
    assert leg(claims(cell(tr=dict(static=20000, stack=4096))), "R") == "refuted"
    assert leg(claims(cell(tf=dict(static=23880 + 2048 - 1000, stack=1000))), "R") == "refuted"  # equal: not <
    assert leg(claims(cell(tf=dict(static=23880 + 2048 + 1 - 1000, stack=1000))), "R") == "holds"
    for who in ("mc", "tf", "tr"):
        assert leg(claims(cell(**{who: dict(stack=P)})), "R") == TODO, who
        assert leg(claims(cell(**{who: dict(static=P)})), "R") == TODO, who


def test_leg_f_model_plus_runtime_flash_only():
    assert leg(claims(lmrows=lmcell()), "F") == "holds"
    # platform and test-set groups are not in the comparison
    assert leg(claims(lmrows=lm("rp2040", "mcugrad", "mnist_cnn", 9216, 5120, 10**7, 10**7) + lmcell()[4:]),
               "F") == "holds"
    assert leg(claims(lmrows=lmcell(mc=(70, 5))), "F") == "refuted"   # 75 vs tflm_ref 72
    assert leg(claims(lmrows=lmcell(tr=(4, 10))), "F") == "refuted"   # equal to mcugrad's 14: not <
    assert leg(claims(lmrows=lmcell(tf=(4, 10))), "F") == "refuted"
    assert leg(claims(lmrows=lmcell()[:-4]), "F") == TODO  # tflm_ref missing from the link map
    assert leg(claims(), "F") == TODO


def test_leg_f_real_repo_linkmap_is_decided_for_all_four_cells():
    import csv
    with (ROOT / "results" / "sizes" / "linkmap.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    m = mt.claim_macros([], rows)
    got = {(b, mod): leg(m, "F", b, mod) for b in ("Rp", "Esp") for mod in ("MnistCnn", "CifarMobilenet")}
    assert got == {k: "holds" for k in got}, got
    # same numbers as the table: model+runtime (M+R column), mcugrad below both TFLM builds
    g = {(r["target"], r["runtime"], r["model"], r["group"]): int(r["flash_bytes"]) for r in rows}
    for t in ("rp2040", "esp32s3"):
        for mod in ("mnist_cnn", "cifar_mobilenet"):
            mr = {rt: g[t, rt, mod, "model"] + g[t, rt, mod, "runtime"] for rt in ("mcugrad", "tflm", "tflm_ref")}
            assert mr["mcugrad"] < mr["tflm"] and mr["mcugrad"] < mr["tflm_ref"], (t, mod, mr)


def test_leg_a_output_identity_against_tflm_ref():
    assert leg(claims(cell()), "A") == "holds"
    assert leg(claims(cell(mc=dict(hash="deadbeee"))), "A") == "refuted"          # one bit in the hash
    assert leg(claims(cell(tr=dict(hash="00000000"))), "A") == "refuted"
    assert leg(claims(cell(mc=dict(correct=989))), "A") == "refuted"              # same hash, other count
    assert leg(claims(cell(mc=dict(hash=P))), "A") == TODO
    assert leg(claims(cell(tr=dict(correct=P))), "A") == TODO
    assert leg(claims(cell(tr=dict(hash="xyz"))), "A") == TODO                    # not 8 hex chars
    assert leg(claims(cell()[:2]), "A") == TODO
    # a definite difference refutes even while the other columns are pending
    assert leg(claims(cell(mc=dict(correct=989, hash=P))), "A") == "refuted"


def test_leg_a_out_hash_runs_equal_column_when_present():
    assert leg(claims(cell(mc=dict(runs_eq="1"), tr=dict(runs_eq="1"))), "A") == "holds"
    assert leg(claims(cell(mc=dict(runs_eq="0"), tr=dict(runs_eq="1"))), "A") == "refuted"
    assert leg(claims(cell(mc=dict(runs_eq="1"), tr=dict(runs_eq="no"))), "A") == "refuted"
    assert leg(claims(cell(mc=dict(runs_eq="yes"), tr=dict(runs_eq="TRUE"))), "A") == "holds"
    assert leg(claims(cell(mc=dict(runs_eq="1"), tr=dict(runs_eq=P))), "A") == TODO


def test_tflm_optimised_output_difference_is_reported_not_refuting():
    m = claims(cell(tf=dict(hash="cafef00d", correct=985)), lmcell())
    assert m["DevTflmOptOutputDiffersRpMnistCnn"] == "yes"
    assert leg(m, "A") == "holds"                      # A compares tflm_ref only
    assert claims(cell(tf=dict(correct=985)))["DevTflmOptOutputDiffersRpMnistCnn"] == "yes"
    assert claims(cell())["DevTflmOptOutputDiffersRpMnistCnn"] == "no"
    assert claims(cell(tf=dict(hash=P)))["DevTflmOptOutputDiffersRpMnistCnn"] == TODO
    assert claims()["DevTflmOptOutputDiffersEspCifarMobilenet"] == TODO


def _all_cells(**over):
    rows, lmrows = [], []
    for b, t in (("rp2040", "Rp"), ("esp32s3", "Esp")):
        for mod, camel_mod in (("mnist_cnn", "MnistCnn"), ("cifar_mobilenet", "CifarMobilenet")):
            rows += cell(b, mod, **over.get((t, camel_mod), {}))
            lmrows += lmcell(b, mod)
    return rows, lmrows


def test_overall_holds_only_when_all_sixteen_legs_hold():
    m = claims(*_all_cells())
    assert m["DevClaimOverall"] == "holds"
    assert (m["DevClaimLegsHolds"], m["DevClaimLegsRefuted"], m["DevClaimLegsPending"]) == ("16", "0", "0")


def test_overall_refuted_if_any_leg_refuted_even_with_pending_legs():
    rows, lmrows = _all_cells(**{("Esp", "MnistCnn"): dict(mc=dict(us=30000, runs="29900;29950;30000;30050;30100"))})
    m = claims(rows, lmrows)
    assert leg(m, "L", "Esp", "MnistCnn") == "refuted" and m["DevClaimOverall"] == "refuted"
    assert m["DevClaimLegsRefuted"] == "1" and m["DevClaimLegsHolds"] == "15"
    m = claims(cell(mc=dict(hash="00000000")), lmcell())  # 3 of 4 legs hold, 12 pending, 1 refuted
    assert m["DevClaimOverall"] == "refuted" and m["DevClaimLegsPending"] == "12"


def test_overall_inconclusive_vs_pending():
    wide = dict(mc=dict(us=12000, runs="11000;11500;12000;12500;24500"))
    m = claims(*_all_cells(**{("Rp", "MnistCnn"): wide}))
    assert m["DevClaimOverall"] == "inconclusive" and m["DevClaimLegsHolds"] == "15"
    # an unmeasured leg keeps the verdict open whatever else is inconclusive
    m = claims(*_all_cells(**{("Rp", "MnistCnn"): wide, ("Esp", "MnistCnn"): dict(tr=dict(hash=P))}))
    assert m["DevClaimOverall"] == TODO
    assert claims()["DevClaimOverall"] == TODO


def test_device_macros_new_column_fields():
    rows = cell(mc=dict(stack_infer_bytes=1536, clock_measured_khz=124998, out_hash="DEADBEEF"))
    m = mt.device_macros(rows, [])
    assert m["DevRpMcugradMnistCnnCorrect"] == "990"
    assert m["DevRpMcugradMnistCnnRunSpreadPct"] == "1.7"          # (12100-11900)/12000*100
    assert m["DevRpMcugradMnistCnnStackInferBytes"] == "1,536"
    assert m["DevRpMcugradMnistCnnClockMeasuredMhz"] == "125.0"
    assert m["DevRpMcugradMnistCnnOutHash"] == "deadbeef"
    for bad in (P, "xyz", "123456789", "0xdeadbeef1", "nan"):
        m = mt.device_macros(cell(mc=dict(out_hash=bad)), [])
        assert m["DevRpMcugradMnistCnnOutHash"] == TODO, bad
    m = mt.device_macros(cell(mc=dict(runs="1;2;x;4;5")), [])
    assert m["DevRpMcugradMnistCnnRunSpreadPct"] == TODO
    m = mt.device_macros([drow("rp2040", "mcugrad", "mnist_cnn")], [])
    for f in ("Correct", "RunSpreadPct", "StackInferBytes", "ClockMeasuredMhz", "OutHash"):
        assert m[f"DevRpMcugradMnistCnn{f}"] == TODO, f


def test_csv_without_new_columns_still_works(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, MEAS)  # HDR: none of the six new columns
    assert r"\DevClaimRpMnistCnnL}{" + TODO + "}" in out
    assert r"\DevClaimOverall}{" + TODO + "}" in out
    assert r"\DevRpMcugradMnistCnnCorrect}{" + TODO + "}" in out


def test_claims_flow_through_device_numbers(tmp_path, monkeypatch):
    import csv
    rows, lmrows = _all_cells()
    res, tab = _setup(tmp_path, [_csv(r) for r in rows], hdr=HDR2)
    (res / "sizes").mkdir()
    with (res / "sizes" / "linkmap.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lmrows[0]))
        w.writeheader()
        w.writerows(lmrows)
    monkeypatch.setattr(mt, "RESULTS", res)
    monkeypatch.setattr(mt, "TABLES", tab)
    mt.device_numbers()
    out = (tab / "numbers.tex").read_text()
    assert r"\newcommand{\DevClaimOverall}{holds}" in out
    assert r"\newcommand{\DevClaimRpMnistCnnL}{holds}" in out
    assert r"\newcommand{\DevClaimLegsHolds}{16}" in out
