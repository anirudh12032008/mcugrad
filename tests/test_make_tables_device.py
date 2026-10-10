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
