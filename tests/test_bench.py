"""The bench/ scripts carry spec too: which graph a --model picks, that merging
results/quant.csv never disturbs another model's committed rows, and that every static
size cell in results/device*.csv is still the arithmetic of a committed results/sizes/*.size."""
from __future__ import annotations

import csv
import importlib
import sys
from array import array
from pathlib import Path

import pytest

from mcugrad import io, models
from mcugrad.ir.nodes import prod
from mcugrad.ir.passes import optimize
from mcugrad.ir.trace import trace
from mcugrad.tensor import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
bench_quant = importlib.import_module("bench_quant")
bench_ablations = importlib.import_module("bench_ablations")
collect_static = importlib.import_module("collect_static")
parse_uart = importlib.import_module("parse_uart")

MNIST_OPS = ["transpose", "conv2d_fused", "maxpool2d", "conv2d_fused", "maxpool2d",
             "transpose", "flatten", "matmul_fused"]
CIFAR_OPS = ["conv2d_fused"] * 13 + ["avgpool2d", "flatten", "matmul_fused"]


@pytest.mark.parametrize("name,layout,shape,ops", [
    ("mnist_cnn", "NCHW", (1, 1, 28, 28), MNIST_OPS),
    ("cifar_mobilenet", "NHWC", (1, 32, 32, 3), CIFAR_OPS),
])
def test_model_selection_builds_the_right_graph(name, layout, shape, ops):
    cfg = bench_quant.MODELS[name]
    assert (cfg["layout"], cfg["shape"]) == (layout, shape)
    m = cfg["build"](layout=layout)
    meta = io.load_module(str(ROOT / "results" / "weights" / cfg["weights"]), models.State(m))
    assert (meta["model"], meta["layout"], meta["dataset"]) == (name, layout, cfg["dataset"])
    m.eval()
    x = Tensor(array("f", [0.0] * prod(shape)), shape, layout=layout)
    g = optimize(trace(m, x))
    assert [n.op for n in g.nodes] == ops
    assert tuple(g.values[g.inputs[0]].shape) == shape
    assert tuple(g.values[g.outputs[0]].shape) == (1, 10)


def _row(model, layer="all"):
    return {"model": model, "dataset": "cifar10", "scheme": "per_channel", "calib_n": 512,
            "fp32_acc": "0.8330", "int8_acc": "0.8300", "layer": layer,
            "per_layer_acc_drop": "0.0030"}


def test_merge_csv_keeps_the_committed_rows_of_other_models(tmp_path):
    """The real results/quant.csv must survive a cifar run byte for byte."""
    src = (ROOT / "results" / "quant.csv").read_text()
    p = tmp_path / "quant.csv"
    p.write_text(src)
    bench_quant.merge_csv(p, "cifar_mobilenet", [_row("cifar_mobilenet")])
    lines = p.read_text().splitlines()
    # header + every row of every OTHER model, verbatim and in order. (Not a prefix check:
    # the replaced model's rows need not be last in the committed file.)
    def other(xs):
        return [ln for ln in xs if not ln.startswith("cifar_mobilenet,")]
    assert other(lines) == other(src.splitlines())
    assert lines[-1].startswith("cifar_mobilenet,")


def test_merge_csv_replaces_rather_than_appends_the_same_model(tmp_path):
    p = tmp_path / "quant.csv"
    bench_quant.merge_csv(p, "cifar_mobilenet", [_row("cifar_mobilenet"), _row("cifar_mobilenet", "relu")])
    bench_quant.merge_csv(p, "mnist_cnn", [_row("mnist_cnn")])
    bench_quant.merge_csv(p, "cifar_mobilenet", [_row("cifar_mobilenet")])
    with p.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["model"] for r in rows] == ["mnist_cnn", "cifar_mobilenet"]
    assert list(rows[0]) == bench_quant.COLUMNS


def test_fusion_ablation_changes_nodes_and_arena_but_not_weights():
    """What results/ABLATIONS.md claims, read out of both emitted models: fusion removes
    nodes/buffers and the per-node requant tables, never a weight byte."""
    d = bench_ablations.measure("mnist_cnn")
    on, off = d["on"], d["off"]
    assert off["nodes"] > on["nodes"] and off["buffers"] > on["buffers"]
    assert off["weight_bytes"] == on["weight_bytes"] == 9064   # M6: emitted `w_<i>` bytes
    # every unfused bias_add/relu needs its own int32 bias + per-channel (mult, shift)
    assert off["bias_bytes"] + off["requant_bytes"] > on["bias_bytes"] + on["requant_bytes"]
    assert off["arena"] > on["arena"] == 7840  # M4/M6: planned arena peak, == MODEL_ARENA_BYTES
    assert on["no_planner"] > on["arena"]


# --- M7/M8: results/device*.csv must stay derivable from results/sizes/*.size -------------

def test_section_classifier_selftest():
    """`python3 bench/collect_static.py --selftest`, run by the suite so it cannot rot."""
    collect_static.selftest()


def test_static_cells_match_the_committed_size_files():
    """Every non-PENDING flash/static_ram cell of results/device.csv equals parse_size() of its
    .size file, and every .size file has a row -- for both runtimes, which share the one CSV.
    This is the "no number without evidence" rule, as a test."""
    with (ROOT / "results" / "device.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows
    assert {r["runtime"] for r in rows} == {"mcugrad", "tflm", "tflm_ref", "onnx2c"}
    covered: dict[Path, set[str]] = {}
    for r in rows:
        sizes = ROOT / "results" / "sizes" / ("" if r["runtime"] == "mcugrad" else r["runtime"])
        covered.setdefault(sizes, set())
        f = sizes / f"{collect_static.size_stem(r)}.size"   # fusion=off -> <board>_<model>_nofuse
        cells = (r["flash_bytes"], r["static_ram_bytes"])
        if not f.exists():
            # No size file (the original ESP32 board, collect_static.BOARDS): the cells may only
            # hold what the board itself printed from its linker symbols, else PENDING.
            log = ROOT / "results" / "logs" / "device" / ("" if r["runtime"] == "mcugrad" else r["runtime"]) \
                / f"{collect_static.size_stem(r)}.log"
            kv = parse_uart.parse(log.read_text(errors="replace")) if log.exists() else {}
            want = tuple(kv.get(k, collect_static.PENDING) for k in ("flash_bytes", "static_ram_bytes"))
            assert cells == want, (r, want)
            continue
        covered[sizes].add(f.name)
        want = collect_static.parse_size(f.read_text())
        assert cells == (str(want["flash_bytes"]), str(want["static_ram_bytes"])), r
    # a .size file whose board_model no rows name would be silently uncounted evidence
    # (…tight-arena-… variants are documented in MILESTONE_8.md and deliberately not rows)
    for sizes, names in covered.items():
        orphans = {p.name for p in sizes.glob("*.size")} - names
        assert not {o for o in orphans if "." not in o[:-5]}, (sizes, orphans)
