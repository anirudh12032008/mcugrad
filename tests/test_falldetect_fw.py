"""Fall-detector firmware core (firmware/falldetect/main/fd_core.c) against the Python evaluation
(bench/eval_falls.py) that produced results/falldetect.csv: same sensor coding, same windows,
same logits, same alarms. Built on the host with cc from the committed generated model."""
from __future__ import annotations

import ctypes
import importlib
import re
import subprocess
import sys
from array import array
from pathlib import Path

import numpy as np
import pytest

from mcugrad.codegen.hosttest import CFLAGS, compile_and_load, run_c
from mcugrad.data import DEFAULT_ROOT
from mcugrad.data import sisfall as sf

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / "firmware" / "falldetect" / "main"
GEN = ROOT / "firmware" / "generated" / "fall_cnn"
sys.path.insert(0, str(ROOT / "bench"))
eval_falls = importlib.import_module("eval_falls")

SHIM = r"""
#include "fd_core.h"
static fd_state S;
void t_init(void) { fd_init(&S); }
int t_push(const uint8_t *u, int *ran) { return fd_push(&S, u, ran); }
int t_out(int i) { return S.out[i]; }
int t_encode(int sum4) { return fd_encode(sum4); }
"""

pytestmark = pytest.mark.skipif(not (GEN / "model.c").exists() or not (FW / "input_lut.h").exists(),
                                reason="fall_cnn not emitted yet")


@pytest.fixture(scope="module")
def fw(tmp_path_factory):
    d = tmp_path_factory.mktemp("fdcore")
    (d / "shim.c").write_text(SHIM)
    lib = d / "libfd.so"
    subprocess.run(["cc", *CFLAGS, f"-I{FW}", f"-I{GEN}", str(FW / "fd_core.c"), str(GEN / "model.c"),
                    str(d / "shim.c"), "-o", str(lib)], check=True)
    c = ctypes.CDLL(str(lib))
    c.t_push.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int)]
    return c


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    files = {k: (GEN / k).read_text() for k in ("model.h", "model.c")}
    return compile_and_load(files, str(tmp_path_factory.mktemp("fdmodel")))


def _lut() -> tuple[array, int]:
    text = (FW / "input_lut.h").read_text()
    k = int(re.search(r"#define FD_K_SELECTED (\d+)", text).group(1))
    body = text[text.index("{") + 1:text.index("}")]
    return array("b", [int(v) for v in body.replace(",", " ").split()]), k


def test_lut_shape():
    """256 entries, non-decreasing in g, and g = 0 (code 128) maps to the input zero point.
    (Exactness of each entry is covered by the stream tests, which use it end to end.)"""
    lut, _ = _lut()
    zp = int(re.search(r"MODEL_INPUT_ZP\s+\((-?\d+)\)", (GEN / "model.h").read_text()).group(1))
    assert len(lut) == 256 and lut[128] == zp
    assert all(a <= b for a, b in zip(lut, lut[1:]))


def test_encode_matches_training_coding(fw):
    """fd_encode(sum of 4 MPU6050 readings at 2048 LSB/g) == encode_g(mean g), incl. ties."""
    lo, hi = -4 * 32768, 4 * 32767  # every possible sum of 4 int16 readings
    sums = list(range(lo, hi + 1, 37)) + [512 * k + 256 for k in range(-256, 256)] + [
        512 * k - 256 for k in range(-255, 257)] + [lo, hi, 0, 1, -1, 255, 256, 257, -255, -256, -257]
    want = sf.encode_g(np.array(sums, dtype=np.float64) / 4 / 2048)
    got = [fw.t_encode(s) for s in sums]
    assert got == want.tolist()


def _stream(fw, codes: np.ndarray):
    """Push (n, 3) uint8 codes; return (alarm sample counts, [(n, logits)] for each model run)."""
    fw.t_init()
    alarms, runs = [], []
    ran = ctypes.c_int(0)
    for i, u in enumerate(codes):
        buf = (ctypes.c_uint8 * 3)(*u.tolist())
        if fw.t_push(buf, ctypes.byref(ran)):
            alarms.append(i + 1)
        if ran.value:
            runs.append((i + 1, (fw.t_out(0), fw.t_out(1))))
    return alarms, runs


def _python(model, lut, k, codes):
    preds = eval_falls.trial_predictions(model, lut, codes)
    logits = []
    for s in range(0, len(codes) - sf.WINDOW + 1, eval_falls.HOP):
        q = array("b", bytes(lut[int(c)] & 0xFF for c in codes[s:s + sf.WINDOW].reshape(-1)))
        logits.append((s + sf.WINDOW, tuple(run_c(model, q))))
    return eval_falls.alarms(preds, k), logits


def _check(fw, model, codes):
    lut, k = _lut()
    c_alarms, c_runs = _stream(fw, codes)
    py_alarms, py_runs = _python(model, lut, k, codes)
    assert c_runs == py_runs  # same windows (ends every HOP samples), same logits
    assert c_alarms == py_alarms
    return c_alarms


def test_stream_matches_eval_synthetic(fw, model):
    """Standing still, then a synthetic 6 g jolt and lying flat, then standing again."""
    rng = np.random.default_rng(0)
    g = np.tile([0.0, -1.0, 0.0], (1500, 1)) + rng.normal(0, 0.05, (1500, 3))
    g[400:403] += [2.0, -5.0, 3.0]
    g[403:900] = [0.0, 0.0, 1.0]
    _check(fw, model, sf.encode_g(g))


@pytest.mark.skipif(not ((DEFAULT_ROOT / "SisFall.zip").exists()
                         or (DEFAULT_ROOT / "sisfall_50hz.npz").exists()),
                    reason="SisFall not downloaded")
def test_stream_matches_eval_on_val_trials(fw, model):
    trials = sf.trials(split="val")
    falls = [t for t in trials if t["fall"]][:20]
    adls = [t for t in trials if not t["fall"]][:20]
    fired = sum(bool(_check(fw, model, t["u"])) for t in falls + adls)
    assert fired > 0  # the comparison covered real alarms, not only silence
