"""SisFall loader: encoding, windowing and subject split. The encoding and windowing tests use
synthetic trials; the split tests skip cleanly if the archive is not in the cache."""
import numpy as np
import pytest

from mcugrad.data import DEFAULT_ROOT, to_float_batches
from mcugrad.data import sisfall as sf

needs_sisfall = pytest.mark.skipif(
    not ((DEFAULT_ROOT / "SisFall.zip").exists() or (DEFAULT_ROOT / "sisfall_50hz.npz").exists()),
    reason="SisFall not downloaded")


def test_encode_decode_roundtrip_and_clip():
    g = np.array([-9.0, -8.0, -1.0, -0.03, 0.0, 0.03125, 1.0, 7.9375, 12.0])
    u = sf.encode_g(g)
    assert u.dtype == np.uint8
    assert u.tolist() == [0, 0, 112, 128, 128, 128, 144, 255, 255]
    assert sf.decode(u).tolist() == [-8.0, -8.0, -1.0, 0.0, 0.0, 0.0, 1.0, 7.9375, 7.9375]


def test_norm_hands_network_g():
    """to_float_batches with sisfall.NORM must produce (u - 128) / 16 exactly (in float32)."""
    u = np.arange(256, dtype=np.uint8).reshape(1, 1, 256, 1)
    flat, shape, _ = next(to_float_batches(u, np.zeros(1, np.int64), 1, "NHWC", sf.NORM))
    assert shape == (1, 1, 256, 1)
    np.testing.assert_allclose(np.array(flat), (np.arange(256) - 128) / 16, atol=1e-5)


def test_parse_trial_text():
    text = "  -9,-257, -25,  84, 247,  27,-120,-987,  63;\n  -3,-263, -23,  99, 258,  35,-110,-1016,  68;\n"
    a = sf._parse(text)
    assert a.shape == (2, 9) and a[0, :3].tolist() == [-9, -257, -25] and a[1, 7] == -1016


def _trial(fall: bool, n: int, impact: int | None = None) -> dict:
    u = np.full((n, 3), 128, np.uint8)
    u[:, 1] = sf.encode_g(np.array(-1.0))  # gravity on y, as SisFall's waist device
    if impact is not None:
        u[impact] = sf.encode_g(np.array([3.0, -6.0, 2.0]))
    return {"code": "F01" if fall else "D01", "subject": "SA01", "trial": 1, "fall": fall, "u": u}


def test_windows_fall_offsets_contain_impact():
    t = _trial(True, 750, impact=400)
    x, y = sf.windows([t])
    assert x.shape == (len(sf.FALL_PEAK_POS), 1, sf.WINDOW, 3) and y.tolist() == [1] * len(y)
    for w, pos in zip(x, sf.FALL_PEAK_POS):
        assert sf.impact_index(w[0]) == pos


def test_windows_fall_near_edges_dropped():
    x, _ = sf.windows([_trial(True, 750, impact=40)])  # only offsets <= 40 fit
    assert len(x) == sum(p <= 40 for p in sf.FALL_PEAK_POS)


def test_windows_adl_stride():
    x, y = sf.windows([_trial(False, 600)])
    assert len(x) == (600 - sf.WINDOW) // sf.ADL_STRIDE + 1 and not y.any()


def test_splits_disjoint_and_complete():
    tr, va, te = (set(sf.SPLITS[k]) for k in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(tr | va | te) == 38 and "SE06" in te


@needs_sisfall
def test_sisfall_split_shapes():
    for split in ("train", "val", "test"):
        x, y = sf.sisfall(split=split)
        assert x.dtype == np.uint8 and x.shape[1:] == (1, sf.WINDOW, 3)
        assert y.dtype == np.int64 and set(np.unique(y)) == {0, 1}
    subjects = {t["subject"] for t in sf.trials(split="test")}
    assert subjects == set(sf.SPLITS["test"])


@needs_sisfall
def test_sisfall_order_is_mixed_and_fixed():
    x1, y1 = sf.sisfall(split="val")
    x2, y2 = sf.sisfall(split="val")
    assert (x1 == x2).all() and (y1 == y2).all()
    assert 0 < y1[:200].sum() < 200  # a prefix already holds both classes
