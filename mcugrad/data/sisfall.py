"""SisFall (Sucerquia, Lopez, Vargas-Bonilla, Sensors 2017) as fall / no-fall windows.

One waist-worn device, 200 Hz. Only the ADXL345 accelerometer (columns 0-2, 13 bit,
+-16 g, so 1 LSB = 1/256 g) is used: the deployed detector reads only an accelerometer.

Encoding. Every sample is stored as a uint8 code ``u = clip(round(16 * g) + 128, 0, 255)``,
i.e. 1/16 g steps clipped to [-8, +7.9375] g. ``NORM = (128/255, 16/255)`` makes
``to_float_batches`` hand the network exactly ``(u - 128) / 16`` g, so the float input is
the acceleration in g and the firmware can reproduce it from a raw sensor reading with
integer arithmetic (see ``encode_g``).

Pipeline per trial file: raw ADXL345 -> g -> mean of each 4 consecutive samples (200 -> 50 Hz)
-> uint8 code. Windows are ``WINDOW`` samples (2.56 s) shaped ``(1, WINDOW, 3)`` (NHWC with
H=1, W=time, C=x/y/z).

Labels. Fall trials (F01-F15) are 15 s and carry no impact timestamp, so the impact is taken
as the sample of largest |a| and a fall window is one that contains it at time index
``FALL_PEAK_POS`` (between 0.64 s and 1.44 s into the window, so it also sees
1.1-1.9 s after the impact). Only ADL trials (D01-D19) give no-fall windows (stride
``ADL_STRIDE``); the parts of fall trials away from the impact are not used, because where
the fall starts is not annotated.

Split is by subject, so no person is in two splits. SE06 (the one elderly subject who
performed falls) is in test.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np

from mcugrad.data import DEFAULT_ROOT, _fetch

# Zenodo mirror (CC-BY-4.0) of the original archive; the authors' site was down (HTTP 503)
# on 2026-10-07. The mirror adds desktop.ini files, a few .png plots and a translated header
# in Readme.txt; the .txt trial files are parsed by name and nothing else is read.
_URL = "https://zenodo.org/records/22212281/files/"
_ZIP = "SisFall.zip"
_MD5 = "a4b47fc14ddb16b9636ae4655ce7866d"

RATE_HZ = 50  # after decimation
DECIM = 4  # 200 Hz -> 50 Hz
WINDOW = 128  # samples, 2.56 s
FALL_PEAK_POS = tuple(range(32, 73, 4))  # impact index inside a fall window (11 offsets)
ADL_STRIDE = 64  # samples between no-fall windows (1.28 s)
NORM = (128 / 255, 16 / 255)  # to_float_batches: (u/255 - 128/255) / (16/255) = (u-128)/16 g
LSB_PER_G = 256  # ADXL345, 13 bit over +-16 g

SPLITS = {
    "test": ("SA19", "SA20", "SA21", "SA22", "SA23", "SE06", "SE11", "SE12", "SE13", "SE14",
             "SE15"),
    "val": ("SA16", "SA17", "SA18", "SE09", "SE10"),
}
SPLITS["train"] = tuple(
    s for s in [f"SA{i:02d}" for i in range(1, 24)] + [f"SE{i:02d}" for i in range(1, 16)]
    if s not in SPLITS["test"] + SPLITS["val"])

_NAME = re.compile(r"SisFall_dataset/(S[AE]\d\d)/([DF]\d\d)_(S[AE]\d\d)_R(\d\d)\.txt$")


def encode_g(g: np.ndarray) -> np.ndarray:
    """Acceleration in g -> uint8 code (1/16 g steps, clipped to [-8, 127/16] g)."""
    return np.clip(np.rint(g * 16) + 128, 0, 255).astype(np.uint8)


def decode(u: np.ndarray) -> np.ndarray:
    """uint8 code -> acceleration in g (float32, exact)."""
    return (u.astype(np.float32) - 128) / 16


def _parse(text: str) -> np.ndarray:
    """Trial file -> int32 (n, 9). Lines look like ``  -9,-257, -25, 84, ... ;``."""
    vals = np.array(text.replace(";", " ").replace(",", " ").split(), dtype=np.int32)
    return vals[: len(vals) // 9 * 9].reshape(-1, 9)


def trials(root: str | Path | None = None, split: str = "train") -> list[dict]:
    """Every trial of ``split`` as ``{"code", "subject", "trial", "fall", "u"}``, where ``u`` is
    the uint8-coded 50 Hz accelerometer stream, shape (n, 3). Parsed once and cached in
    ``<root>/sisfall_50hz.npz``."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {sorted(SPLITS)}, got {split!r}")
    root = Path(root) if root else DEFAULT_ROOT
    cache = root / "sisfall_50hz.npz"
    if not cache.exists():
        zpath = _fetch(_ZIP, (_URL,), root, _MD5)
        arrays = {}
        with zipfile.ZipFile(zpath) as z:
            for name in sorted(z.namelist()):
                m = _NAME.search(name)
                if not m:
                    continue
                raw = _parse(z.read(name).decode("ascii", errors="replace"))[:, :3]
                n = len(raw) // DECIM * DECIM
                g = raw[:n].reshape(-1, DECIM, 3).mean(axis=1) / LSB_PER_G
                arrays[f"{m.group(2)}_{m.group(3)}_R{m.group(4)}"] = encode_g(g)
        np.savez_compressed(cache, **arrays)
    out = []
    with np.load(cache) as d:
        for key in sorted(d.files):
            code, subject, trial = key.split("_")
            if subject in SPLITS[split]:
                out.append({"code": code, "subject": subject, "trial": int(trial[1:]),
                            "fall": code[0] == "F", "u": d[key]})
    return out


def impact_index(u: np.ndarray) -> int:
    """Index of the largest acceleration magnitude (the assumed impact) in a trial."""
    g = decode(u)
    return int(np.argmax((g * g).sum(axis=1)))


def windows(trial_list: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Fall / no-fall windows: ``(uint8 (N, 1, WINDOW, 3), int64 (N,))``, label 1 = fall."""
    xs, ys = [], []
    for t in trial_list:
        u = t["u"]
        if t["fall"]:
            p = impact_index(u)
            for pos in FALL_PEAK_POS:
                s = p - pos
                if 0 <= s and s + WINDOW <= len(u):
                    xs.append(u[s : s + WINDOW])
                    ys.append(1)
        else:
            for s in range(0, len(u) - WINDOW + 1, ADL_STRIDE):
                xs.append(u[s : s + WINDOW])
                ys.append(0)
    x = np.stack(xs)[:, None]  # (N, 1, WINDOW, 3)
    return np.ascontiguousarray(x), np.asarray(ys, dtype=np.int64)


ORDER_SEED = 0


def sisfall(root: str | Path | None = None, split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """Return ``(windows uint8 (N, 1, 128, 3), labels int64 (N,))``; label 1 = fall.

    Windows come in a fixed pseudo-random order (``ORDER_SEED``), not grouped by trial, so any
    prefix (calibration images, the test set baked into firmware) mixes falls and activities.
    """
    x, y = windows(trials(root, split))
    order = np.random.default_rng(ORDER_SEED).permutation(len(y))
    return np.ascontiguousarray(x[order]), y[order]


__all__ = ["NORM", "RATE_HZ", "SPLITS", "WINDOW", "decode", "encode_g", "impact_index",
           "sisfall", "trials", "windows"]
