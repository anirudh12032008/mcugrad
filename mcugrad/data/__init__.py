"""MNIST / CIFAR-10 loaders. numpy is allowed in this package only.

Raw files are downloaded once into ``root`` (default ``<repo>/data/``), hash-verified,
and parsed by hand (IDX / pickle). ``to_float_batches`` hands the stdlib-only core
plain ``array.array('f')`` buffers so nothing outside this package imports numpy.
"""
from __future__ import annotations

import array
import gzip
import hashlib
import http.client
import json
import pickle
import ssl
import tarfile
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import numpy as np

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data"

_MNIST_URLS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "http://yann.lecun.com/exdb/mnist/",
)
_MNIST_FILES = {  # name -> md5
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
_CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
_CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"


def _ssl_context() -> ssl.SSLContext:
    """Stdlib default trust store (honours SSL_CERT_FILE / system CAs). If a proxy's CA isn't
    in the system trust store, set `export SSL_CERT_FILE=/etc/ssl/cert.pem` (or your CA bundle)
    before running rather than pulling in a third-party trust bundle here — mcugrad/ imports
    only the stdlib outside numpy in data/ and _kernels/."""
    return ssl.create_default_context()


def _fetch(name: str, urls: tuple[str, ...], root: Path, md5: str) -> Path:
    """Download ``name`` into ``root`` (trying each base URL), verify md5, record sha256."""
    root.mkdir(parents=True, exist_ok=True)
    dest = root / name
    if not dest.exists():
        errors = []
        ctx = _ssl_context()
        for base in urls:
            for _attempt in range(3):  # ponytail: flat retry, proxies drop long reads
                try:
                    with urllib.request.urlopen(base + name, timeout=60, context=ctx) as r:
                        dest.write_bytes(r.read())
                    break
                except (OSError, http.client.HTTPException) as e:
                    errors.append(f"{base + name}: {e}")
            if dest.exists():
                break
        else:
            raise RuntimeError("download failed:\n" + "\n".join(errors))
    data = dest.read_bytes()
    got = hashlib.md5(data).hexdigest()
    if got != md5:
        dest.unlink()
        raise RuntimeError(f"{name}: md5 {got} != expected {md5}; deleted, re-run")
    hashes_path = root / "HASHES.json"
    hashes = json.loads(hashes_path.read_text()) if hashes_path.exists() else {}
    hashes[name] = {"md5": got, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    hashes_path.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    return dest


def _idx(path: Path) -> np.ndarray:
    """Parse a gzipped IDX file (magic: 0 0 dtype ndim, then big-endian dims)."""
    raw = gzip.decompress(path.read_bytes())
    if raw[0] != 0 or raw[1] != 0 or raw[2] != 0x08:  # 0x08 = unsigned byte
        raise ValueError(f"{path.name}: unsupported IDX header {raw[:4].hex()}")
    ndim = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def mnist(root: str | Path | None = None, split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """Return ``(images uint8 (N,28,28,1), labels int64 (N,))``."""
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    root = Path(root) if root else DEFAULT_ROOT
    prefix = "train" if split == "train" else "t10k"
    img_name, lbl_name = f"{prefix}-images-idx3-ubyte.gz", f"{prefix}-labels-idx1-ubyte.gz"
    images = _idx(_fetch(img_name, _MNIST_URLS, root, _MNIST_FILES[img_name]))
    labels = _idx(_fetch(lbl_name, _MNIST_URLS, root, _MNIST_FILES[lbl_name]))
    return images[..., None], labels.astype(np.int64)


def cifar10(root: str | Path | None = None, split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """Return ``(images uint8 (N,32,32,3), labels int64 (N,))``."""
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    root = Path(root) if root else DEFAULT_ROOT
    tar_path = _fetch("cifar-10-python.tar.gz", (_CIFAR_URL.rsplit("/", 1)[0] + "/",), root, _CIFAR_MD5)
    members = [f"data_batch_{i}" for i in range(1, 6)] if split == "train" else ["test_batch"]
    imgs, lbls = [], []
    with tarfile.open(tar_path, "r:gz") as tar:
        for m in members:
            f = tar.extractfile(f"cifar-10-batches-py/{m}")
            assert f is not None
            d = pickle.load(f, encoding="bytes")  # trusted: md5-verified above
            imgs.append(np.frombuffer(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32))
            lbls.extend(d[b"labels"])
    images = np.concatenate(imgs).transpose(0, 2, 3, 1)  # NCHW on disk -> NHWC
    return np.ascontiguousarray(images), np.asarray(lbls, dtype=np.int64)


def dataset_hash(split: tuple[np.ndarray, np.ndarray]) -> str:
    """sha256 over the parsed ``(images, labels)`` arrays, for training logs."""
    images, labels = split
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(images).tobytes())
    h.update(np.ascontiguousarray(labels).tobytes())
    return h.hexdigest()


def to_float_batches(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    layout: str = "NCHW",
    normalize: tuple[float, float] | None = None,
    shuffle: bool = False,
    seed: int = 0,
) -> Iterator[tuple[array.array, tuple[int, ...], list[int]]]:
    """Yield ``(array.array('f') flat, shape, labels list)`` batches for the numpy-free core.

    Pixels are scaled to [0, 1], then ``(x - mean) / std`` if ``normalize`` is given.
    The last partial batch is yielded as-is.
    """
    if layout not in ("NCHW", "NHWC"):
        raise ValueError(f"layout must be 'NCHW' or 'NHWC', got {layout!r}")
    n = len(images)
    order = np.random.default_rng(seed).permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        x = images[idx].astype(np.float32) / np.float32(255)
        if normalize is not None:
            mean, std = normalize
            x = (x - np.float32(mean)) / np.float32(std)
        if layout == "NCHW":
            x = x.transpose(0, 3, 1, 2)
        x = np.ascontiguousarray(x)
        yield array.array("f", x.tobytes()), x.shape, labels[idx].tolist()


__all__ = ["DEFAULT_ROOT", "cifar10", "dataset_hash", "mnist", "to_float_batches"]
