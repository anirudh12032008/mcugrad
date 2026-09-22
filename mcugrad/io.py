"""`.mcg` weight file format.

Layout:  b"MCG1" | uint32 LE header_len | header JSON (utf-8) | pad to 16 | tensor bytes.
Header:  {"entries": [{name, shape, dtype, offset, nbytes}, ...], "meta": {...}}
`offset` is relative to the 16-byte-aligned data section; each tensor starts 16-aligned.
"""

from __future__ import annotations

import array
import json
import struct
import sys
from typing import Any

MAGIC = b"MCG1"
ALIGN = 16
_TYPECODE = {"f32": "f", "i8": "b", "i32": "i"}
_DTYPE = {v: k for k, v in _TYPECODE.items()}


def _pad(n: int) -> int:
    return (ALIGN - n % ALIGN) % ALIGN


def _le(a: array.array) -> array.array:
    """array.array is native-endian; file is little-endian."""
    if sys.byteorder == "big":
        a = array.array(a.typecode, a)
        a.byteswap()
    return a


def save(path: str, tensors: dict[str, tuple[array.array, tuple[int, ...]]], meta: dict[str, Any] | None = None) -> None:
    entries, blobs, off = [], [], 0
    for name, (arr, shape) in tensors.items():
        if arr.typecode not in _DTYPE:
            raise TypeError(f"{name}: unsupported typecode {arr.typecode!r}")
        n = 1
        for d in shape:
            n *= d
        if n != len(arr):
            raise ValueError(f"{name}: shape {tuple(shape)} has {n} elements, array has {len(arr)}")
        b = _le(arr).tobytes()
        entries.append({"name": name, "shape": list(shape), "dtype": _DTYPE[arr.typecode], "offset": off, "nbytes": len(b)})
        blobs.append(b + b"\0" * _pad(len(b)))
        off += len(blobs[-1])
    header = json.dumps({"entries": entries, "meta": meta or {}}).encode("utf-8")
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<I", len(header)) + header)
        f.write(b"\0" * _pad(f.tell()))
        for b in blobs:
            f.write(b)


def load(path: str) -> tuple[dict[str, tuple[array.array, tuple[int, ...]]], dict[str, Any]]:
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:4] != MAGIC:
        raise ValueError(f"{path}: not an .mcg file")
    if len(buf) < 8:
        raise ValueError(f"{path}: truncated file, only {len(buf)} bytes (need 8 for header length)")
    (hlen,) = struct.unpack("<I", buf[4:8])
    if len(buf) < 8 + hlen:
        raise ValueError(f"{path}: truncated file, header claims {hlen} bytes but only {len(buf) - 8} available")
    try:
        header = json.loads(buf[8 : 8 + hlen].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: corrupted header: {exc}") from exc
    base = 8 + hlen + _pad(8 + hlen)
    out = {}
    for e in header["entries"]:
        name, shape, typecode = e["name"], tuple(e["shape"]), _TYPECODE[e["dtype"]]
        n = 1
        for d in shape:
            n *= d
        itemsize = array.array(typecode).itemsize
        expected = n * itemsize
        if e["nbytes"] != expected:
            raise ValueError(f"{name}: header nbytes={e['nbytes']} does not match shape {shape} (expected {expected} bytes)")
        start, end = base + e["offset"], base + e["offset"] + e["nbytes"]
        if end > len(buf):
            raise ValueError(f"{name}: truncated file, expected {e['nbytes']} bytes at offset {e['offset']}, only {max(0, len(buf) - start)} available")
        a = array.array(typecode)
        a.frombytes(buf[start:end])
        if len(a) != n:
            raise ValueError(f"{name}: decoded {len(a)} elements, expected {n} for shape {shape}")
        out[name] = (_le(a), shape)
    return out, header.get("meta", {})


def _module_tensors(module: Any) -> dict[str, Any]:
    d = dict(module.named_parameters())
    d.update(module.named_buffers())
    return d


def save_module(path: str, module: Any, meta: dict[str, Any] | None = None) -> None:
    save(path, {k: (t.data, tuple(t.shape)) for k, t in _module_tensors(module).items()}, meta)


def load_module(path: str, module: Any) -> dict[str, Any]:
    """Copy weights into `module` in place. Returns file meta."""
    tensors, meta = load(path)
    targets = _module_tensors(module)
    missing = set(targets) - set(tensors)
    unexpected = set(tensors) - set(targets)
    if missing or unexpected:
        raise KeyError(f"missing={sorted(missing)} unexpected={sorted(unexpected)}")
    for name, (arr, shape) in tensors.items():
        t = targets[name]
        if tuple(t.shape) != shape:
            raise ValueError(f"{name}: file shape {shape} != module shape {tuple(t.shape)}")
        t.data[:] = arr
    return meta
