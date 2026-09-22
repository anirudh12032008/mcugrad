import array
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from mcugrad import models
from mcugrad.io import ALIGN, MAGIC, load, load_module, save, save_module
from mcugrad.logging import RunLogger, read_log

REPO_ROOT = Path(__file__).resolve().parents[1]


class _Param:
    def __init__(self, data, shape):
        self.data, self.shape, self.grad = data, tuple(shape), None


def test_roundtrip_all_dtypes_meta_alignment(tmp_path):
    p = tmp_path / "w.mcg"
    tensors = {
        "w": (array.array("f", [0.5, -1.25, 3e-9]), (3,)),
        "q": (array.array("b", [-128, 127, 0, 1, 2]), (5,)),
        "z": (array.array("i", [-(2**31), 2**31 - 1, 7, 0, 1, 2]), (2, 3)),
        "e": (array.array("f"), (0,)),
    }
    meta = {"model": "mnist_cnn", "seed": 1, "git": "abc"}
    save(str(p), tensors, meta)
    got, got_meta = load(str(p))
    assert got_meta == meta
    assert list(got) == list(tensors)
    for k, (a, s) in tensors.items():
        assert got[k][1] == s and got[k][0].typecode == a.typecode and got[k][0] == a

    buf = p.read_bytes()
    assert buf[:4] == MAGIC
    (hlen,) = struct.unpack("<I", buf[4:8])
    hdr = json.loads(buf[8 : 8 + hlen])
    base = 8 + hlen + (-(8 + hlen)) % ALIGN
    for e in hdr["entries"]:
        assert (base + e["offset"]) % ALIGN == 0
        raw = buf[base + e["offset"] : base + e["offset"] + e["nbytes"]]
        dt = {"f32": "<f4", "i8": "i1", "i32": "<i4"}[e["dtype"]]
        assert np.frombuffer(raw, dt).tolist() == tensors[e["name"]][0].tolist()
    assert hdr["meta"] == meta


def test_module_roundtrip(tmp_path):
    class M:
        def __init__(self, fill):
            self.w = _Param(array.array("f", [fill] * 6), (2, 3))
            self.rm = _Param(array.array("f", [fill * 2] * 3), (3,))

        def named_parameters(self):
            return {"w": self.w}

        def named_buffers(self):
            return {"bn.running_mean": self.rm}

    src, dst = M(1.5), M(0.0)
    save_module(str(tmp_path / "m.mcg"), src, {"seed": 3})
    assert load_module(str(tmp_path / "m.mcg"), dst) == {"seed": 3}
    assert dst.w.data == src.w.data and dst.rm.data == src.rm.data


def _sample_file(tmp_path):
    p = tmp_path / "w.mcg"
    tensors = {
        "w": (array.array("f", [0.5, -1.25, 3e-9, 4.0]), (4,)),  # 16 bytes, itemsize 4
        "q": (array.array("b", [-128, 127, 0, 1, 2]), (5,)),
    }
    save(str(p), tensors, {"seed": 1})
    return p


@pytest.mark.parametrize(
    "cut",
    [4, 7, "header_end-1", "header_end+1", "payload+4", "payload+len-1"],
    ids=["mid_len_field", "mid_hlen_bytes", "header_truncated", "header_boundary_ok_data_missing", "payload_itemsize_boundary", "payload_off_by_one"],
)
def test_truncated_file_raises_valueerror(tmp_path, cut):
    p = _sample_file(tmp_path)
    buf = p.read_bytes()
    (hlen,) = struct.unpack("<I", buf[4:8])
    header_end = 8 + hlen
    base = header_end + (-(header_end)) % ALIGN
    if cut == "header_end-1":
        n = header_end - 1
    elif cut == "header_end+1":
        n = header_end + 1  # header intact, but zero data bytes present
    elif cut == "payload+4":
        n = base + 4  # cuts "w" (16 bytes) at an itemsize (4-byte) boundary, still short
    elif cut == "payload+len-1":
        n = base + 16 + 4  # "q" (5 real bytes at offset 16) short by exactly one byte
    else:
        n = cut
    truncated = tmp_path / "trunc.mcg"
    truncated.write_bytes(buf[:n])
    with pytest.raises(ValueError):
        load(str(truncated))


def test_corrupted_length_field_raises_valueerror(tmp_path):
    p = _sample_file(tmp_path)
    buf = bytearray(p.read_bytes())
    (hlen,) = struct.unpack("<I", bytes(buf[4:8]))
    header = json.loads(bytes(buf[8 : 8 + hlen]))
    header["entries"][0]["nbytes"] = 12  # "w" has shape (4,) f32 -> should be 16, not 12
    new_header = json.dumps(header).encode("utf-8")
    assert len(new_header) == hlen, "test fixture must not change header length"
    corrupted = tmp_path / "corrupt.mcg"
    corrupted.write_bytes(bytes(buf[:8]) + new_header + bytes(buf[8 + hlen :]))
    with pytest.raises(ValueError, match="w"):
        load(str(corrupted))


def test_load_module_shape_mismatch_raises_valueerror(tmp_path):
    p = tmp_path / "m.mcg"
    save(str(p), {"w": (array.array("f", [1.0, 2.0, 3.0, 4.0]), (4,))})

    class M:
        def __init__(self):
            self.w = _Param(array.array("f", [0.0, 0.0]), (2,))  # wrong shape

        def named_parameters(self):
            return {"w": self.w}

        def named_buffers(self):
            return {}

    with pytest.raises(ValueError, match="w"):
        load_module(str(p), M())


def test_committed_mnist_weights_load_into_model():
    m = models.mnist_cnn()
    meta = load_module(str(REPO_ROOT / "results" / "weights" / "mnist-sgd-s0.mcg"), models.State(m))
    assert isinstance(meta, dict)


def test_run_logger(tmp_path):
    p = tmp_path / "run.jsonl"
    with RunLogger(str(p), {"seed": 1, "git": "deadbeef", "dataset_hash": "x"}) as lg:
        lg.log(epoch=0, train_loss=1.0)
        lg.log(epoch=1, train_loss=0.5)
    rows = read_log(str(p))
    assert rows[0]["header"] and rows[0]["meta"]["seed"] == 1 and rows[0]["meta"]["git"] == "deadbeef"
    assert isinstance(rows[0]["meta"]["argv"], list)
    assert [r["epoch"] for r in rows[1:]] == [0, 1]
    assert all("ts" in r for r in rows)
