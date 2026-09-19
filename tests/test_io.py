import array
import json
import struct

import numpy as np

from mcugrad.io import ALIGN, MAGIC, load, load_module, save, save_module
from mcugrad.logging import RunLogger, read_log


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
