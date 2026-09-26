"""bench/collect_linkmap.py: GNU ld map -> model / runtime / platform / testset bytes."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
lm = importlib.import_module("collect_linkmap")

GEN = "CMakeFiles/b.dir/x/firmware/generated/m"
# arm-ld shaped: wrapped input names, *fill*, a merged string pool (size on the first
# contributor, "size before relaxing" on both), .data with a load address (counted in flash
# and RAM), .bss (RAM only), a RESERVED .heap, a debug section, and 4 bytes of .text the map
# lists under no input (linker-script data).
MAP = f"""Archive member included to satisfy reference by file (symbol)
 .text          0x00000000       0x10 {GEN}/model.c.o

Linker script and memory map

LOAD {GEN}/model.c.o

.text           0x10000000       0x40
 *(.text*)
 .text.model_run
                0x10000000       0x20 {GEN}/model.c.o
                0x10000000                model_run
 .text.main     0x10000020       0x1a CMakeFiles/b.dir/main.c.o
 *fill*         0x1000003a        0x2
 .text.memcpy   0x1000003c        0x0 libc.a(lib_a-memcpy.o)

.rodata         0x10000040      0x130
 .rodata.w_0    0x10000040       0x9c {GEN}/model.c.o
 *fill*         0x100000dc        0x4
 .rodata.testset_images
                0x100000e0       0x64 {GEN}/testset.c.o
 .rodata.main.str1.4
                0x10000144        0x28 CMakeFiles/b.dir/main.c.o
                                 0x30 (size before relaxing)
 .rodata.panic.str1.4
                0x1000016c        0x0 pico-sdk/panic.c.o
                                 0x12 (size before relaxing)
 .rodata.x      0x1000016c        0x4 pico-sdk/panic.c.o

.data           0x20000000        0x8 load address 0x10000170
 .data.scale    0x20000000        0x8 {GEN}/model.c.o

.bss            0x20000008      0x108
 .bss.mg_arena  0x20000008      0x100 {GEN}/model.c.o
 COMMON         0x20000108        0x8 CMakeFiles/b.dir/main.c.o

.heap           0x20000110      0x800
 *(.heap*)
                0x20000110                        . = (. + 0x800)

.debug_info     0x00000000     0x1234
 .debug_info    0x00000000     0x1234 {GEN}/model.c.o
"""


def test_parse_map_reads_wrapped_names_fill_and_load_addresses():
    outs, ins = lm.parse_map(MAP)
    assert outs[".text"] == (0x10000000, 0x40) and outs[".data"] == (0x20000000, 8)
    assert outs[".heap"] == (0x20000110, 0x800)
    got = [(c["out"], c["sec"], c["size"]) for c in ins if c["out"] == ".text"]
    assert got == [(".text", ".text.model_run", 0x20), (".text", ".text.main", 0x1a),
                   (".text", "*fill*", 2), (".text", ".text.memcpy", 0)]
    pool = [c for c in ins if ".str1." in c["sec"]]
    assert [(c["size"], c["premerge"]) for c in pool] == [(0x28, 0x30), (0, 0x12)]
    assert "LOAD" not in {c["sec"] for c in ins}       # only the memory map is read


def test_attribute_groups_and_totals():
    r = lm.attribute(MAP, "mcugrad")
    g = r["groups"]
    # generated model.c: code -> runtime, constants + arena -> model; data image counted in both
    assert g["runtime"] == [0x20, 0]
    assert g["model"] == [0x9c + 8, 8 + 0x100]
    # the 4 B of fill before testset_images is charged to the test set (its alignment)
    assert g["testset"] == [4 + 0x64, 0]
    # main.c + its fill + string pool + panic.c + 4 unlisted .text bytes; .heap excluded
    assert g["platform"] == [0x1a + 2 + 0x28 + 4 + 4, 8]
    assert r["unlisted"] == 4
    assert sum(v[0] for v in g.values()) == 0x40 + 0x130 + 8
    assert sum(v[1] for v in g.values()) == 8 + 0x108
    assert r["strpool"] == {"platform": 0x28} and r["strpool_premerge"] == {"platform": 0x30 + 0x12}


def test_tflm_runtime_and_model_array():
    m = (MAP.replace(f"{GEN}/model.c.o", "x/firmware/tflm/models/m_model.c.o")
         .replace("pico-sdk/panic.c.o", "pico-tflmicro-build/libpico-tflmicro.a(micro_interpreter.cpp.o)"))
    g = lm.attribute(m, "tflm")["groups"]
    assert g["model"] == [0x20 + 0x9c + 8, 8 + 0x100]     # the whole .tflite object is model
    assert g["runtime"] == [4, 0]                        # its 0-B merged string stays 0


def test_overlapping_xtensa_string_pool_is_not_double_counted():
    # xtensa ld prints merged string inputs at one shared address with pre-merge sizes
    m = """Linker script and memory map

.flash.rodata   0x3c000000       0x20
 .rodata.a.str1.4
                0x3c000000       0x18 esp-idf/main/libmain.a(main.c.obj)
 .rodata.b.str1.4
                0x3c000000       0x10 esp-idf/log/liblog.a(log.c.obj)
 .rodata.w_0    0x3c000014        0xc esp-idf/main/libmain.a(model.c.obj)
"""
    r = lm.attribute(m, "mcugrad")
    assert r["groups"]["platform"][0] == 0x14 and r["groups"]["model"][0] == 0xc
    assert r["strpool"] == {"platform": 0x14} and r["strpool_premerge"] == {"platform": 0x28}


def test_unclassified_output_section_is_an_error():
    try:
        lm.attribute(MAP.replace(".bss            0x", ".weird          0x"), "mcugrad")
    except ValueError as e:
        assert ".weird" in str(e)
    else:
        raise AssertionError("an unknown allocated output section must be rejected")
