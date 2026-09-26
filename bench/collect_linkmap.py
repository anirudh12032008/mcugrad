#!/usr/bin/env python3
"""Attribute firmware flash/RAM to model / runtime / platform / testset from the GNU ld map.

Replaces the subtraction estimate of "model-only flash" (ELF total minus
TESTSET_N * (MODEL_INPUT_BYTES + 1), bench/make_tables.testset_bytes) with a per-input-section
attribution read from the linker map every firmware link already writes
(pico-sdk: build-*/<target>.elf.map, ESP-IDF: build-*/<target>.map).

Output sections are classified exactly as bench/collect_static.parse_size classifies `size -A`
(FLASH / RAM / INIT_IN_FLASH / RESERVED), so each build's group sums must equal the committed
results/sizes/**.size totals to the byte -- the script fails otherwise.

Groups (per input section, by the object file it came from):

    model     constants of the generated model: mcugrad firmware/generated/<m>/model.c and
              onnx2c's model.c (which #includes onnx2c.c) -- every non-code input section
              (weights, biases, requant tables, the static arena) -- and, for TFLM, the whole
              <m>_model.c (the .tflite flatbuffer array)
    runtime   code that executes the model: the code sections (.text*/.literal*/.iram*) of the
              generated model.c (mcugrad's inlined int8 kernels, onnx2c's generated kernels),
              and for TFLM every object of the TFLM library (pico-tflmicro incl. CMSIS-NN,
              the fetched reference kernels, esp-tflite-micro, esp-nn)
    testset   firmware/generated/<m>/testset.c (the embedded test images + labels)
    platform  everything else: SDK, libc/libm/libgcc/libstdc++, the bench harness
              (main.c, bench_main.c, tflm_main.cc), linker *fill* that precedes a platform
              section, linker-script data and any bytes of an output section the map does not
              list per input

Alignment *fill* is charged to the input section that follows it (the one whose alignment
caused it). Merged string sections (`.rodata.*.str1.*`, "size before relaxing") are charged
where ld put them: to the first contributing object. LINKMAP.md reports that pool.

    python3 bench/collect_linkmap.py            # writes results/sizes/linkmap.csv + LINKMAP.md
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
from collect_static import FLASH, INIT_IN_FLASH, RAM, RESERVED, parse_size  # noqa: E402
from make_tables import testset_bytes  # noqa: E402  (the subtraction being replaced)

GROUPS = ("model", "runtime", "platform", "testset")
CODE_PREFIXES = (".text", ".literal", ".iram", ".vectors")
RUNTIME_LIBS = ("pico-tflmicro", "tflm_reference_kernels", "esp-tflite-micro", "esp-nn")
LINKER_DATA = {"BYTE", "SHORT", "LONG", "QUAD", "SQUAD"}
MCUGRAD_MODELS = ("mnist_cnn", "mnist_cnn_nofuse", "cifar_mobilenet", "cifar_mobilenet_nofuse",
                  "cifar_mobilenet_randinit")
BASELINE_MODELS = ("mnist_cnn", "cifar_mobilenet")

OUT_HDR = re.compile(r"^(\.\S+)(?:\s+0x([0-9a-f]+)\s+0x([0-9a-f]+))?")
OUT_CONT = re.compile(r"^\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)(?:\s+load address.*)?$")
IN_LINE = re.compile(r"^ (\S+)\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)(?:\s+(\S.*?))?\s*$")
IN_NAME = re.compile(r"^ ([^\s*]\S*)$")
IN_CONT = re.compile(r"^\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)\s+(\S.*?)\s*$")
RELAX = re.compile(r"^\s+0x([0-9a-f]+) \(size before relaxing\)")
NOT_LOADED = (".comment", ".ARM.attributes", ".xtensa.info", ".riscv.attributes")


def parse_map(text: str) -> tuple[dict[str, tuple[int, int]], list[dict]]:
    """GNU ld map -> ({output section: (addr, size)}, [input contributions in map order]).

    A contribution is {out, sec, file, addr, size, premerge}; `file` is '' for *fill* and
    linker-script data (`sec` is then '*fill*' / 'LONG' / ...). Only the memory map is read."""
    _, sep, body = text.partition("Linker script and memory map")
    if not sep:
        raise ValueError("no 'Linker script and memory map' section: not a GNU ld map")
    outs: dict[str, tuple[int, int]] = {}
    ins: list[dict] = []
    out = pending_out = pending_in = None

    def add(sec: str, f: str, addr: str, size: str) -> None:
        ins.append(dict(out=out, sec=sec, file=f, addr=int(addr, 16), size=int(size, 16),
                        premerge=None))

    for line in body.splitlines():
        if pending_out:
            m = OUT_CONT.match(line)
            out, pending_out = pending_out, None
            outs[out] = (int(m.group(1), 16), int(m.group(2), 16)) if m else (0, 0)
            if m:
                continue
        if pending_in:
            m = IN_CONT.match(line)
            name, pending_in = pending_in, None
            if m and out:
                add(name, m.group(3), m.group(1), m.group(2))
                continue
        if line[:1] not in ("", " "):
            out = None                     # /DISCARD/, LOAD, OUTPUT(...): not an output section
            if line.startswith("."):
                m = OUT_HDR.match(line)
                if m.group(2) is None:
                    pending_out = m.group(1)
                else:
                    out = m.group(1)
                    outs[out] = (int(m.group(2), 16), int(m.group(3), 16))
            continue
        if out is None:
            continue
        if m := IN_LINE.match(line):
            name, f = m.group(1), m.group(4) or ""
            if name == "*fill*" or name in LINKER_DATA:
                f = ""
            elif not f:
                continue
            add(name, f, m.group(2), m.group(3))
        elif m := RELAX.match(line):
            if ins and ins[-1]["out"] == out:
                ins[-1]["premerge"] = int(m.group(1), 16)
        elif m := IN_NAME.match(line):
            pending_in = m.group(1)
    return outs, ins


def member(path: str) -> str:
    """'dir/libx.a(foo.c.obj)' -> 'foo.c.obj'; 'dir/foo.c.o' -> 'foo.c.o'."""
    if path.endswith(")") and "(" in path:
        return path[path.rindex("(") + 1:-1]
    return path.rsplit("/", 1)[-1]


def group_of(path: str, sec: str, runtime: str) -> str:
    if not path:
        return "platform"
    obj, ours = member(path), "/firmware/" in path or "libmain.a(" in path
    if ours and re.fullmatch(r"testset\.c\.o(bj)?", obj):
        return "testset"
    if ours and re.fullmatch(r"(\w+_)?model\.c\.o(bj)?", obj):
        if runtime.startswith("tflm"):
            return "model"
        return "runtime" if sec.startswith(CODE_PREFIXES) else "model"
    if runtime.startswith("tflm") and any(k in path for k in RUNTIME_LIBS):
        return "runtime"
    return "platform"


def effective(outs: dict[str, tuple[int, int]], ins: list[dict]) -> list[int]:
    """Bytes each contribution really occupies, from addresses rather than printed sizes.

    xtensa ld prints merged string sections at one shared address with their pre-merge sizes
    (they overlap); arm ld prints the merged size on the first and 0 on the rest. Clipping every
    contribution to [max(addr, bytes already charged), next higher address) handles both, and
    never charges a byte twice."""
    bound = [0] * len(ins)                    # next strictly higher address in the section
    for i in range(len(ins) - 1, -1, -1):
        c, nx = ins[i], ins[i + 1] if i + 1 < len(ins) else None
        if nx is None or nx["out"] != c["out"]:
            a, n = outs[c["out"]]
            bound[i] = a + n
        else:
            bound[i] = nx["addr"] if nx["addr"] > c["addr"] else bound[i + 1]
    eff, cursor = [], {}
    for c, hi in zip(ins, bound):
        lo = max(c["addr"], cursor.get(c["out"], 0))
        eff.append(max(0, min(c["addr"] + c["size"], hi) - lo))
        cursor[c["out"]] = max(cursor.get(c["out"], 0), lo + eff[-1])
    return eff


def attribute(text: str, runtime: str) -> dict:
    """Map text -> {'groups': {g: [flash, ram]}, 'unlisted': B, 'strpool': {g: B charged},
    'strpool_premerge': {g: B}} over the FLASH/RAM output sections of collect_static."""
    outs, ins = parse_map(text)
    unknown = [s for s, (_, n) in outs.items()
               if n and s not in FLASH | RAM | RESERVED and not s.startswith((".debug", ".xt"))
               and s not in NOT_LOADED]
    if unknown:
        raise ValueError(f"unclassified output sections {unknown}: add them to collect_static")
    counted = (FLASH | RAM) - RESERVED
    groups = {g: [0, 0] for g in GROUPS}
    listed: dict[str, int] = defaultdict(int)
    premerge: dict[str, int] = defaultdict(int)
    pool: dict[str, int] = defaultdict(int)
    unlisted = fill = 0

    def charge(out: str, g: str, n: int) -> None:
        if out in FLASH or out in INIT_IN_FLASH:
            groups[g][0] += n
        if out in RAM:
            groups[g][1] += n

    for i, (c, n) in enumerate(zip(ins, effective(outs, ins))):
        out = c["out"]
        if out not in counted:
            continue
        listed[out] += n
        if c["sec"] == "*fill*":              # charged to the input whose alignment caused it
            fill += n
            nxt = ins[i + 1] if i + 1 < len(ins) else None
            if nxt is None or nxt["out"] != out or nxt["sec"] == "*fill*":
                charge(out, "platform", fill)
                fill = 0
            continue
        g = group_of(c["file"], c["sec"], runtime)
        charge(out, g, n + fill)
        fill = 0
        # merged strings -- arm ld: merged size on the first, "size before relaxing" on each;
        # xtensa ld: pre-merge sizes printed at one shared address
        if ".str1." in c["sec"] or c["sec"].startswith(".rodata.str"):
            pool[g] += n
            premerge[g] += c["size"] if c["premerge"] is None else c["premerge"]
    for out, (_, n) in outs.items():
        if out in counted:
            charge(out, "platform", n - listed[out])     # linker-script bytes the map lists
            unlisted += n - listed[out]                  # under no input file
    return dict(groups=groups, unlisted=unlisted, strpool=dict(pool), strpool_premerge=dict(premerge))


def builds(fw: Path) -> list[tuple[str, str, str, Path, str]]:
    """(target, runtime, model, map, results/sizes/ .size path) for every committed link."""
    b = []
    for m in MCUGRAD_MODELS:
        b.append(("rp2040", "mcugrad", m, fw / f"rp2040/build-{m}/mcugrad_bench.elf.map",
                  f"rp2040_{m}.size"))
        b.append(("esp32s3", "mcugrad", m, fw / f"esp32s3/build-{m}/mcugrad_bench.map",
                  f"esp32s3_{m}.size"))
    for m in BASELINE_MODELS:
        for rt, suf in (("tflm", ""), ("tflm_ref", "-ref")):
            b.append(("rp2040", rt, m, fw / f"tflm/rp2040/build-{m}{suf}/mcugrad_tflm_bench.elf.map",
                      f"{rt}/rp2040_{m}.size"))
            b.append(("esp32s3", rt, m, fw / f"tflm/esp32s3/build-{m}{suf}/mcugrad_tflm_bench.map",
                      f"{rt}/esp32s3_{m}.size"))
        b.append(("rp2040", "onnx2c", m, fw / f"onnx2c/rp2040/build-{m}/mcugrad_onnx2c_bench.elf.map",
                  f"onnx2c/rp2040_{m}.size"))
        b.append(("esp32s3", "onnx2c", m, fw / f"onnx2c/esp32s3/build-{m}/mcugrad_onnx2c_bench.map",
                  f"onnx2c/esp32s3_{m}.size"))
    return b


def kb(n: int) -> str:
    return f"{n:,}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--firmware", type=Path, default=ROOT / "firmware",
                    help="tree holding the build-*/ dirs (default: %(default)s)")
    ap.add_argument("--sizes", type=Path, default=ROOT / "results" / "sizes",
                    help="committed size -A files to check against; outputs go here too")
    a = ap.parse_args()
    missing = [str(p) for *_, p, _ in builds(a.firmware) if not p.exists()]
    if missing:
        sys.exit("missing linker maps (rebuild, see results/sizes/LINKMAP.md):\n  " + "\n  ".join(missing))
    csv_rows, cmp_rows = [], []
    for target, rt, model, mp, size_rel in builds(a.firmware):
        r = attribute(mp.read_text(errors="replace"), rt)
        g = r["groups"]
        ref = parse_size((a.sizes / size_rel).read_text())
        tot = [sum(v[0] for v in g.values()), sum(v[1] for v in g.values())]
        if tot != [ref["flash_bytes"], ref["static_ram_bytes"]]:
            sys.exit(f"{mp}: map gives flash/ram {tot}, results/sizes/{size_rel} gives "
                     f"{[ref['flash_bytes'], ref['static_ram_bytes']]} -- rebuilt link differs")
        for grp in GROUPS:
            csv_rows.append([target, rt, model, grp, g[grp][0], g[grp][1], "linkmap"])
        ts = testset_bytes(model)
        cmp_rows.append(dict(target=target, runtime=rt, model=model, total=tot[0], ts_formula=ts,
                             ts_map=g["testset"][0], sub=tot[0] - ts, lm=tot[0] - g["testset"][0],
                             m=g["model"][0], rtm=g["runtime"][0], plat=g["platform"][0],
                             ram=g, unlisted=r["unlisted"], strpool=r["strpool"],
                             pre=r["strpool_premerge"]))
    with open(a.sizes / "linkmap.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["target", "runtime", "model", "group", "flash_bytes", "ram_bytes", "source"])
        w.writerows(csv_rows)
    (a.sizes / "LINKMAP.md").write_text(report(cmp_rows))
    print(f"wrote {a.sizes / 'linkmap.csv'} ({len(csv_rows)} rows) and LINKMAP.md "
          f"({len(cmp_rows)} links, all totals equal to results/sizes/**.size)")


def report(rows: list[dict]) -> str:
    deltas = {r["lm"] - r["sub"] for r in rows}
    L = [
        "# Linker-map flash attribution vs. the subtraction estimate",
        "",
        "Generated by `python3 bench/collect_linkmap.py` from the GNU ld maps of the firmware links "
        "(`firmware/**/build-*/*.map`); do not edit. Per-group rows: `results/sizes/linkmap.csv`.",
        "Every link's group sum equals the committed `results/sizes/**.size` total to the byte "
        "(the script refuses to write otherwise), so the rebuilt links are the committed ones.",
        "",
        "## Model-only flash: subtraction vs. linker map",
        "",
        "*Subtraction* is what `bench/make_tables.py` and the paper report: ELF flash total minus "
        "`TESTSET_N × (MODEL_INPUT_BYTES + 1)`. *Linker map, total − testset* removes the bytes the "
        "map actually charges to `testset.c`; it is the like-for-like replacement. *model + runtime* "
        "additionally removes the platform (SDK, libc, bench harness) — the strictly model-only figure.",
        "",
        "| target | runtime | model | flash total | testset (formula) | testset (map) | "
        "model-only, subtraction | model-only, map (total − testset) | Δ | map: model | map: runtime "
        "| map: platform | map: model + runtime |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        L.append(f"| {r['target']} | {r['runtime']} | {r['model']} | {kb(r['total'])} | "
                 f"{kb(r['ts_formula'])} | {kb(r['ts_map'])} | {kb(r['sub'])} | {kb(r['lm'])} | "
                 f"{r['lm'] - r['sub']:+,} | {kb(r['m'])} | {kb(r['rtm'])} | {kb(r['plat'])} | "
                 f"{kb(r['m'] + r['rtm'])} |")
    L += [
        "",
        "## Where the two methods agree and where they do not",
        "",
        ("The subtraction is exact on every link: Δ = 0 everywhere, i.e. the map charges exactly "
         "`TESTSET_N × (MODEL_INPUT_BYTES + 1)` bytes (`testset_labels` + `testset_images`, no "
         "alignment fill between or before them) to `testset.c`."
         if deltas == {0} else
         f"Δ is not zero on every link (values: {sorted(deltas)}); a non-zero Δ is alignment "
         "*fill* in front of `testset.c`'s arrays, which the map charges to the test set and the "
         "formula does not."),
        "",
        "What the subtraction cannot show is the split of the remainder: the \"model-only\" figure "
        "it produces still contains the whole platform (pico-sdk / ESP-IDF, newlib, stdio, the "
        "bench harness). The platform share is roughly constant per board and runtime family, so "
        "comparing runtimes on subtraction numbers is fair for differences but overstates absolute "
        "model cost. The `model + runtime` column is the figure to quote as model-only.",
        "",
        "## Caveats of the map attribution",
        "",
        "* **Merged string pools.** ld merges `.rodata.*.str1.*` sections across objects, so the map "
        "cannot say which object each merged byte belongs to. arm ld prints the merged size on one "
        "contributor and 0 on the rest; xtensa ld prints every contributor at one shared address "
        "with its pre-merge size (the script clips the overlap so no byte is counted twice). "
        "Per link: pool bytes as charged to runtime / platform, and the pre-merge bytes each group "
        "put in (\"size before relaxing\"):",
        "",
        "| target | runtime | model | pool charged: runtime | pool charged: platform "
        "| pre-merge: runtime | pre-merge: platform |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        p, c = r["pre"], r["strpool"]
        L.append(f"| {r['target']} | {r['runtime']} | {r['model']} | {kb(c.get('runtime', 0))} | "
                 f"{kb(c.get('platform', 0))} | {kb(p.get('runtime', 0))} | {kb(p.get('platform', 0))} |")
    assert not any(r["pre"].get("model") or r["strpool"].get("model") for r in rows)
    L += [
        "",
        "  No model constant is a merged string (pre-merge model bytes are 0 on every link, so "
        "the model column is unaffected). Only the TFLM runtime (`MicroPrintf` / `TF_LITE_ENSURE` "
        "messages) contributes to the pool; where the pool is charged to platform, the TFLM "
        "runtime column is low by at most its pre-merge figure, and vice versa.",
        "* **Generated C is split by section kind.** mcugrad's and onnx2c's `model.c` hold both the "
        "kernels and the constants; code input sections (`.text*`, `.literal*`) go to runtime, "
        "everything else (weights, requant tables, the static activation arena in `.bss`) to model.",
        "* **Harness and toolchain libraries are platform**, including `tflm_main.cc` (the TFLM "
        "equivalent of `bench_main.c`, which also owns TFLM's static tensor arena, so TFLM's arena "
        "RAM is in platform while mcugrad's and onnx2c's arena is in model), and any float helpers "
        "onnx2c's float requant calls (SDK float wrappers / libgcc objects).",
        "* Bytes of an output section that the map does not list per input (linker-script "
        "assignments) go to platform: "
        f"{kb(max(r['unlisted'] for r in rows))} B at most on any link.",
        "",
        "## Reproduce",
        "",
        "Rebuild the firmware with the commands in `results/MILESTONE_7.md` (mcugrad, both boards), "
        "`results/MILESTONE_8.md` (tflm / tflm_ref) and `results/notes/onnx2c_baseline.md` (onnx2c); "
        "pico-sdk and ESP-IDF write the map next to the ELF by default. Then "
        "`python3 bench/collect_linkmap.py`.",
        "",
        "Allocated sections reproduce byte for byte from any checkout path except on the RP2040 "
        "TFLM links: TFLM's `TF_LITE_ENSURE` embeds `__FILE__`, so `.rodata` grows with the length "
        "of the pico-tflmicro and checkout paths (+912 to +1,344 B on the three links first rebuilt from a git worktree without the flags below). ESP-IDF "
        "strips those paths itself (`CONFIG_COMPILER_HIDE_PATHS_MACROS`). To reproduce the "
        "committed RP2040 TFLM sizes from another path, add to both cmake configure lines "
        "(pico-tflmicro at `dfea53b`):",
        "",
        "```",
        "-DCMAKE_C_FLAGS=\"-mcpu=cortex-m0plus -mthumb -fmacro-prefix-map=<pico-tflmicro>=/tmp/claude-501/pico-tflmicro "
        "-fmacro-prefix-map=<checkout>=/Users/anirudh/mcugrad\"   # and the same for -DCMAKE_CXX_FLAGS",
        "```",
        "",
    ]
    return "\n".join(L)


if __name__ == "__main__":
    main()
