#!/usr/bin/env python3
"""Per-op host profile of a generated model: instrument a copy of model.c (timers around each
op_* call in model_run), run every testset.c image RUNS times, print mean us per op per image.

    python3 bench/profile_ops.py firmware/generated/<model> $TMPDIR/prof_<model> [-O2] [runs=5]

The copy (and its driver) lives in <workdir>; model.c itself is untouched. Host wall-clock only:
it says where a laptop spends time, not what a Cortex-M0+ or Xtensa core does
(results/MILESTONE_6.md, "Kernel optimisation")."""
import os
import re
import subprocess
import sys

d, wd = sys.argv[1], sys.argv[2]
opt = sys.argv[3] if len(sys.argv) > 3 else "-O2"
runs = int(sys.argv[4]) if len(sys.argv) > 4 else 5
os.makedirs(wd, exist_ok=True)
src = open(os.path.join(d, "model.c")).read()
body = src[src.index("void model_run("):]
calls = re.findall(r"^    (op_\d+_\w+)\((.*?)\);$", body, re.M)
kcall = {}
for fname, _ in calls:
    m = re.search(rf"static void {fname}\(.*?\n\{{\n    /\* (.*?) \*/\n    (mg_\w+)\((.*?)\);", src, re.S)
    kcall[fname] = (m.group(2), m.group(3))
new = ["#include <time.h>", "static unsigned long long prof_ns[%d];" % len(calls),
       "static unsigned long long now_ns(void){struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t);"
       " return (unsigned long long)t.tv_sec*1000000000ull+t.tv_nsec;}",
       "void model_run(const int8_t *input, int8_t *output)\n{\n    unsigned long long t0 = now_ns(), t1;"]
for i, (f, a) in enumerate(calls):
    new.append(f"    {f}({a}); t1 = now_ns(); prof_ns[{i}] += t1 - t0; t0 = t1;")
new.append("    (void)input; (void)output;\n}\nunsigned long long *prof_get(void){return prof_ns;}\n")
head = src[:src.index("void model_run(")]
head = head.replace('#include "model.h"', '#define _POSIX_C_SOURCE 199309L\n#include "model.h"')
open(os.path.join(wd, "model.c"), "w").write(head + "\n".join(new))
drv = r'''
#include <stdio.h>
#include "model.h"
#include "testset.h"
extern const int8_t testset_images[TESTSET_N][MODEL_INPUT_BYTES];
unsigned long long *prof_get(void);
static int8_t out[MODEL_OUTPUT_BYTES];
int main(void){ int r,i; unsigned long long *p = prof_get();
  model_run(testset_images[0], out); for(i=0;i<MODEL_NUM_OPS;i++) p[i]=0;
  for(r=0;r<RUNS;r++) for(i=0;i<TESTSET_N;i++) model_run(testset_images[i], out);
  for(i=0;i<MODEL_NUM_OPS;i++) printf("%d %.3f\n", i, p[i]/1000.0/(RUNS*(double)TESTSET_N));
  return 0; }
'''
open(os.path.join(wd, "drv.c"), "w").write(drv)
subprocess.run(["cc", "-std=c99", opt, f"-DRUNS={runs}", "-I", d, os.path.join(wd, "model.c"),
                os.path.join(wd, "drv.c"), os.path.join(d, "testset.c"), "-o", os.path.join(wd, "prof")],
               check=True)
out = subprocess.run([os.path.join(wd, "prof")], check=True, capture_output=True, text=True).stdout
rows, tot = [], 0.0
for line in out.splitlines():
    i, us = line.split()
    us = float(us)
    tot += us
    f = calls[int(i)][0]
    k, args = kcall[f]
    rows.append((f, k, args, us))
for f, k, args, us in rows:
    a = [s.strip() for s in args.split(",")]
    if k == "mg_conv2d_nhwc_s8":
        H, W, C, O, KH, KW, S, P, G = a[2], a[3], a[4], a[6], a[7], a[8], a[11], a[13], a[15]
        kind = "dw" if G != "1" else "conv"
        desc = f"{kind} {KH}x{KW} s{S} p{P} {H}x{W}x{C}->{O}"
    elif k == "mg_conv1x1_nhwc_s8":
        desc = f"conv 1x1 s{a[9]} p0 {a[2]}x{a[3]}x{a[4]}->{a[6]}"
    elif k == "mg_dwconv2d_nhwc_s8":
        desc = f"dw {a[6]}x{a[7]} s{a[10]} p{a[12]} {a[2]}x{a[3]}x{a[4]}->{a[4]}"
    elif k == "mg_fc_s8":
        desc = f"fc {a[2]}->{a[4]}"
    elif k == "mg_affine_s8":
        desc = f"affine n={a[1]} C={a[2]}"
    else:
        desc = k.replace("mg_", "").replace("_nhwc_s8", "").replace("_s8", "")
    print(f"{f:22s} {desc:34s} {us:9.2f} us {100 * us / tot:5.1f}%")
print(f"{'TOTAL':22s} {'':34s} {tot:9.2f} us")
