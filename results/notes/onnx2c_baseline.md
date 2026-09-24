# onnx2c baseline: a second code generator (static sizes only)

[onnx2c](https://github.com/kraiskil/onnx2c) compiles an ONNX graph into a single C file. Like
mcugrad it is ahead-of-time, allocates nothing at run time, and has no interpreter. So it answers
a different question from TFLM: how does mcugrad's generated C compare with another *code
generator* given the same trained int8 model? This note covers only model-only flash and static
RAM. No board is attached, so latency, on-device accuracy and stack stay `PENDING DEVICE`.

## Versions

| | |
|---|---|
| onnx2c | `kraiskil/onnx2c` master, commit **`a037accb6c074ef570b5068991cb1f2ab683b7a4`** (2026-08-09), submodule `onnx` at v1.19.0 (`57b9c6a`) |
| protobuf (build dep of onnx2c only) | v21.12 (3.21.12), built from source into `$TMPDIR/pb`. It was not installed on this machine and `brew` was left untouched |
| RP2040 | pico-sdk `$HOME/pico-sdk`, Arm GNU toolchain 15.3.rel1 (`$HOME/.arm-toolchain/...`), the same one the mcugrad and TFLM builds use |
| ESP32-S3 | ESP-IDF v5.5.5, IDF-pinned xtensa gcc 14.2.0 (`results/notes/esp32s3_build.md`) |

Nothing from onnx2c is vendored into the repo. It stays a tool in `$TMPDIR`. The repo holds its
*output* (`firmware/onnx2c/models/<model>/onnx2c.c`, verbatim) the same way `firmware/generated/`
holds mcugrad's.

## Commands

```sh
# onnx2c + protobuf, in $TMPDIR (= /tmp/claude-501 here)
git clone --recursive https://github.com/kraiskil/onnx2c.git $TMPDIR/onnx2c
git clone --depth 1 -b v21.12 https://github.com/protocolbuffers/protobuf.git $TMPDIR/pb-src
cd $TMPDIR/pb-src && cmake -S cmake -B build -DCMAKE_BUILD_TYPE=Release -Dprotobuf_BUILD_TESTS=OFF \
    -DCMAKE_INSTALL_PREFIX=$TMPDIR/pb -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  && cmake --build build -j6 && cmake --install build
cd $TMPDIR/onnx2c && PATH=$TMPDIR/pb/bin:$PATH cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=$TMPDIR/pb -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  && PATH=$TMPDIR/pb/bin:$PATH cmake --build build --target onnx2c -j6

# export + compile (same calibration pipeline as bench_codegen/export_tflite; tens of minutes)
cd /Users/anirudh/mcugrad
ONNX2C=$TMPDIR/onnx2c/build/onnx2c python3 bench/export_onnx.py      # --calib 512 default
python3 bench/compare_onnx2c_host.py                                 # host cross-check

# RP2040
export PATH=$HOME/.arm-toolchain/arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi/bin:$PATH
cd firmware/onnx2c/rp2040
for M in mnist_cnn cifar_mobilenet; do
  cmake -B build-$M -DPICO_SDK_PATH=$HOME/pico-sdk -DMCUGRAD_ONNX2C_MODEL=$M
  cmake --build build-$M -j4
done
cd ../../..
for M in mnist_cnn cifar_mobilenet; do
  arm-none-eabi-size -A firmware/onnx2c/rp2040/build-$M/mcugrad_onnx2c_bench.elf \
      > results/sizes/onnx2c/rp2040_$M.size
done

# ESP32-S3
export SSL_CERT_FILE=/etc/ssl/cert.pem; . $HOME/esp/esp-idf/export.sh
cd firmware/onnx2c/esp32s3
for M in mnist_cnn cifar_mobilenet; do
  idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -DMCUGRAD_ONNX2C_MODEL=$M set-target esp32s3
  idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -DMCUGRAD_ONNX2C_MODEL=$M build
  xtensa-esp32s3-elf-size -A build-$M/mcugrad_onnx2c_bench.elf > ../../../results/sizes/onnx2c/esp32s3_$M.size
  idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -DMCUGRAD_ONNX2C_MODEL=$M size \
      > ../../../results/sizes/onnx2c/esp32s3_$M.idfsize
done
cd ../../.. && python3 bench/collect_static.py          # rows runtime=onnx2c in results/device.csv
```

Everything above, including the clones and the ESP-IDF builds, ran inside the Claude Code
sandbox. None of it needed the sandbox turned off.

## What onnx2c can express, from its source

Read at the commit above (`src/nodes/*.h`):

| ONNX op | onnx2c | consequence for our per-channel int8 graph |
|---|---|---|
| `QLinearConv` | `name_scalar_input(4, "w_scale")` rejects any non-scalar weight scale (`// TODO: Support per-channel quantization`). Requant is `roundf(float(acc) * x_s*w_s/y_s) + y_zp`, cast to int8 with no saturation | **cannot express per-channel weights** |
| `ConvInteger` | `if (group != 1) ERROR("Unimplemented ...")`. Scalar zero points only, int32 output | **no depthwise** (cifar_mobilenet has 6 depthwise convs) |
| `MatMulInteger` / `QLinearMatMul` | zero points must be one element | per-tensor only |
| `DequantizeLinear` / `QuantizeLinear` | per-axis scale supported (`param_index = [i<axis>]`). Q uses `roundf(x / y_scale) + zp`, saturated | usable, via QDQ |
| `Conv` (f32) with `group` | grouped/depthwise supported | usable |

No integer-only form reproduces the graph. Re-quantizing the weights per-tensor for `QLinearConv`
would be a different model, and depthwise would still be missing. So the export is the
**closest faithful form: ONNX QDQ**.

## What was exported: `bench/export_onnx.py` (QDQ, stdlib protobuf)

- **Same graph.** It calls `bench/export_tflite.quantized_graph`, factored out of
  `export_tflite.build` with no behaviour change. That runs the pipeline `bench_codegen.py`
  uses: load `.mcg`, trace, `passes.optimize`, `collect_ranges(512)`,
  `quantize(per_channel=True)`. Weights are `results/weights/mnist-sgd-s0.mcg` and
  `cifar10-sgd-s0.mcg`.
- **Same constants in flash.** The int8 weights are the IR's bytes, transposed OHWI to OIHW
  (depthwise `[C,KH,KW,1]` to `[C,1,KH,KW]`); FC stays `[K,N]`. They keep their per-channel
  float32 scales (`DequantizeLinear axis=0`, or `axis=1` for FC). The int32 biases are the IR's,
  with scale `x_scale*w_scale_c`. Every activation `QuantizeLinear` uses that value's own
  mcugrad scale and zero point.
- **Graph shape.** Each `conv2d_fused` becomes `DQ(int8 act)` → `Conv(f32, DQ(w), DQ(b), group, pads)`
  → `[Relu]` → `Q(y_scale, y_zp)`. `matmul_fused` becomes `MatMul` + `Add` + `Q`. `avgpool2d` is
  `AveragePool` + `Q`, because mcugrad rounds the mean back to int8. `maxpool2d`, flatten and
  layout transposes stay in f32 with no requant. That is exact because maxpool is monotone.
  mcugrad's explicit conv padding (value = x_zp) becomes `Conv pads` with 0.0, which is the same
  thing.
- **Layout.** ONNX is NCHW. mcugrad's NCHW↔NHWC transposes are aliases. A flatten of an NHWC
  value gets an explicit `Transpose` so its element order is mcugrad's. The graph input keeps
  `testset.c`'s bytes: cifar starts with an int8 `Transpose`, while mnist (C=1) needs none.
- **Encoding.** ONNX `ir_version` 8, opset 13, hand-encoded protobuf wire format. There is no
  `onnx` package anywhere. `tests/test_onnx_export.py` decodes it with a 40-line stdlib reader.
  It checks header/IO, topological definition, the weight transposes against numpy, per-channel
  axes, bias scales, requant points and the NHWC flatten order.

**Deviation, stated precisely.** Storage (flash constants, int8 activations at every requant
point, int8 I/O) matches mcugrad. The arithmetic does not. onnx2c's C computes each conv and FC in
**float32**, on f32 copies of the weights that it dequantizes at run time into static RAM. The
requant is float `roundf(x / y_scale) + zp`, where mcugrad uses TFLite-style fixed-point
`SRDHM + RDBPOT`. So the rows are labelled `quant=int8_qdq`, not `int8`. The build also calls
`roundf` and links libm, where mcugrad's int8 path never links libm.

## Generated code

| model | `.onnx` | ONNX nodes | `onnx2c.c` | tensor unions (`MODEL_ARENA_BYTES`) |
|---|---|---|---|---|
| mnist_cnn | 12,185 B | 21 | 63,218 B | 81,600 B (4 unions) |
| cifar_mobilenet | 58,759 B | 90 | 939,080 B | 197,120 B |

onnx2c has no single arena. Its `unionize` pass (on by default) puts intermediate tensors into
static unions. `bench/export_onnx.union_bytes` sums each union's largest member, and the shim
`model.h` reports that sum as `MODEL_ARENA_BYTES`. It is part of `.bss`, so it is already inside
`static_ram_bytes`. It holds f32 activations (4× int8) and the run-time-dequantized f32 weights.
In mnist, the FC weight `784×10×4 = 31,360 B` is the biggest single member.

The C compiles clean as `-std=c99 -Wall -Wextra -pedantic` except for one `-Wunused-parameter`
(`shape` in the generated `Reshape`). So it is **not** `-Werror`-clean under this repo's flags,
and `bench/compare_onnx2c_host.py` builds it without `-Werror`.

`firmware/onnx2c/models/<model>/model.c` is a 5-line shim. It `#include`s `onnx2c.c` verbatim
and defines `model_run()`, which calls onnx2c's `entry()`. The firmware projects are
`firmware/onnx2c/{rp2040,esp32s3}`. They compile the unmodified board hooks
(`firmware/{rp2040,esp32s3/main}/main.c`), `firmware/common/bench_main.c` and
`firmware/generated/<model>/testset.c`, exactly like `firmware/tflm/`. So they carry the same
test-set bytes and the same UART contract.

## Host cross-check (real, this machine)

`python3 bench/compare_onnx2c_host.py` runs onnx2c's C and mcugrad's host build
(`firmware/generated/<model>/host_build`, which is bit-exact with the int8 simulator per
`results/host_bitexact.csv`) on every image of the flashed test set. Logs are in
`results/logs/host/onnx2c_vs_mcugrad_<model>.log`.

| model | n | argmax agree | identical int8 logit vectors | differing logit elements | max \|Δ\| | mcugrad top-1 | onnx2c top-1 |
|---|---|---|---|---|---|---|---|
| mnist_cnn | 1000 | **1000/1000** | 873/1000 | 144/10000 | 1 | 982 | 982 |
| cifar_mobilenet | 400 | **395/400** | 1/400 | 1951/4000 | 3 | 333 | 334 |

The graph is the same: mnist agrees on every argmax and 87% of logit vectors are byte-identical.
It is not bit-exact because of the float32 requant, and the differences compound over
cifar_mobilenet's 14 requant points. The ±1 LSB differences grow to at most 3, and 5 argmaxes
flip. Accuracy on the flashed sets is equal within one image.

## Static sizes (real links, `size -A`)

`flash` is the whole image, `bench/collect_static.parse_size`. `model-only` subtracts the embedded
test set, `TESTSET_N × (MODEL_INPUT_BYTES + 1)`: 785,000 B for mnist_cnn (1000 images) and
1,229,200 B for cifar_mobilenet (400 images). This is the same subtraction
`bench/make_tables.device()` makes. `static RAM` is `.data + .bss` plus the RAM sections beside
them.

| board | model | runtime | flash | model-only flash | static RAM | source |
|---|---|---|---|---|---|---|
| rp2040 | mnist_cnn | mcugrad | 838,112 | 53,112 | 23,880 | `results/sizes/rp2040_mnist_cnn.size` |
| rp2040 | mnist_cnn | **onnx2c** | 842,584 | **57,584** | **97,640** | `results/sizes/onnx2c/rp2040_mnist_cnn.size` |
| rp2040 | mnist_cnn | tflm | 961,368 | 176,368 | 66,536 | `results/sizes/tflm/rp2040_mnist_cnn.size` |
| rp2040 | cifar_mobilenet | mcugrad | 1,333,456 | 104,256 | 31,720 | `results/sizes/rp2040_cifar_mobilenet.size` |
| rp2040 | cifar_mobilenet | **onnx2c** | 1,334,824 | **105,624** | **208,360** | `results/sizes/onnx2c/rp2040_cifar_mobilenet.size` |
| rp2040 | cifar_mobilenet | tflm | 1,456,800 | 227,600 | 112,296 | `results/sizes/tflm/rp2040_cifar_mobilenet.size` |
| esp32s3 | mnist_cnn | mcugrad | 989,967 | 204,967 | 29,956 | `results/sizes/esp32s3_mnist_cnn.size` |
| esp32s3 | mnist_cnn | **onnx2c** | 989,967 | **204,967** | **103,708** | `results/sizes/onnx2c/esp32s3_mnist_cnn.size` |
| esp32s3 | mnist_cnn | tflm | 1,079,351 | 294,351 | 69,924 | `results/sizes/tflm/esp32s3_mnist_cnn.size` |
| esp32s3 | cifar_mobilenet | mcugrad | 1,473,239 | 244,039 | 37,796 | `results/sizes/esp32s3_cifar_mobilenet.size` |
| esp32s3 | cifar_mobilenet | **onnx2c** | 1,477,351 | **248,151** | **214,428** | `results/sizes/onnx2c/esp32s3_cifar_mobilenet.size` |
| esp32s3 | cifar_mobilenet | tflm | 1,597,003 | 367,803 | 115,708 | `results/sizes/tflm/esp32s3_cifar_mobilenet.size` |

The ESP32-S3 `flash` values equal `idf.py size` "Total image size" to the byte (989,967 and
1,477,351). The `.idfsize` files beside the `.size` files record this.

What the numbers say:

- **Flash: onnx2c ≈ mcugrad.** Model-only, onnx2c is +4.5 KB (mnist) and +1.4 KB (cifar) on
  RP2040, and +0.0 KB / +4.1 KB on ESP32-S3 (the two ESP32-S3 `mnist_cnn` images are both
  989,967 B: `.flash.text` pads to the same 85,480 B, `.dram0.bss` differs). Against the
  mcugrad sizes from before the int8 kernel optimisation (its larger, faster conv kernels,
  `results/MILESTONE_6.md`) these were +4.6 / +9.2 KB and +0.8 / +5.9 KB. Both keep int8 weights in `.rodata` and emit
  straight-line per-layer loops. onnx2c's code is larger: it fully specialises every node's
  loops, the source is 939 KB for cifar, and it carries libm `roundf` plus soft-float division
  on RP2040. Both are far below TFLM's interpreter (+118 to +124 KB on RP2040).
- **Static RAM: onnx2c is 3.3× to 6.6× mcugrad**, and above TFLM too. That comes from the form,
  not the planner: f32 intermediates are 4× the int8 bytes, and the weights are dequantized into
  f32 RAM buffers before each layer. onnx2c's `unionize` reuse is greedy by first free slot, but
  even a perfect planner could not recover the 4×.
- Both cifar_mobilenet builds fit: RP2040 208 KB of 264 KB SRAM, ESP32-S3 DIRAM 253,523 of 341,760 B
  (`idf.py size`, `.bss` 202,632 B).

## Not done / caveats

- No latency, accuracy-on-device or stack numbers (no board). The rows are `PENDING DEVICE`
  there, and `arena_bytes` is the static union total above, not a run-time measurement.
- `quant=int8_qdq` is a new value of the `quant` column. It is documented in
  `results/schema.md`. It is not the integer-only int8 of the mcugrad and TFLM rows.
- Determinism: the files the firmware was built from were first written from IR JSON dumps of
  the same `quantized_graph` calls. Afterwards the full
  `ONNX2C=... python3 bench/export_onnx.py` run above rewrote all eight files under
  `firmware/onnx2c/models/`, and `shasum -a 256` shows every one of them **byte-identical**. So the
  exporter and onnx2c are deterministic, and the linked C is what the command produces.
