# Verification of M2 (device harness) and M4 (like-for-like baselines)

Verifier's report, written against tree `e9f6283`. Everything here was read from the committed
source; compiler flags and linker facts come from the build trees in the main checkout
(`firmware/**/build-*/`, gitignored, read-only) and are labelled "build tree". No board was
available: no device log exists (`results/logs/device/` is absent), so **every latency, accuracy,
stack and arena cell for a board is `PENDING DEVICE`** (`results/device.csv`). Verdicts below are
about whether the harness, as written and as built, can produce the claimed numbers, not about
numbers it has produced.

Paths: `bench_main.c` = `firmware/common/bench_main.c`, `rp2040/main.c` = `firmware/rp2040/main.c`,
`esp/main.c` = `firmware/esp32s3/main/main.c`, `tflm_main.cc` = `firmware/tflm/common/tflm_main.cc`.
Both baselines reuse the board hooks unmodified (`firmware/tflm/rp2040/CMakeLists.txt:87`,
`firmware/tflm/esp32s3/main/CMakeLists.txt:5`, `firmware/onnx2c/rp2040/CMakeLists.txt:29`,
`firmware/onnx2c/esp32s3/main/CMakeLists.txt:8`). onnx2c uses `bench_main.c` itself and swaps only
`model.c` (`firmware/onnx2c/models/<m>/model.c`: `entry(...)` behind the same `model_run`), so its
rows equal mcugrad's wherever `bench_main.c` / `main.c` are the evidence.

## M2 requirement table

| requirement | board / runtime | file:line evidence | verdict | note |
|---|---|---|---|---|
| per-inference timing, hardware timer | RP2040, mcugrad + onnx2c | `rp2040/main.c:17-21`, `bench_main.c:91-97` | **PARTIAL** | `us` is a true 1 MHz hardware timer (`time_us_64()`, 64-bit, no wrap). `cycles` is **not a cycle count**: `time_us_64() * (clk_sys/1e6)` (`main.c:19`). The Cortex-M0+ has no DWT, so this is microseconds x 125, always a multiple of 125, resolution 1 us (= 125 cycles). `cycles_median` and `us_median` are therefore one measurement, not two (`cycles ~ 125 x us`; the cycles bracket is additionally widened by two `time_us_64` reads). `results/schema.md:69` says "DWT / ccount", which is wrong for this board. Wrap: `s_cycles[i] = c1 - c0` in `uint32_t` (`bench_main.c:96`) is correct mod 2^32 (the multiply truncates consistently); aliasing needs an inference > 34.4 s. |
| same | RP2040, TFLM | `tflm_main.cc:153-159`, same `rp2040/main.c` | **PARTIAL** | Identical hooks and identical caveat. |
| same | ESP32-S3, all three | `esp/main.c:18-19`, `bench_main.c:91-97` | **MET** | `esp_cpu_get_cycle_count()` = Xtensa CCOUNT, a true CPU-cycle counter at `esp_clk_cpu_freq()` (240 MHz, `sdkconfig.defaults:2-3`); `esp_timer_get_time()` = 64-bit us. CCOUNT wraps every 17.9 s; the `c1 - c0` mod 2^32 handles it. Not covered: FreeRTOS tick/interrupts are not masked during the timed region (same for every image). Under QEMU `-icount` CCOUNT is not a cycle (`esp/main.c:60-83`, `results/notes/emulation.md`); that is for the emulator rows only. |
| timed region contains only the model call | mcugrad / onnx2c | `bench_main.c:91-95` | **MET** | `model_run(testset_images[i], s_out)` is bracketed by `bench_cycles/bench_micros` and nothing else; `argmax8`, `correct++` and the `BENCH_DUMP_ARGMAX` printing (`:98-110`) are after `c1`. The two timer reads at each edge are inside the `cycles` window only. |
| same | TFLM | `tflm_main.cc:152-155` | **MET** | Input copy (`:152`) is before `c0`; only `interpreter.Invoke()` is timed. See finding F4: TFLM reads its input from RAM, mcugrad/onnx2c from XIP flash. |
| arena high-water | mcugrad, onnx2c | `bench_main.c:127`, `firmware/generated/mnist_cnn/model.h:10`, `model.c:390` | **PARTIAL** | `arena_bytes` is the compile-time `MODEL_ARENA_BYTES` = the planner's size of the static `mg_arena`; nothing on the device measures use. Correct by construction (the host oracle proves the plan), but it is a capacity, not a measurement. onnx2c's `MODEL_ARENA_BYTES` is the *sum of its static tensor unions* (`firmware/onnx2c/models/mnist_cnn/model.h:11-15`, 81,600), a different quantity from mcugrad's planned peak (7,840). |
| arena high-water | TFLM | `tflm_main.cc:187-189` | **MET** (measured) / **PARTIAL** (right-sizing) | `arena_bytes = interpreter.arena_used_bytes()` (measured after `AllocateTensors`) and `arena_capacity_bytes = sizeof g_arena`. The capacity is **not right-sized**: `TFLM_ARENA_BYTES` defaults to 47,744 (mnist) / 98,304 (cifar) (`firmware/tflm/models/*_model.h:15`) against 10,368 / 46,800 used (host, `results/MILESTONE_8.md:223-225`). A tight build exists only for RP2040 mnist (`-DMCUGRAD_TFLM_ARENA_BYTES=10368`, `firmware/tflm/rp2040/CMakeLists.txt:100-103`, `results/sizes/tflm/rp2040_mnist_cnn.tight-arena-10368.size`), with a host-measured number not yet confirmed on a board (`MILESTONE_8.md:297-299`). `results/device.csv` and the paper use the generous capacity, so TFLM static RAM is 66,536 vs 29,160 B tight. See F2. |
| stack high-water | RP2040, all three | `rp2040/main.c:14,43-46,35-41`, `bench_main.c:22-33`, CMake `PICO_STACK_SIZE=0x1000` (`firmware/rp2040/CMakeLists.txt:24`, tflm `:97`, onnx2c `:38`) | **PARTIAL** | Paint method. Range painted: `[__StackBottom, frame_address(0) - STACK_PAINT_MARGIN)`, margin 128 B, at the top of `main()` before clock/stdio init. Stack = all of SCRATCH_Y: `.stack_dummy 0x20041000 size 0x1000`, `__StackTop 0x20042000` (build-tree `.elf.map`, identical in the three RP2040 links). Reported value = 4096 - first-dirty-word offset from the bottom. Conservative (over-reports): the 128 B margin, main's frame and pre-`main` init are counted as used. Whole-program: includes `vprintf` and TinyUSB/IRQ frames, not only the model. Overflow is detected only after the fact and only if the whole 4 KiB is dirty (`main.c:39`); an overflow would run into SCRATCH_X (core 1's stack region in the TFLM link, `.stack1_dummy 0x20040000`, unused). |
| stack high-water | ESP32-S3, all three | `esp/main.c:53-58`, `sdkconfig.defaults:10` | **MET** | `CONFIG_ESP_MAIN_TASK_STACK_SIZE (16384) - uxTaskGetStackHighWaterMark(NULL)`. **Units are bytes on ESP-IDF**: `portSTACK_TYPE` is `uint8_t` (`$HOME/esp/esp-idf/components/freertos/FreeRTOS-Kernel/portable/xtensa/include/freertos/portmacro.h:88`), and `prvTaskCheckFreeStackSpace` counts 0xA5 bytes then divides by `sizeof(StackType_t)` = 1 (`.../FreeRTOS-Kernel/tasks.c:4807-4820`; `uxTaskGetStackHighWaterMark` at `:4867-4888`). Main task only; ISRs run on a separate stack, so they are not counted (RP2040's number includes them: the two boards' stack numbers measure slightly different things). |
| flash size "from the map file" | RP2040 | `rp2040/main.c:33` (symbols `__flash_binary_start/end`); `bench/collect_static.py:95-112` (`parse_size`); `bench/collect_linkmap.py` | **PARTIAL** | Three different sources, one winning: (1) the board prints `__flash_binary_end - __flash_binary_start`; (2) `results/sizes/<board>_<model>.size` = sysv `size -A` of the ELF, summed by `collect_static.parse_size`, **wins** in `device.csv` (`collect_static.py:155-158` uses the log only if the size file is missing); (3) the GNU-ld `.map` is read only by `bench/collect_linkmap.py`, which produces `results/sizes/linkmap.csv`, `LINKMAP.md` and (via `make_tables.py:561`) `paper/tables/linkmap.tex`, and **asserts every link's model/runtime/platform/testset group sum equals the `.size` total to the byte**. So "from the map file" means: the per-group attribution comes from the `.map`; the headline total comes from `size -A` and is cross-checked against the `.map`. Symbol vs size file (build tree, mnist_cnn): mcugrad 837,956 vs 838,112 (-156 B), TFLM 961,380 vs 961,368 (+12), onnx2c 842,588 vs 842,584 (+4). Static RAM: symbols omit `.ram_vector_table` (-184..-192 B). Negligible but not equal. |
| flash size | ESP32-S3, all three | `esp/main.c:35-51`; `results/sizes/README.md` ("verified" table) | **PARTIAL** | The board prints `esp_image_verify(...)->image_len`: header + segments + checksum pad + SHA-256 (`esp_image_format.c:581-606,1004`), i.e. the `.bin` length (989,967 -> 990,080 for mnist). `idf.py size` "Total image size" equals the `.size` section sum exactly (989,967); the printed value is ~110-121 B larger. `collect_static` again prefers the `.size` file. Under QEMU it prints `SEE_IDF_SIZE` (`BENCH_SKIP_IMAGE_VERIFY`, `esp/main.c:37-42`, `bench_main.c:133`). `idf.py size` itself is not a script; the `.idfsize` files are pasted provenance, unread by code. |
| flash size | TFLM | `tflm_main.cc:193-199` | same as above | Same hooks, same two-source story. |
| fixed serial format | all | `bench_main.c:81-135`, `tflm_main.cc:105-200`; consumed by `firmware/parse_uart.py:14-25`, `bench/collect_static.py:66-68,152-158` | **MET** | `MCUGRAD_BEGIN`, `MCUGRAD_RESULT k=v` lines, `MCUGRAD_DONE`; `parse_uart.parse` refuses a log without `MCUGRAD_DONE` and `main()` refuses missing keys. Key order below. `tests/test_device_logs.py` mirrors the format; `bench/check_like_for_like.py` check (e) guards the key sets. |

### MCUGRAD_RESULT keys in print order

| order | mcugrad / onnx2c (`bench_main.c`) | TFLM (`tflm_main.cc`) |
|---|---|---|
| 0 (ESP32-S3 only, before BEGIN, all three images, `esp/main.c:91`) | `heap_free_bytes` | `heap_free_bytes` |
| 1 | `board model quant` | `board model quant` **`runtime=tflm`** |
| 2 | `clock_hz` | `clock_hz` |
| 3 | `runs n_images correct accuracy` | same |
| 4 | `cycles_{min,mean,max,run_medians,median}` | same |
| 5 | `us_{min,mean,max,run_medians,median}` | same |
| 6 | `arena_bytes` | `arena_bytes` **`arena_capacity_bytes`** |
| 7 | `stack_high_water_bytes static_ram_bytes flash_bytes` | same |

Consumers: `parse_uart.COLS` needs `board model quant n_images accuracy cycles_median us_median
arena_bytes static_ram_bytes flash_bytes stack_high_water_bytes`, all printed by both; `collect_static.FROM_LOG`
adds `clock_hz`. Printed but consumed by nothing: `runtime`, `arena_capacity_bytes`,
`heap_free_bytes`, `runs`, `correct`, all `*_min/_mean/_max/_run_medians`. Only the TFLM image
prints `runtime=` and `arena_capacity_bytes`; mcugrad and onnx2c logs cannot identify their
runtime from content (the collector uses the directory). Error lines `MCUGRAD_ERROR ...` (TFLM only),
`MCUGRAD_WARN` (RP2040 stack), `MCUGRAD_ARGMAX` and `EMU_CALIB_CCOUNT` (opt-in) are not data rows.

## M4 requirement table

| item | evidence | verdict | note |
|---|---|---|---|
| same `testset.c` | mcugrad: `${MCUGRAD_MODEL_DIR}/testset.c` (`firmware/rp2040/CMakeLists.txt:19`, `firmware/esp32s3/main/CMakeLists.txt:6`); TFLM `${MCUGRAD_GEN_DIR}/testset.c` (`tflm/rp2040/CMakeLists.txt:90`, `tflm/esp32s3/main/CMakeLists.txt:8`); onnx2c `${MCUGRAD_GEN_DIR}/testset.c` (`onnx2c/rp2040/CMakeLists.txt:32`) / `${GEN_DIR}` (`onnx2c/esp32s3/main/CMakeLists.txt:11`); baselines default to `firmware/generated/<model>` | **MET** (by convention) | Baselines are tied to `firmware/generated/<model>`; the mcugrad image is tied only by the caller passing `-DMCUGRAD_MODEL_DIR=firmware/generated/<model>` (its default is the stub; `bench/run_emulated.py:421` does it right). `bench/check_like_for_like.py` (b) checks the baselines and that the mcugrad image takes `model.c` and `testset.c` from one dir. |
| same board hook `main.c` | all six CMakes compile `firmware/rp2040/main.c` or `firmware/esp32s3/main/main.c` unmodified | **MET** | |
| RP2040 build type / `-O` | all three: `if(NOT CMAKE_BUILD_TYPE) set(CMAKE_BUILD_TYPE Release)` (`rp2040:6-8`, `tflm/rp2040:20-22`, `onnx2c/rp2040:19-21`); `PICO_STACK_SIZE=0x1000` all three; `-Wall -Wextra` all three | **MET** | Build tree `flags.make`: `-mcpu=cortex-m0plus -mthumb -g -O3 -DNDEBUG -std=gnu11 -Wall -Wextra -ffunction-sections -fdata-sections` for all three images' own sources. The TFLM library target `pico-tflmicro` is also `-O3 -DNDEBUG` (build-tree `pico-tflmicro-build/.../flags.make`); it applies no `-O` of its own and inherits the parent's `CMAKE_BUILD_TYPE`. The pico-tflmicro checkout that build used (`PICO_TFLMICRO_PATH=/tmp/claude-501/pico-tflmicro`, from `CMakeCache.txt`) is **not on disk**, so its CMakeLists cannot be read; no FetchContent copy exists. Effective flags are taken from `flags.make`. |
| ESP32-S3 optimisation | `sdkconfig.defaults:4` `CONFIG_COMPILER_OPTIMIZATION_PERF=y` identical in all three; build tree: `-O2` on every mcugrad / onnx2c / TFLM-harness source | **PARTIAL** | **TFLM's managed component compiles at `-O3`**: `espressif__esp-tflite-micro/CMakeLists.txt:136` puts `-O3` in `common_flags`, appended after IDF's `-O2` (build tree: `-O2 ... -O3` on `micro_interpreter.cc` and `esp_nn/conv.cc`; only `esp_nn/depthwise_conv.cc` is forced to `-O2`, `:149-150`). mcugrad's and onnx2c's generated model code is `-O2`. See F1. TFLM additionally sets `CONFIG_COMPILER_CXX_EXCEPTIONS=n` (`tflm/esp32s3/sdkconfig.defaults:22`), harmless for the model code. Stack size, baud, flash size, partitions (md5 identical) match. |
| `BENCH_RUNS` default | `bench_main.c:12-14` = 5; `tflm_main.cc:40-42` = 5 | **MET** | No CMake sets it; only the QEMU runs override it to 1 (`bench/run_emulated.py:87`), and the onnx2c ESP CMake has no `MCUGRAD_EXTRA_DEFS` hook (F11). |
| warm-up rule | `bench_main.c:87` one untimed `model_run` on image 0; `tflm_main.cc:146-147` same with `Invoke()` | **MET** | Identical. One warm-up pass is cheap; runs 1-4 are the real warm cache and the median over run-medians absorbs run 0. |
| median protocol | `bench_main.c:35-68` vs `tflm_main.cc:52-80` | **MET** | Identical `cmp_u32`, `median_sorted`, `sort_median`, `stats` and key names; accuracy from run 0 only. |
| model bytes from the same weights | `bench/export_tflite.py:6-8,196-205` and `bench/bench_codegen.py:7,148-151`: same `.mcg` (`results/weights/{mnist,cifar10}-sgd-s0.mcg`), same trace / optimize / `collect_ranges(512)` / `quantize(per_channel=True)`, both `mcugrad.seed(0)`; `results/MILESTONE_8.md:93` re-exported after the float32-scale fix; host cross-check bit-identical, 0/10000 differing logits on both models (`MILESTONE_8.md:154-169`) | **MET** | Strongest evidence of the lot: identical output bits. Weak point: no content hash ties `.tflite`, `model.c` and the `.mcg` (git dates: `.mcg` 2026-09-22, `.tflite` 2026-09-22, `model.c` 2026-10-03 by bit-identical perf commits). onnx2c: `firmware/onnx2c/models/<m>/<m>.onnx` from `bench/export_onnx.py`, same graph but **int8 Q/DQ with float32 arithmetic** (`quant=int8_qdq`, `bench/collect_static.py:136-140`), so it is a same-weights, not same-arithmetic, baseline (by design, `results/notes/onnx2c_baseline.md`). |

## Findings

| id | severity | finding | suggested fix |
|---|---|---|---|
| F1 | MEDIUM | ESP32-S3: esp-tflite-micro builds at `-O3`, mcugrad/onnx2c model code at `-O2`. RP2040 is `-O3` everywhere. "Same compiler flags" is false for one board. The bias favours TFLM, so a speedup claim is conservative, but the sentence in the paper must not say "same flags" for ESP32-S3. | Add `target_compile_options(${COMPONENT_LIB} PRIVATE -O3)` to `firmware/esp32s3` and `firmware/onnx2c/esp32s3` main CMakes (and re-collect), or state the asymmetry. |
| F2 | MEDIUM | TFLM arena is not right-sized in the shipped images (47,744 / 98,304 B against 10,368 / 46,800 used). `device.csv` / paper TFLM static RAM (66,536 / 112,296 RP2040) is inflated 2-3x vs tight; the tight RP2040 mnist build is host-measured, unconfirmed on a board, and no tight build exists for cifar or ESP32-S3. The arena columns also differ in meaning (mcugrad activation peak; TFLM used = tensors + metadata + persistent; onnx2c = sum of static unions). | Report TFLM RAM as `arena_bytes`-tight for both models and boards once a board has printed `arena_bytes`; footnote the three arena definitions. |
| F3 | LOW-MEDIUM | Upstreams are unpinned in the build files: `firmware/tflm/rp2040/CMakeLists.txt:41` `GIT_TAG main`; `results/MILESTONE_8.md:246` `git clone --depth 1`; ESP uses `espressif/esp-tflite-micro "~1.3.0"` and `dependencies.lock` is untracked. `MILESTONE_8.md:5-6` says "pinned by commit" (`dfea53b`). A rebuild may not reproduce the committed `.size` files. | Pin `GIT_TAG dfea53b...` and commit `firmware/tflm/esp32s3/dependencies.lock`. |
| F4 | LOW | TFLM copies each image into its RAM arena before timing; mcugrad/onnx2c read it from XIP flash inside the timed region (mcugrad's first op is a transpose, so the flash read is ~784 B once). Flatters TFLM slightly; conservative for mcugrad. | None needed; keep the note. |
| F5 | LOW | RP2040 `cycles` is `us * 125` (see M2 table); `schema.md:69` wrongly cites DWT. The paper must not present RP2040 cycles as an independent measurement or quote cycles/MAC from it as a cycle count. | Fix schema wording; label the RP2040 column "derived". |
| F6 | LOW | Stack numbers are not comparable across boards (RP2040: includes ISR/printf/pre-main/128 B margin, fixed 4 KiB; ESP32-S3: main task only, 16 KiB). Silent overflow possible on RP2040 if a model needs > 4 KiB. | Compare within a board only; keep the post-hoc warning. |
| F7 | LOW | Board-printed flash/RAM differ from the `.size` cells by up to 156 B (RP2040) / ~121 B (ESP32-S3). The `.size` file wins, so tables are self-consistent. | None. |
| F8 | LOW | mcugrad `arena_bytes` is a constant, not a measurement; no on-device check that the plan is sufficient. | Covered by the host oracle; state it. |
| F9 | INFO | Nothing was measured on a board. M2 is verified as "harness complete, builds, parses"; the on-device runs are the open item. `check_like_for_like.py` cannot see compiler flags (they need a build tree), so F1 is documented here only. | |
| F10 | INFO | RP2040 timing runs with USB-CDC and its IRQs live and no interrupt masking; same for all images, so it adds equal noise, not bias. | |
| F11 | INFO | `firmware/onnx2c/esp32s3/main/CMakeLists.txt` lacks the `MCUGRAD_EXTRA_DEFS` hook the other two ESP images have, so onnx2c cannot be emulated with `BENCH_RUNS=1`. Defaults still match. | |

## Mechanical guard

`python3 bench/check_like_for_like.py` (tests: `tests/test_like_for_like.py`) re-checks, one line per
check: (a) the three RP2040 CMakes share the `CMAKE_BUILD_TYPE` default and `PICO_STACK_SIZE`;
(b) every image compiles `<generated dir>/testset.c`, baselines defaulting to
`firmware/generated/<model>`; (c) the three `sdkconfig.defaults` agree on
`CONFIG_COMPILER_OPTIMIZATION_*`, `CONFIG_ESP_MAIN_TASK_STACK_SIZE`,
`CONFIG_ESP_CONSOLE_UART_BAUDRATE`, `CONFIG_ESPTOOLPY_FLASHSIZE`; (d) `BENCH_RUNS` defaults match;
(e) the `MCUGRAD_RESULT` keys of `bench_main.c` are a subset of `tflm_main.cc`'s and cover everything
`parse_uart` / `collect_static.FROM_LOG` consume (symmetric difference printed: today only
`runtime` and `arena_capacity_bytes`, TFLM-only). It passes on this tree. It does not see F1-F4:
those need a build tree or an upstream checkout.
