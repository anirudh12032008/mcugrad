# Milestone 7 — on-device benchmark firmware: real cross-builds, device cells PENDING DEVICE

macOS 27.0 (arm64), Python 3.14.5, git `ea719dc` (+ uncommitted M7 work); re-measured at `fa072e4`
(+ uncommitted M9 work) after the float32-scale quantizer fix, the `BENCH_RUNS=5` protocol and the
400-image CIFAR test set.
**No board is attached** (`ls /dev/tty.usb*` — none), so every latency / accuracy / stack cell is
`PENDING DEVICE`. What M6 could not do at all — cross-compile and *link* a real image — now runs:
the RP2040 `.uf2` builds, and `flash_bytes` / `static_ram_bytes` below are measured from the ELF.

**All six `runtime=mcugrad` rows of `results/device.csv` now carry real static numbers.** Two
things that were open at the end of M7 are closed: ESP-IDF v5.5.5 is installed and all three
models link for the ESP32-S3 (`results/notes/esp32s3_build.md`), and `cifar_mobilenet`'s flash
test set is 400 images, which makes it link on the RP2040 too
(`results/MILESTONE_6.md`, "Flash: the CIFAR test set is 400 images"). The `runtime=tflm` rows
live in the same CSV now; `results/MILESTONE_8.md` owns them.

## Toolchains installed (this machine)

| tool | version | where | how |
|---|---|---|---|
| cmake | 4.4.3 | `/opt/homebrew/bin/cmake` | `brew install cmake` |
| arm-none-eabi-binutils | 2.47 | `/opt/homebrew/bin` | `brew install arm-none-eabi-binutils` |
| arm-none-eabi-gcc (Homebrew) | 16.2.0 | `/opt/homebrew/bin` | `brew install arm-none-eabi-gcc` — **cannot link**, see below |
| **Arm GNU Toolchain** | 15.3.Rel1 (Build arm-15.149), gcc 15.3.1 20260627 | `$HOME/.arm-toolchain/arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi` | tarball, below |
| picotool | 2.3.1 | `/opt/homebrew/bin/picotool` | `brew install picotool` |
| pico-sdk | 2.1.1 (`bddd20f`), tinyusb 0.18.0 | `$HOME/pico-sdk` | `git clone --depth 1 --branch 2.1.1` + `git submodule update --init` |
| xtensa-esp-elf-gcc | crosstool-NG esp-16.1.0_20260609, gcc 16.1.0 | `$HOME/.espressif-toolchain/xtensa-esp-elf` | tarball, below |
| **ESP-IDF** | **v5.5.5**, commit `b774170ff46c393eeb5e495ea37936038d3f4f4f` | `$HOME/esp/esp-idf` | `git clone --depth 1 --branch v5.5.5 --recursive --shallow-submodules` + `./install.sh esp32s3` |
| xtensa-esp-elf-gcc (IDF-pinned) | crosstool-NG esp-14.2.0_20260121, gcc 14.2.0 | `$HOME/.espressif/tools/xtensa-esp-elf/esp-14.2.0_20260121` | installed by `./install.sh` |
| esptool / esp-idf-size | 4.12.0 / 1.7.1 | IDF python env | installed by `./install.sh` |

(The ESP-IDF rows were `not installed` when M7 first ran; the install and its disk accounting
are in `results/notes/esp32s3_build.md`.)

### Two install deviations from the task script, and why

1. **Homebrew's `arm-none-eabi-gcc` ships no newlib.** It compiles but cannot link a pico-sdk
   image: `arm-none-eabi-gcc: fatal error: cannot read spec file 'nosys.specs': No such file or
   directory`, and there is no `libc.a` anywhere in the Cellar. `brew install --cask
   gcc-arm-embedded` is a `.pkg` into `/Applications` and needs `sudo`, which is not available
   non-interactively, so the same Arm release was taken as a tarball into `$HOME`:

   ```
   mkdir -p $HOME/.arm-toolchain && cd $HOME/.arm-toolchain
   curl -fsSLO "https://gitlab.arm.com/api/v4/projects/tooling%2Fgnu-toolchains-for-arm/packages/generic/gnu-toolchain/15.3.rel1/arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi.tar.xz"
   shasum -a 256 arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi.tar.xz
   # 376808a59ca209c1413236f1c6a509e33da4b29857ab28642b9927cf3048af55  (observed)
   tar xf arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi.tar.xz
   ```
   `arm-none-eabi-size` / `-nm` used below are this toolchain's (binutils 2.45), not Homebrew's.

2. **`pico_add_extra_outputs()` wants to `FetchContent` and build picotool**, which fails in this
   sandbox (it cannot create a nested `.git/` inside the work tree). `brew install picotool` gives
   the prebuilt 2.3.1 plus its CMake package config, so the build is pointed at it:
   `-Dpicotool_DIR=/opt/homebrew/Cellar/picotool/2.3.1/lib/cmake/picotool`. On a normal machine
   with network access this flag can be dropped and the SDK will fetch picotool itself.

### Xtensa bare toolchain (no ESP-IDF)

```
mkdir -p $HOME/.espressif-toolchain && cd $HOME/.espressif-toolchain
curl -fLO https://github.com/espressif/crosstool-NG/releases/download/esp-16.1.0_20260609/xtensa-esp-elf-16.1.0_20260609-aarch64-apple-darwin.tar.xz
shasum -a 256 xtensa-esp-elf-16.1.0_20260609-aarch64-apple-darwin.tar.xz
# be4eb81c12c9bbf6ead79c758bfa81b8e6ec9a695372f946ac924c70c32f273d  (observed)
tar xf xtensa-esp-elf-16.1.0_20260609-aarch64-apple-darwin.tar.xz
```
74 MB download, 626 MB extracted. Release tag `esp-16.1.0_20260609`, asset
`xtensa-esp-elf-16.1.0_20260609-aarch64-apple-darwin.tar.xz`.

## RP2040 firmware — real `.uf2`, real static sizes

Models built: all three of `firmware/generated/` — `mnist_cnn` (trained), `cifar_mobilenet`
(trained) and `cifar_mobilenet_randinit`.

`cifar_mobilenet` **did not** link when M7 first ran, because its flash test set was 1000 images:

```
ld: mcugrad_bench.elf section `.rodata' will not fit in region `FLASH'
ld: region `FLASH' overflowed by 1071796 bytes
```
1000 CIFAR-10 images are 1000 x 3072 = 3,072,000 B of `const`, which alone exceeds the Pico's
2 MB. The lead has since cut the emitted set to **400 images** (1,229,200 B of `const`;
`results/MILESTONE_6.md`), and `make m7-firmware` now links it: `.bin` 1,325,644 B, 63.2 % of
the Pico's 2 MiB. Both its size cells are real below.

`make m7-firmware` still reports a model that fails to link with a `!!! rp2040 link FAILED` line,
deletes any stale `results/sizes/rp2040_<model>.size`, and carries on with the remaining models
so `results/device.csv` is still rewritten.

```
export PATH=$HOME/.arm-toolchain/arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi/bin:/opt/homebrew/bin:$PATH
export PICO_SDK_PATH=$HOME/pico-sdk
cd firmware/rp2040
cmake -B build-mnist_cnn -DMCUGRAD_MODEL_DIR=$PWD/../generated/mnist_cnn \
      -Dpicotool_DIR=/opt/homebrew/Cellar/picotool/2.3.1/lib/cmake/picotool
cmake --build build-mnist_cnn -j
```
Links clean. Our own translation units (`main.c`, `common/bench_main.c`, the generated `model.c`
and `testset.c`) compile with `-Wall -Wextra` and emit **zero warnings**; a forced rebuild of just
those files (`touch` + `cmake --build`) produces no diagnostics at all. **No compile errors were
revealed by either cross compiler, so nothing in `firmware/` or the generated C had to change.**

Artifacts (`build-mnist_cnn/`): `mcugrad_bench.uf2` 1,676,288 B · `mcugrad_bench.bin` 838,116 B ·
`mcugrad_bench.elf` · `mcugrad_bench.elf.map`.
(`cifar_mobilenet_randinit`: `.uf2` 1,438,208 B, `.bin` 718,852 B. `cifar_mobilenet`:
`.uf2` 2,667,008 B, `.bin` 1,333,460 B.) All sizes in this section are the re-links after the
int8 kernel optimisation (`results/MILESTONE_6.md`, "Kernel optimisation"); before it the `.bin`
files were 837,956 / 711,044 / 1,325,644 B.

### `arm-none-eabi-size -A` verbatim

`arm-none-eabi-size -A firmware/rp2040/build-<model>/mcugrad_bench.elf`, one per model, saved
verbatim to `results/sizes/rp2040_<model>.size`. `make m7-firmware` captures all three.

```
firmware/rp2040/build-mnist_cnn/mcugrad_bench.elf  :
section                  size        addr
.boot2                    256   268435456
.text                   37004   268435712
.rodata                796864   268472720
.binary_info               44   269269584
.ram_vector_table         192   536870912
.uninitialized_data         0   536871104
.data                    3944   536871104
.tdata                      0   536875048
.tbss                       0   536875048
.bss                    19744   536875056
.heap                    2048   536894800
.scratch_x                  0   537133056
.scratch_y                  0   537137152
.stack_dummy             4096   537137152
.ARM.attributes            40           0
.comment                   70           0
.debug_info            219989           0
.debug_abbrev           38446           0
.debug_loclists        136252           0
.debug_aranges           6096           0
.debug_rnglists         21961           0
.debug_line            169201           0
.debug_str              36732           0
.debug_frame            12684           0
.debug_line_str           858           0
Total                 1506521
```

```
firmware/rp2040/build-cifar_mobilenet/mcugrad_bench.elf  :
section                  size        addr
.boot2                    256   268435456
.text                   50908   268435712
.rodata               1278304   268486624
.binary_info               44   269764928
.ram_vector_table         192   536870912
.uninitialized_data         0   536871104
.data                    3944   536871104
.tdata                      0   536875048
.tbss                       0   536875048
.bss                    27584   536875056
.heap                    2048   536902640
.scratch_x                  0   537133056
.scratch_y                  0   537137152
.stack_dummy             4096   537137152
.ARM.attributes            40           0
.comment                   70           0
.debug_info            233157           0
.debug_abbrev           38435           0
.debug_loclists        192721           0
.debug_aranges           6096           0
.debug_rnglists         29143           0
.debug_line            193408           0
.debug_str              37131           0
.debug_frame            12684           0
.debug_line_str           864           0
Total                 2111125
```

```
firmware/rp2040/build-cifar_mobilenet_randinit/mcugrad_bench.elf  :
section                  size        addr
.boot2                    256   268435456
.text                   50884   268435712
.rodata                663720   268486600
.binary_info               44   269150320
.ram_vector_table         192   536870912
.uninitialized_data         0   536871104
.data                    3944   536871104
.tdata                      0   536875048
.tbss                       0   536875048
.bss                    25984   536875056
.heap                    2048   536901040
.scratch_x                  0   537133056
.scratch_y                  0   537137152
.stack_dummy             4096   537137152
.ARM.attributes            40           0
.comment                   70           0
.debug_info            233147           0
.debug_abbrev           38444           0
.debug_loclists        192711           0
.debug_aranges           6096           0
.debug_rnglists         29134           0
.debug_line            193413           0
.debug_str              37158           0
.debug_frame            12684           0
.debug_line_str           873           0
Total                 1494938
```

### How the two numbers are derived (`bench/collect_static.py`)

* `flash_bytes` = `.boot2 + .text + .rodata + .binary_info + .data`
  — everything with content in the flashed image, `.data` counted at its flash LMA.
  mnist_cnn: 256 + 37,004 + 796,864 + 44 + 3,944 = **838,112** (the `.bin` is 838,116 B: 4 B of
  padding, an independent check).
  cifar_mobilenet: 256 + 50,908 + 1,278,304 + 44 + 3,944 = **1,333,456** (`.bin` 1,333,460).
  cifar_mobilenet_randinit: 256 + 50,884 + 663,720 + 44 + 3,944 = **718,848** (`.bin` 718,852).
  Before the int8 kernel optimisation `.text` was 36,844 / 43,092 / 43,076 B and `flash_bytes`
  837,952 / 1,325,640 / 711,040; `static_ram_bytes` did not change.
* `static_ram_bytes` = `.ram_vector_table + .data + .bss` (+ `.uninitialized_data`, `.tdata`,
  `.tbss`, `.scratch_*`, all 0 here).
  mnist_cnn: 192 + 3,944 + 19,744 = **23,880**.
  cifar_mobilenet: 192 + 3,944 + 27,584 = **31,720**.
  cifar_mobilenet_randinit: 192 + 3,944 + 25,984 = **30,120**.
  `.heap` (2,048) and `.stack_dummy` (4,096 = `PICO_STACK_SIZE`) are link-time *reservations*,
  not `.data`/`.bss`, so they are excluded; actual stack use is the on-device `stack_bytes` cell.

Berkeley-format `size` (no `-A`) is deliberately **not** used: on this link it folds `.data` into
`text` and prints `data 0`, which would under-report static RAM by 3,944 B.

Headroom: RP2040 is 2 MiB flash / 264 KiB SRAM → mnist_cnn uses 40.0 % of flash and 8.8 % of RAM;
cifar_mobilenet 63.6 % / 11.7 %; cifar_mobilenet_randinit 34.3 % / 11.1 %. `.rodata` is dominated
by the flash test set (785,000 B for 1000 MNIST images, 1,229,200 B for 400 CIFAR images,
614,600 B for the randinit build's 200) plus the int8 weights. The arena (7,840 / 20,480 /
20,480 B) lives inside `.bss`.

These numbers moved slightly from the ones M7 first recorded (mnist_cnn was 837,448 / 23,840).
The whole delta is the `BENCH_RUNS=5` latency protocol added in `b9772c1`, which puts two
`uint32_t[BENCH_RUNS]` arrays in `.bss` (+40 B, exactly 2 x 5 x 4) and its extra code and format
strings in `.text`/`.rodata`. The generated C is byte-identical to what the float32-scale fix
produced; the model contributes nothing to the difference.

## Cross-compile-only proof (MILESTONE_6.md "cross-compile-only proof"), both compilers

```
arm-none-eabi-gcc -mcpu=cortex-m0plus -mthumb -std=c99 -Wall -Wextra -pedantic -Werror \
  -Os -ffreestanding -nostdlib -c firmware/generated/<model>/model.c -o model_arm.o
arm-none-eabi-nm -u model_arm.o ; arm-none-eabi-size model_arm.o

xtensa-esp32s3-elf-gcc -mlongcalls -std=c99 -Wall -Wextra -pedantic -Werror \
  -Os -ffreestanding -nostdlib -c firmware/generated/<model>/model.c -o model_xtensa.o
xtensa-esp32s3-elf-nm -u model_xtensa.o ; xtensa-esp32s3-elf-size model_xtensa.o
```

All six compiles (three models x two cross compilers) are **clean under `-Werror`**, and
`make m7-firmware` re-runs them. Verbatim:

```
===== mnist_cnn / arm-none-eabi-gcc =====
-- nm -u --
         U __aeabi_idiv
         U __aeabi_llsl
         U __aeabi_lmul
-- nm -g --
         U __aeabi_idiv
         U __aeabi_llsl
         U __aeabi_lmul
00000336 T model_run
-- size --
   text	   data	    bss	    dec	    hex	filename
  10588	      0	   7840	  18428	   47fc	mnist_cnn_arm.o
===== mnist_cnn / xtensa-esp32s3-elf-gcc =====
-- nm -u --
         U __ashldi3
-- nm -g --
         U __ashldi3
0000035c T model_run
-- size --
   text	   data	    bss	    dec	    hex	filename
  10663	      0	   7840	  18503	   4847	mnist_cnn_xt.o
===== cifar_mobilenet / arm-none-eabi-gcc =====
-- nm -u --
         U __aeabi_idiv
         U __aeabi_llsl
         U __aeabi_lmul
-- nm -g --
         U __aeabi_idiv
         U __aeabi_llsl
         U __aeabi_lmul
0000026c T model_run
-- size --
   text	   data	    bss	    dec	    hex	filename
  48472	      0	  20480	  68952	  10d58	cifar_mobilenet_arm.o
===== cifar_mobilenet / xtensa-esp32s3-elf-gcc =====
-- nm -u --
         U __ashldi3
-- nm -g --
         U __ashldi3
000002a4 T model_run
-- size --
   text	   data	    bss	    dec	    hex	filename
  48591	      0	  20480	  69071	  10dcf	cifar_mobilenet_xt.o
===== cifar_mobilenet_randinit / arm-none-eabi-gcc =====
-- nm -u --
         U __aeabi_idiv
         U __aeabi_llsl
         U __aeabi_lmul
-- nm -g --
         U __aeabi_idiv
         U __aeabi_llsl
         U __aeabi_lmul
0000026c T model_run
-- size --
   text	   data	    bss	    dec	    hex	filename
  48472	      0	  20480	  68952	  10d58	cifar_mobilenet_randinit_arm.o
===== cifar_mobilenet_randinit / xtensa-esp32s3-elf-gcc =====
-- nm -u --
         U __ashldi3
-- nm -g --
         U __ashldi3
000002a4 T model_run
-- size --
   text	   data	    bss	    dec	    hex	filename
  48591	      0	  20480	  69071	  10dcf	cifar_mobilenet_randinit_xt.o
```

**`nm -u` is not empty on the cross targets, and M6's claim of "0 undefined symbols" does not
survive cross-compilation.** It held on the host only because arm64/x86-64 do these operations in
hardware. What is left is exactly four libgcc integer helpers and nothing else:

| symbol | target | what needs it |
|---|---|---|
| `__aeabi_lmul`, `__aeabi_llsl` | ARM | the `int64_t` multiply and shift in `mg_mul_hi32` (`(int64_t)a*(int64_t)b`, `(uint64_t)1 << 31`) — Cortex-M0+ has no 64-bit ALU |
| `__ashldi3` | Xtensa | the same 64-bit left shift |
| `__aeabi_idiv` | ARM | integer `/`: `g = o / OG` (group index) and the `(H+2*PH-KH)/SH+1` output-shape arithmetic — Cortex-M0+ has no divide instruction |

These are `libgcc`, **not libm and not libc**: no `float`/`double`, no `malloc`, no `memcpy`, no
`sqrt`/`exp`, and `model_run` is still the only exported symbol (`nm -g`). The CLAUDE.md rule
("int8 path never links libm") holds; `libgcc` is linked by every bare-metal image anyway and is
already present in the RP2040 link above. The honest statement for the paper is *"zero libc/libm
symbols; four libgcc integer helpers"*, not *"zero undefined symbols"*.

**A third compiler agrees.** `results/notes/esp32s3_build.md` re-runs the Xtensa half with the
ESP-IDF-pinned toolchain (crosstool-NG **esp-14.2.0_20260121**, gcc 14.2.0) as well as the bare
**esp-16.1.0_20260609** gcc 16.1.0 above. All three models compile clean under `-Werror` on both,
and `nm -u` is the single `U __ashldi3` in all six cases. gcc 14.2.0 `size`:

| model | text | data | bss | bss = `MODEL_ARENA_BYTES` |
|---|---|---|---|---|
| mnist_cnn | 10702 | 0 | 7840 | yes (7840) |
| cifar_mobilenet | 48626 | 0 | 20480 | yes (20480) |
| cifar_mobilenet_randinit | 48626 | 0 | 20480 | yes (20480) |

Noted for a later milestone, **not changed here**: `__aeabi_idiv` for `o / OG` sits inside the
conv output-channel loop and is a real (if small — once per output channel, not per MAC) cost on
M0+; hoisting it is a codegen change, out of scope for M7.

## ESP32-S3 — real ESP-IDF link sizes

ESP-IDF **v5.5.5** (commit `b774170ff46c393eeb5e495ea37936038d3f4f4f`) is installed at
`$HOME/esp/esp-idf`, with its pinned `xtensa-esp-elf-gcc` (crosstool-NG esp-14.2.0_20260121,
gcc 14.2.0), binutils 2.43.1, esptool 4.12.0, esp-idf-size 1.7.1. The full install log, disk
accounting and the two sandbox deviations are in `results/notes/esp32s3_build.md`.

```
export SSL_CERT_FILE=/etc/ssl/cert.pem        # proxy CA; IDF's venv bootstrap needs it
. $HOME/esp/esp-idf/export.sh
cd firmware/esp32s3
for M in mnist_cnn cifar_mobilenet_randinit cifar_mobilenet; do
  idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig \
         -DMCUGRAD_MODEL_DIR=$PWD/../generated/$M build
  xtensa-esp32s3-elf-size -A build-$M/mcugrad_bench.elf > ../../results/sizes/esp32s3_$M.size
  idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig size > ../../results/sizes/esp32s3_$M.idfsize 2>&1
done
```
`-DSDKCONFIG=build-$M/sdkconfig` keeps each model's generated config inside its own build
directory; without it all three builds share one `sdkconfig` and `set-target` for the next model
invalidates the previous one. All three link and all three fit the
`CONFIG_PARTITION_TABLE_SINGLE_APP_LARGE` app partition (0x177000 = 1,536,000 B); ESP-IDF
v5.5.5 compiled `main/main.c`, `common/bench_main.c`, each `model.c` and each `testset.c` with
**zero warnings** under the project's `-Wall -Wextra`.

| model | `flash_bytes` | `idf.py size` "Total image size" | `.bin` | `static_ram_bytes` | size file |
|---|---|---|---|---|---|
| mnist_cnn | 989,967 | 989,967 | 990,080 | 29,956 | `results/sizes/esp32s3_mnist_cnn.size` |
| cifar_mobilenet | 1,473,239 | 1,473,239 | 1,473,360 | 37,796 | `results/sizes/esp32s3_cifar_mobilenet.size` |
| cifar_mobilenet_randinit | 858,663 | 858,663 | 858,784 | 36,196 | `results/sizes/esp32s3_cifar_mobilenet_randinit.size` |

(Re-linked after the int8 kernel optimisation; before it `flash_bytes` was 989,187 / 1,471,427 /
856,851 and `static_ram_bytes` was the same.)

`flash_bytes` equals `idf.py size`'s "Total image size" **to the byte** on every link; the `.bin`
is 113-121 B larger on these re-links (it was 109 B on every link before the int8 kernel
optimisation): the `esp_image` header, per-segment headers, checksum padding and trailing
SHA-256, which live in no ELF section. The `.idfsize` files beside each `.size` hold that `idf.py size`
output verbatim. Section arithmetic for mnist_cnn:

* `flash_bytes` = `.rtc.force_slow + .iram0.vectors + .iram0.text + .dram0.data + .flash.text +
  .flash.appdesc + .flash.rodata` = 32 + 1,028 + 54,451 + 11,796 + 85,480 + 256 + 836,924 =
  **989,967**.
* `static_ram_bytes` = `.dram0.data + .dram0.bss + .noinit` = 11,796 + 18,160 + 0 = **29,956**,
  identical to `(_data_end-_data_start)+(_bss_end-_bss_start)`, i.e. to what
  `bench_static_ram_bytes()` will print over UART.
* The `*_dummy` sections are linker address-space placeholders, not content (`.ext_ram.dummy`
  alone is 983,008 B); `.iram0.text_end` (73 B) is the IRAM alignment tail. Excluding them is
  what makes the total agree with `idf.py size` exactly. Full table:
  `results/sizes/README.md`, implemented in `bench/collect_static.py`.
* IRAM occupancy (`.iram0.vectors + .iram0.text`, 55,479 B) is real SRAM but is **code**, so it
  is on the flash side here and deliberately not in `static_ram_bytes`, which `results/schema.md`
  defines as `.data + .bss`. Quote it separately when comparing boards.

## results/device.csv — the mcugrad rows

Schema: `results/schema.md`. Written by `python3 bench/collect_static.py`, never by hand. That
script now writes **both** runtimes into the one file, told apart by the `runtime` column;
`results/device_tflm_pending.csv` and `bench/collect_tflm_static.py` are gone. The rows below
are the `runtime=mcugrad` half (`quant=int8, fusion=on, planner=on` on every row); the
`runtime=tflm` half is in `results/MILESTONE_8.md`.

| board | model | n | acc | cycles_median | us_median | arena_bytes | static_ram_bytes | flash_bytes | stack_bytes | clock_hz |
|---|---|---|---|---|---|---|---|---|---|---|
| rp2040 | cifar_mobilenet | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | 20480 | 31720 | 1333456 | PENDING DEVICE | PENDING DEVICE |
| rp2040 | cifar_mobilenet_randinit | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | 20480 | 30120 | 718848 | PENDING DEVICE | PENDING DEVICE |
| rp2040 | mnist_cnn | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | 7840 | 23880 | 838112 | PENDING DEVICE | PENDING DEVICE |
| esp32s3 | cifar_mobilenet | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | 20480 | 37796 | 1473239 | PENDING DEVICE | PENDING DEVICE |
| esp32s3 | cifar_mobilenet_randinit | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | 20480 | 36196 | 858663 | PENDING DEVICE | PENDING DEVICE |
| esp32s3 | mnist_cnn | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | PENDING DEVICE | 7840 | 29956 | 989967 | PENDING DEVICE | PENDING DEVICE |

(M9 added four more `runtime=mcugrad` rows, `fusion=off`, for the two `_nofuse` builds --
"Fusion-off rows" below. The six rows above are the `fusion=on` half.)

What is measured and what is not:
* **measured here** — `arena_bytes` (`MODEL_ARENA_BYTES` in the generated `model.h`) and, for
  **all six rows**, `static_ram_bytes` / `flash_bytes` from the linked ELFs above.
* **PENDING DEVICE, needs a board** — `n`, `acc`, `cycles_median`, `us_median`, `stack_bytes`,
  `clock_hz`. `clock_hz` is *set* to 125 MHz by `main.c` but the firmware reports what the PLL
  actually locked to, so it is a measurement, not a constant.
* `cifar_mobilenet_randinit` has random-init weights: its `acc` will be chance and **is not a
  result**, only its sizes and latency are.
* Nothing in this table is `PENDING DEVICE` for want of a toolchain or a link any more. The two
  gaps M7 shipped with — no ESP-IDF, and `cifar_mobilenet` overflowing the RP2040's flash — are
  both closed.

### Fusion-off rows (M9)

`firmware/generated/{mnist_cnn,cifar_mobilenet}_nofuse/` are the same two checkpoints emitted
with `ir.passes.fuse` removed (`results/MILESTONE_6.md`, "Fusion-off variants"). Both link on
both boards, with no change to any firmware source:

```
make m7-firmware M7_MODELS="mnist_cnn_nofuse cifar_mobilenet_nofuse"     # RP2040 + both compile-only proofs
# ESP32-S3 (same loop as results/notes/esp32s3_build.md):
. $HOME/esp/esp-idf/export.sh
cd firmware/esp32s3
for M in mnist_cnn_nofuse cifar_mobilenet_nofuse; do
  idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -DMCUGRAD_MODEL_DIR=$PWD/../generated/$M set-target esp32s3
  idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -DMCUGRAD_MODEL_DIR=$PWD/../generated/$M build
  xtensa-esp32s3-elf-size -A build-$M/mcugrad_bench.elf > ../../results/sizes/esp32s3_$M.size
  idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig size > ../../results/sizes/esp32s3_$M.idfsize 2>&1
done
cd ../.. && python3 bench/collect_static.py
```

A `<model>_nofuse` directory becomes a `model=<model>, fusion=off` row; its evidence files keep
the directory name (`bench/collect_static.size_stem()`), so the fused rows' `.size` files are
untouched:

| board | model | fusion | arena_bytes | static_ram_bytes | flash_bytes | .size file |
|---|---|---|---|---|---|---|
| rp2040 | mnist_cnn | on | 7840 | 23880 | 838112 | `rp2040_mnist_cnn.size` |
| rp2040 | mnist_cnn | off | 12544 | 28584 | 840032 | `rp2040_mnist_cnn_nofuse.size` |
| rp2040 | cifar_mobilenet | on | 20480 | 31720 | 1333456 | `rp2040_cifar_mobilenet.size` |
| rp2040 | cifar_mobilenet | off | 32768 | 44008 | 1355160 | `rp2040_cifar_mobilenet_nofuse.size` |
| esp32s3 | mnist_cnn | on | 7840 | 29956 | 989967 | `esp32s3_mnist_cnn.size` |
| esp32s3 | mnist_cnn | off | 12544 | 34660 | 991163 | `esp32s3_mnist_cnn_nofuse.size` |
| esp32s3 | cifar_mobilenet | on | 20480 | 37796 | 1473239 | `esp32s3_cifar_mobilenet.size` |
| esp32s3 | cifar_mobilenet | off | 32768 | 50084 | 1494015 | `esp32s3_cifar_mobilenet_nofuse.size` |

The RAM delta is exactly the arena delta on every board (`+4704` B for `mnist_cnn`, `+12288` B
for `cifar_mobilenet`): the arena is `.bss`, and nothing else in the image changed size. The
flash delta is the extra per-node int32 bias + `(mult, shift)` tables and the `mg_affine_s8`
code: `+1920` / `+21704` B on RP2040 and `+1196` / `+20776` B on ESP32-S3 (`+1840` / `+24520` and
`+1172` / `+20808` before the int8 kernel optimisation). `idf.py size` agrees
with the ESP32-S3 `flash_bytes` to the byte on both (`Total image size: 991163` / `1494015`;
`results/sizes/esp32s3_*_nofuse.idfsize`), and `mcugrad_bench.bin` for
`cifar_mobilenet_nofuse` is `0x16cc70` with 53% of the 3 MB partition free.

Compile-only proof, both cross compilers, `-Wall -Wextra -pedantic -Werror -Os -ffreestanding
-nostdlib`: clean on both `_nofuse` models, and `nm -u` shows the same libgcc integer helpers as
the fused models and **no libm** -- `__aeabi_idiv`, `__aeabi_llsl`, `__aeabi_lmul` (Cortex-M0+),
`__ashldi3` (Xtensa).

## On-device procedure (run this when a board is attached)

### RP2040 (Raspberry Pi Pico)

```
# 1. build (or `make m7-firmware`)
export PATH=$HOME/.arm-toolchain/arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi/bin:/opt/homebrew/bin:$PATH
export PICO_SDK_PATH=$HOME/pico-sdk
cd firmware/rp2040
cmake -B build-mnist_cnn -DMCUGRAD_MODEL_DIR=$PWD/../generated/mnist_cnn \
      -Dpicotool_DIR=/opt/homebrew/Cellar/picotool/2.3.1/lib/cmake/picotool
cmake --build build-mnist_cnn -j

# 2. flash: hold BOOTSEL, plug the Pico in, release
cp build-mnist_cnn/mcugrad_bench.uf2 /Volumes/RPI-RP2/
# or, with the board already running: picotool load -f build-mnist_cnn/mcugrad_bench.uf2 && picotool reboot

# 3. capture the log (USB CDC; UART0 GP0/GP1 @115200 also works). Results print ~2 s after boot.
mkdir -p ../../results/logs/device
python3 -m serial.tools.miniterm /dev/tty.usbmodem* 115200 \
  | tee ../../results/logs/device/rp2040_mnist_cnn.log
# or: screen -L -Logfile ../../results/logs/device/rp2040_mnist_cnn.log /dev/tty.usbmodem* 115200
# stop once MCUGRAD_DONE has printed.

# 4. parse + merge
python3 firmware/parse_uart.py results/logs/device/rp2040_mnist_cnn.log   # sanity: one CSV row
python3 bench/collect_static.py                                           # rewrites results/device.csv
```
Repeat step 1-4 with `cifar_mobilenet_randinit` (and `cifar_mobilenet` once it exists), changing
`MCUGRAD_MODEL_DIR`, the build dir and the log name to match.

`collect_static.py` reads `results/logs/device/<board>_<model>.log` and takes `n`, `acc`,
`cycles_median`, `us_median`, `stack_bytes`, `clock_hz` from it, keeping the ELF's
`flash_bytes`/`static_ram_bytes` (the linker map is the authority; the firmware's runtime
`__bss_end__ - __data_start__` figure is only a fallback when no `.size` file exists).

RP2040 caveat, unchanged from `firmware/README.md`: Cortex-M0+ has no DWT, so `cycles_*` is the
1 MHz timer x 125 and has 125-cycle granularity. `us_median` is the primary latency number there.

### ESP32-S3

```
. $HOME/esp/esp-idf/export.sh            # v5.5.5, already installed (see "ESP32-S3" above)
cd firmware/esp32s3
M=mnist_cnn                              # or cifar_mobilenet / cifar_mobilenet_randinit
idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -p /dev/tty.usbmodem* flash
mkdir -p ../../results/logs/device
idf.py -B build-$M -p /dev/tty.usbmodem* monitor | tee ../../results/logs/device/esp32s3_$M.log   # Ctrl-] to quit
# the .size / .idfsize files are already committed; re-capture only if the build changed:
#   xtensa-esp32s3-elf-size -A build-$M/mcugrad_bench.elf > ../../results/sizes/esp32s3_$M.size
cd ../.. && python3 firmware/parse_uart.py results/logs/device/esp32s3_$M.log
python3 bench/collect_static.py
```

## Files this milestone added / changed

* `bench/collect_static.py` — new, stdlib only. Parses `size -A` into `results/device.csv`,
  merges `results/logs/device/*.log` through `firmware/parse_uart.py`, `PENDING DEVICE` for the
  rest. `python3 bench/collect_static.py --selftest` asserts the section arithmetic, that an
  unclassified allocated section is an error, that a link-reserved `.stack1_dummy` is excluded,
  and that Berkeley-format input is rejected. The same `selftest()` runs inside pytest
  (`tests/test_bench.py::test_section_classifier_selftest`), and
  `test_static_cells_match_the_committed_size_files` re-derives every non-`PENDING` flash /
  static-RAM cell of `results/device.csv` — both runtimes — from the committed
  `results/sizes/**.size` files.
* `results/device.csv` — new (generated).
* `results/sizes/rp2040_{mnist_cnn,cifar_mobilenet,cifar_mobilenet_randinit}.size` and
  `results/sizes/esp32s3_*.size` / `.idfsize` — verbatim tool output.
* `Makefile` — new `m7-firmware` target.
* `.gitignore` — `firmware/rp2040/build*/`, `firmware/esp32s3/build*/`,
  `firmware/tflm/esp32s3/build*/`.
* `firmware/README.md` — toolchain notes (newlib, picotool) and the corrected
  `results/device.csv` path.
* **No change was needed to `firmware/` sources or to any generated C.**

## Tests

```
$ python3 bench/collect_static.py --selftest
ok
$ python3 firmware/parse_uart.py --selftest
ok
$ python3 -m pytest -q
........................................................................ [ 24%]
........................................................................ [ 48%]
........................................................................ [ 72%]
.......................................................................s [ 97%]
s.......                                                                 [100%]
294 passed, 2 skipped in 46.73s
```
Current tree, after the collector merge and the float32-scale tests:
```
$ python3 -m pytest -q
........................................................................ [ 22%]
........................................................................ [ 44%]
........................................................................ [ 66%]
........................................................................ [ 88%]
........................ss...........                                    [100%]
323 passed, 2 skipped in 88.03s (0:01:28)
$ UV_CACHE_DIR=$TMPDIR/uv UV_TOOL_DIR=$TMPDIR/uvtool uvx ruff check .
All checks passed!
```
(The 2 skips are pre-existing, not M7's: they need `ai-edge-litert` / `tflite-runtime`.)

## Reproduce

```
make m7-firmware     # cross-builds every firmware/generated/* for RP2040, records results/sizes/*.size,
                     # re-runs the compile-only proof for both cross compilers, rewrites results/device.csv
```
Override `ARM_TOOLCHAIN`, `XTENSA_TOOLCHAIN`, `PICO_SDK_PATH`, `PICOTOOL_DIR` if your toolchains
live elsewhere. It needs no board; it fills the RP2040 static cells only. The ESP32-S3 half is
the loop under "ESP32-S3" above (ESP-IDF's `idf.py` has no Makefile target here); both feed the
same `python3 bench/collect_static.py`.

## Review pass (post-M7)

Re-ran on this machine: `python3 bench/collect_static.py` reproduces every committed static cell
byte for byte from `results/sizes/*.size`, and `python3 bench/collect_static.py --selftest` is ok.
Changes made during review, none of which moved a measured number:

* `results/device.csv` regenerated — it now has 10 rows: 6 `runtime=mcugrad` (one per
  board x generated model) and 4 `runtime=tflm`, since `bench/collect_static.py` absorbed
  `bench/collect_tflm_static.py` and `results/device_tflm_pending.csv` was deleted.
* `bench/collect_static.py` — `.stack1_dummy` moved here from a monkeypatch in
  `bench/collect_tflm_static.py`; `--selftest` routed through `argparse` instead of a hand-rolled
  `sys.argv` check; `--help` text added; the docstring now reconciles the section list with
  `results/schema.md`'s shorter one-line definitions.
* `Makefile` — `m7-firmware` no longer aborts the whole target when one model fails to link, and
  `m8-tflm` was added to `.PHONY`.
* **`results/schema.md`'s `flash_bytes` / `static_ram_bytes` rows have since been widened** by
  their owner to match the classifier (the boot/metadata sections, the flash image of `.data`,
  `.ram_vector_table`, and the ESP32-S3 `.dram0.*` / `.flash.*` / `.iram0.*` sets). No open
  discrepancy remains between `results/schema.md` and `bench/collect_static.py`.
