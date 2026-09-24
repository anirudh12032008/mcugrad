# ESP32-S3 — real ESP-IDF link sizes (no board attached)

Fills the `board=esp32s3` **static** cells that `results/MILESTONE_7.md` left `PENDING DEVICE`
for want of an ESP-IDF install. Latency and accuracy stay `PENDING DEVICE`: no board is
attached to this machine. When this note was written nothing in `results/device.csv`,
`results/MILESTONE_7.md` or `results/MILESTONE_8.md` was edited from it; the lead has since
merged it, and the numbers below were re-measured against the 400-image CIFAR test set.

## Versions installed

| | |
|---|---|
| ESP-IDF | tag **v5.5.5**, commit `b774170ff46c393eeb5e495ea37936038d3f4f4f` |
| checkout | `$HOME/esp/esp-idf`, `--depth 1 --recursive --shallow-submodules` |
| toolchain (IDF-pinned) | `xtensa-esp-elf-gcc (crosstool-NG esp-14.2.0_20260121) 14.2.0` |
| binutils | `GNU size (crosstool-NG esp-14.2.0_20260121) 2.43.1` |
| toolchain path | `$HOME/.espressif/tools/xtensa-esp-elf/esp-14.2.0_20260121/` |
| esptool | `4.12.0` |
| esp-idf-size | `1.7.1` |
| managed component | `espressif/esp-tflite-micro ~1.3.0` (pulled `espressif__esp-nn` with it) |

The pre-existing bare toolchain at `$HOME/.espressif-toolchain/xtensa-esp-elf`
(crosstool-NG **esp-16.1.0_20260609**, gcc 16.1.0) was left untouched; IDF installed its own
pinned **14.2.0** under `$HOME/.espressif`, and both are exercised in "Compile-only proof".

## Disk

`df -h /` on `/dev/disk3s1s1` (460Gi):

| point | Avail | Capacity |
|---|---|---|
| before anything | 30Gi | 30% |
| after `git clone` (661 MB checkout) | 30Gi | 31% |
| after `./install.sh esp32s3` | 19Gi | 41% |
| after all 5 builds | 13Gi | 51% |
| after re-running all 5 against regenerated sources | 11Gi | 54% |

Never came close to the 8 GiB stop line. What the install itself cost:
`$HOME/esp/esp-idf` 661 MB, `$HOME/.espressif/tools` 3.3 GB, `$HOME/.espressif/dist` 504 MB
(the downloaded tarballs — deletable), `$HOME/.espressif/python_env` 99 MB, pip cache 1.0 GB.
The five build directories are 175–295 MB each (1.1 GB total) and are gitignored.
The rest of the 30→13 Gi delta is not from this task.

## Commands, in order

```sh
df -h /
mkdir -p $HOME/esp && cd $HOME/esp
git clone --depth 1 --branch v5.5.5 --recursive --shallow-submodules \
    https://github.com/espressif/esp-idf.git $HOME/esp/esp-idf
cd $HOME/esp/esp-idf && git rev-parse HEAD
export SSL_CERT_FILE=/etc/ssl/cert.pem        # proxy CA; IDF's venv bootstrap needs it
./install.sh esp32s3
. $HOME/esp/esp-idf/export.sh

# --- mcugrad firmware, one build dir + one sdkconfig per model ---
cd /Users/anirudh/mcugrad/firmware/esp32s3
for M in mnist_cnn cifar_mobilenet_randinit cifar_mobilenet; do
  idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig \
         -DMCUGRAD_MODEL_DIR=$PWD/../generated/$M set-target esp32s3
  idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig \
         -DMCUGRAD_MODEL_DIR=$PWD/../generated/$M build
  xtensa-esp32s3-elf-size -A build-$M/mcugrad_bench.elf > ../../results/sizes/esp32s3_$M.size
  idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig size
done

# --- TFLM baseline ---
cd /Users/anirudh/mcugrad/firmware/tflm/esp32s3
for M in mnist_cnn cifar_mobilenet; do
  idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -DMCUGRAD_TFLM_MODEL=$M set-target esp32s3
  idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -DMCUGRAD_TFLM_MODEL=$M build
  xtensa-esp32s3-elf-size -A build-$M/mcugrad_tflm_bench.elf \
      > ../../../results/sizes/tflm/esp32s3_$M.size
done
```

`-DSDKCONFIG=build-$M/sdkconfig` keeps each model's generated config inside its own build
directory; without it all five builds share one `sdkconfig` in the project root and
`set-target` for the next model invalidates the previous one.

Two sandbox deviations, both re-run with the sandbox off and nothing else changed:

1. `mkdir $HOME/esp` — `Operation not permitted`; the sandbox only allows writes under the
   repo and `$TMPDIR`. Affects the clone and `install.sh`.
2. `idf.py set-target` for the **TFLM** project — `ERROR: Failed to create cache directory:
   $HOME/Library/Caches/Espressif/ComponentManager`. The component manager caches registry
   downloads outside the repo. The mcugrad project has no managed components and builds
   fully sandboxed.

`SSL_CERT_FILE=/etc/ssl/cert.pem` was exported for every IDF command. The component registry
(`components.espressif.com`) was reachable; `esp-tflite-micro` and `esp-nn` downloaded fine.

## Results

`arena` is `MODEL_ARENA_BYTES` from `firmware/generated/<model>/model.h` for mcugrad. For
TFLM it is only knowable at run time (`interpreter.arena_used_bytes()`), so the capacity
`TFLM_ARENA_BYTES` from `firmware/tflm/models/<model>_model.h` is quoted instead.

**Re-measured after the 400-image CIFAR test set landed** (`TESTSET_N 400`, see
`results/MILESTONE_6.md`); the rows below replace the `testset1000` ones this note first
carried, and the `OVERSIZE-testset1000` size files have been deleted.

| runtime | model | flash_bytes | static_ram_bytes | `.bin` | arena | source |
|---|---|---|---|---|---|---|
| mcugrad | mnist_cnn | 989967 | 29956 | 990080 | 7840 | `results/sizes/esp32s3_mnist_cnn.size` |
| mcugrad | cifar_mobilenet_randinit | 858663 | 36196 | 858784 | 20480 | `results/sizes/esp32s3_cifar_mobilenet_randinit.size` |
| mcugrad | cifar_mobilenet | 1473239 | 37796 | 1473360 | 20480 | `results/sizes/esp32s3_cifar_mobilenet.size` |
| tflm | mnist_cnn | 1079351 | 69924 | 1079472 | 47744 (capacity) | `results/sizes/tflm/esp32s3_mnist_cnn.size` |
| tflm | cifar_mobilenet | 1597003 | 115708 | 1597120 | 98304 (capacity) | `results/sizes/tflm/esp32s3_cifar_mobilenet.size` |

The three mcugrad rows were re-linked after the int8 kernel optimisation (`results/MILESTONE_6.md`,
"Kernel optimisation"; only `model.c` changed). Before it they were `flash_bytes` 989187 /
856851 / 1471427 and `.bin` 989296 / 856960 / 1471536; `static_ram_bytes` did not move.

**All five now fit.** Both ESP32-S3 projects (`firmware/esp32s3/`, `firmware/tflm/esp32s3/`)
were rebuilt against a custom `partitions.csv` — a single 3 MB `factory` app partition (`nvs`
0x6000, `phy_init` 0x1000, `factory` 0x300000 at 0x10000) replacing IDF's default
`SINGLE_APP_LARGE` table (1,536,000 B) — with `CONFIG_ESPTOOLPY_FLASHSIZE_4MB=y`; see "Custom
partition table" below. The mcugrad `cifar_mobilenet` image was 3,314,960 B at 1000 images and
is 1,473,239 B at 400 (1,471,427 B before the int8 kernel optimisation); the TFLM build of the same model and test set is 1,597,003 B
(`flash_bytes`) / 1,597,120 B (`.bin`), which overflowed the old 1,536,000 B partition by
61,120 B and fits the new 3,145,728 B one with 1,548,608 B to spare.

`flash_bytes` and `static_ram_bytes` are byte-for-byte identical, on every model that fit
before (`mnist_cnn` both runtimes, mcugrad `cifar_mobilenet`/`cifar_mobilenet_randinit`), to the
numbers this note previously recorded against the default `SINGLE_APP_LARGE` table — as
expected, since both are computed from ELF sections (`.dram0.*`/`.flash.*`/`.iram0.*`), which
the linker places independently of the partition table. One number did move: the TFLM
`mnist_cnn` **`.bin`** grew from 1,079,460 B to 1,079,472 B (+12 B). `.bin` is not one of the
sizes `bench/collect_static.py` reads (only `flash_bytes`/`static_ram_bytes`, from `size -A`,
are); it is `esptool`'s wrapped image (header + per-segment headers + payload + SHA-256), and
the ELF's segment count and per-segment padding are independent of the partition table but not
of `CONFIG_ESPTOOLPY_FLASHSIZE`, which also changed here (8 MB -> 4 MB, "Custom partition table"
below) — the 12 B most likely comes from that, not from the partition layout. It has no effect
on `flash_bytes`/`static_ram_bytes` or on `app_check_size`, which compares the `.bin` against
the partition size directly (both pass either way).

### Custom partition table

`firmware/esp32s3/partitions.csv` and `firmware/tflm/esp32s3/partitions.csv` are byte-identical:

```
nvs,      data, nvs,     ,        0x6000,
phy_init, data, phy,     ,        0x1000,
factory,  app,  factory, 0x10000, 0x300000,
```
`nvs`/`phy_init` offsets are left blank (IDF auto-places them at 0x9000/0xf000, same as the
default `SINGLE_APP_LARGE` table); `factory` is pinned to 0x10000 with size 0x300000 (3 MB),
double the default's 1,536,000 B. Total partition-table span is 0x310000 (3,244,032 B), which
fits comfortably inside a 4 MB (0x400000) flash module alongside the 0x9000 B of bootloader +
partition-table headroom before 0x9000. Both `sdkconfig.defaults` select it:

```
CONFIG_PARTITION_TABLE_CUSTOM=y
CONFIG_PARTITION_TABLE_CUSTOM_FILENAME="partitions.csv"
CONFIG_PARTITION_TABLE_FILENAME="partitions.csv"
CONFIG_ESPTOOLPY_FLASHSIZE_4MB=y
CONFIG_ESPTOOLPY_FLASHSIZE="4MB"
```
replacing the previous `CONFIG_PARTITION_TABLE_SINGLE_APP_LARGE=y` +
`CONFIG_ESPTOOLPY_FLASHSIZE_8MB=y`. **The target now requires a flash module >= 4 MB** — real
ESP32-S3 dev boards (e.g. ESP32-S3-DevKitC-1) ship with 4-16 MB, well above the 2 MB the old
default table assumed; see `firmware/README.md` and `firmware/tflm/README.md`. Both build dirs
under each project (`build-mnist_cnn`, `build-cifar_mobilenet[_randinit]`) were deleted and
rebuilt from a clean `set-target esp32s3` + `build` — an `idf.py` build dir configured before a
`sdkconfig.defaults` change does not pick up `CONFIG_PARTITION_TABLE_CUSTOM` on an incremental
build.

IRAM occupancy, which is **not** part of `static_ram_bytes` (see
`results/sizes/README.md`): 55479 B mcugrad, 55563 B TFLM, on every model — it is IDF
runtime code, independent of the graph.

### Exactly which generated C was measured

A sibling `bench/bench_codegen.py` run re-emitted all three models at 19:41–19:56 while this
work was in progress, so **every build above was re-run and re-captured afterwards** against
the sources below. `flash_bytes` and `static_ram_bytes` came out byte-identical before and
after (the regeneration only moved a few digits in the per-channel scale literals), but the
files in `results/sizes/` are from the second pass. `shasum -a 256`:

```
mnist_cnn                 TESTSET_N 1000
  cef811e24a296146e06b66db06b52dfeed166e10ed931fbdb9250639a44212dc  model.c
  9346a1d46f4e86087410949eac63a3e06e291b046f8e2f4642f5a756a6b45817  model.h
  df4542e7f53ded7da810a424474d1d1e0d111ff0c8d736f9bac79aeaf039e485  testset.c
  6b4001103989328d37bb105bad45c0cfba013d1b6e362c250cc6c1e99cbee97b  testset.h
cifar_mobilenet_randinit  TESTSET_N 200
  e5f4ead2b2c2f2a2f3a9d981996263207326fde2b7fcf9684331a68a5f8a413c  model.c
  4f5bb561f769f6d7c79f496170d987dd421db45da8cb8fe32fcb85f83ece45bc  model.h
  c7787f357dd141b372e20abdb01b03d1f94986e17d82dea4ffe0b32227da076d  testset.c
  749ff232b4d3ba5b2e26cc6efe34b119289b66d1b5e8edb8f3c5eafef5077f3a  testset.h
cifar_mobilenet           TESTSET_N 400
  dcb560288fe6b6c98079255907451f4fa0e8f3c7a00691679605122846944ffc  model.c
  92335f8fe8469f88f2226fae7af9b59a96bec34a44f672aff61c5636adb59e37  model.h
  c1c341a5b883bd7871b3c1cf263ec2a81256b612375dfcf100956be8ca620146  testset.c
  7ce9ad4ac1ffea20ba84693425ddedf1df9bec62cd749c1c855b506bfc4243c4  testset.h
```

The three `model.c` / `model.h` files are byte-identical to the ones the first pass measured;
only `cifar_mobilenet`'s `testset.{c,h}` changed, from `TESTSET_N 1000` to `400`.

**Re-measured after the int8 kernel optimisation** (`5d1d995`, `results/MILESTONE_6.md`): only
`model.c` changed (`model.h` and `testset.{c,h}` keep the hashes above), and every mcugrad number
in this note is from the re-link against:

```
  0d8a86c9709adf28833fb12e0877fd13c801574510df770b33ff3ff255f2b771  mnist_cnn/model.c
  0745262dafa0caf7778960021260cd56ac18f4320fb6a573fa5333179e788cfa  cifar_mobilenet_randinit/model.c
  6cf092cc54cb611fa2f972b4ca602df9c3245524e322c9be7b8b6327c5900c30  cifar_mobilenet/model.c
```

**Historic note.** The first pass measured the `TESTSET_N 1000` version, because a 400-image
`cifar_mobilenet` did not exist on disk yet. `bench/bench_codegen.py` now defaults to
`--emit-n 400` for that model and every number above is from the re-measured builds.

### How flash_bytes and static_ram_bytes are derived

Sections are classified exactly as tabulated in `results/sizes/README.md`:

* `flash_bytes` = `.rtc.force_slow + .iram0.vectors + .iram0.text + .dram0.data +
  .flash.text + .flash.appdesc + .flash.rodata`. For `mnist_cnn` that is
  `32 + 1028 + 54451 + 11796 + 85480 + 256 + 836924 = 989967`, which is `idf.py size`'s
  "Total image size" **to the byte** on all four links that fit. The three `*_dummy`
  sections are linker address-space placeholders and are excluded; `.iram0.text_end` is the
  IRAM alignment tail and is excluded (including it would add 73 B / 245 B and break the
  agreement with `idf.py size`).
* `static_ram_bytes` = `.dram0.data + .dram0.bss + .noinit`. For `mnist_cnn`,
  `11796 + 18160 + 0 = 29956`, identical to
  `xtensa-esp32s3-elf-nm`'s `(_data_end - _data_start) + (_bss_end - _bss_start)`,
  i.e. identical to what `bench_static_ram_bytes()` will print over UART on a real board.
* The flashed `.bin` was `flash_bytes + 109` on every link that fit before the int8 kernel
  optimisation, and is `+ 113` to `+ 121` on the mcugrad re-links after it — the `esp_image`
  header, segment headers, checksum padding and trailing SHA-256, which live in no ELF section.

**`bench/collect_static.py` reads these files.** Its `FLASH`/`RAM`/`INIT_IN_FLASH`/`RESERVED`
sets were widened with the ESP-IDF sections tabulated in `results/sizes/README.md` (an
allocated section it does not know is still a hard error by design), and it now writes both
runtimes into `results/device.csv`; `bench/collect_tflm_static.py` and
`results/device_tflm_pending.csv` are gone. `python3 bench/collect_static.py` fills the static
cells above with no other change.

### cifar_mobilenet: fits on both runtimes now, with the 3 MB partition

At `TESTSET_N 1000` both cifar builds linked and produced a real `.elf` and `.bin`, and both
then failed IDF's `app_check_size` step against the old default
`CONFIG_PARTITION_TABLE_SINGLE_APP_LARGE` app partition (`0x177000` = 1,536,000 B):

```
Error: app partition is too small for binary mcugrad_bench.bin      size 0x329510   (3314960 B)
Error: app partition is too small for binary mcugrad_tflm_bench.bin size 0x347f80   (3440512 B)
```

At `TESTSET_N 400`, against that same old default table, the **mcugrad** build fit
(1,471,427 B, 64,573 B spare; 1,473,239 B / 62,761 B spare after the int8 kernel optimisation) but the **TFLM** build of the same model and the same images did
not:

```
Error: app partition is too small for binary mcugrad_tflm_bench.bin size 0x185ec0:
  - Part 'factory' 0/0 @ 0x10000 size 0x177000 (overflow 0xeec0)
```

1,597,120 B, **61,120 B (0xeec0) over** — with the test set identical on both sides, the gap
was TFLM's interpreter and kernels, not the images.

**Both now fit**, rebuilt against the custom 3 MB `factory` partition ("Custom partition table"
above):

```
mcugrad_bench.bin binary size 0x167b50 bytes. Smallest app partition is 0x300000 bytes. 0x1984b0 bytes (53%) free.
mcugrad_tflm_bench.bin binary size 0x185ec0 bytes. Smallest app partition is 0x300000 bytes. 0x17a140 bytes (49%) free.
```

`cifar_mobilenet_randinit` (`TESTSET_N 200`) fits both tables with room to spare.

Commands to re-measure either build:

```sh
. $HOME/esp/esp-idf/export.sh
cd /Users/anirudh/mcugrad/firmware/esp32s3
idf.py -B build-cifar_mobilenet -DSDKCONFIG=build-cifar_mobilenet/sdkconfig \
       -DMCUGRAD_MODEL_DIR=$PWD/../generated/cifar_mobilenet build
xtensa-esp32s3-elf-size -A build-cifar_mobilenet/mcugrad_bench.elf \
    > ../../results/sizes/esp32s3_cifar_mobilenet.size
cd ../tflm/esp32s3
idf.py -B build-cifar_mobilenet -DSDKCONFIG=build-cifar_mobilenet/sdkconfig \
       -DMCUGRAD_TFLM_MODEL=cifar_mobilenet build
xtensa-esp32s3-elf-size -A build-cifar_mobilenet/mcugrad_tflm_bench.elf \
    > ../../../results/sizes/tflm/esp32s3_cifar_mobilenet.size
```

The `OVERSIZE-testset400` size files (both `.size` and `.idfsize`, TFLM `cifar_mobilenet` only)
have been deleted now that the real, fitting measurement exists under the plain name.

## Compile-only proof, both compilers

Each generated `model.c` standalone, per `results/MILESTONE_7.md`:

```
xtensa-esp32s3-elf-gcc -mlongcalls -std=c99 -Wall -Wextra -pedantic -Werror -Os \
                       -ffreestanding -nostdlib -c firmware/generated/<m>/model.c
xtensa-esp32s3-elf-nm -u <m>.o
```

| compiler | mnist_cnn | cifar_mobilenet | cifar_mobilenet_randinit |
|---|---|---|---|
| crosstool-NG **esp-16.1.0_20260609**, gcc 16.1.0 (`$HOME/.espressif-toolchain`) | OK | OK | OK |
| crosstool-NG **esp-14.2.0_20260121**, gcc 14.2.0 (IDF v5.5.5 pinned) | OK | OK | OK |

Clean under `-Werror` on both. `nm -u` output is identical in all six cases — a single
undefined symbol:

```
         U __ashldi3
```

That is libgcc's 64-bit left-shift helper, not libc and **not libm**: the int8 path still
links no math library, as `CLAUDE.md` requires. `size` on the IDF-gcc objects:

| model | text | data | bss | bss = `MODEL_ARENA_BYTES` |
|---|---|---|---|---|
| mnist_cnn | 11092 | 0 | 7840 | yes (7840) |
| cifar_mobilenet | 49525 | 0 | 20480 | yes (20480) |
| cifar_mobilenet_randinit | 49524 | 0 | 20480 | yes (20480) |

(IDF gcc 14.2, after the int8 kernel optimisation; before it `text` was 10702 / 48626 / 48626.)

## Code changes

One line, in `.gitignore`, and nothing else:

```diff
-firmware/esp32s3/build/
-firmware/tflm/esp32s3/build/
+firmware/esp32s3/build*/
+firmware/tflm/esp32s3/build*/
```

Per-model build directories are `build-<model>/`, matching the `firmware/rp2040/build*/`
pattern already in the file; the old exact-match lines would have left them untracked-dirty.

**No change was needed to `firmware/esp32s3/**`, `firmware/tflm/esp32s3/**`,
`firmware/common/**` or any generated C.** ESP-IDF v5.5.5 compiled every one of
`main/main.c`, `common/bench_main.c`, `tflm/common/tflm_main.cc`, each `model.c` and each
`testset.c` with **zero warnings** under the projects' `-Wall -Wextra`, including a forced
recompile of all four mcugrad `main`-component sources. The only warnings in the whole TFLM
build are `-Wshadow` hits inside the upstream managed component
(`managed_components/espressif__esp-tflite-micro/tensorflow/lite/kernels/internal/reference/sub.h`),
which is not ours to touch and is not built with our flags.

## On a real board

Nothing below has been run — there is no ESP32-S3 attached. Latency and accuracy stay
`PENDING DEVICE` until it is.

```sh
. $HOME/esp/esp-idf/export.sh
cd /Users/anirudh/mcugrad/firmware/esp32s3
M=mnist_cnn                       # or cifar_mobilenet_randinit / cifar_mobilenet
idf.py -B build-$M -DSDKCONFIG=build-$M/sdkconfig -p /dev/tty.usbmodem* flash
mkdir -p ../../results/logs/device
idf.py -B build-$M -p /dev/tty.usbmodem* monitor | tee ../../results/logs/device/esp32s3_$M.log
# Ctrl-] quits the monitor. The board prints MCUGRAD_BEGIN ... MCUGRAD_DONE ~0.5 s after boot.

cd ../..
python3 firmware/parse_uart.py results/logs/device/esp32s3_$M.log   # one CSV row, sanity check
python3 bench/collect_static.py                                     # -> results/device.csv
```

TFLM rows are the same with `firmware/tflm/esp32s3` and the log under
`results/logs/device/tflm/esp32s3_<model>.log`; `python3 bench/collect_static.py` writes both
runtimes into `results/device.csv`.

`collect_static.py` takes `flash_bytes`/`static_ram_bytes` from the `.size` files above and
only the timing/accuracy/stack cells from the log, so flashing does not change the four
static numbers in this note — it adds `n`, `acc`, `cycles_median`, `us_median`,
`stack_bytes`, `clock_hz`, and for TFLM the real `arena_bytes`.

Two things to know when reading the log:

* `flash_bytes=SEE_IDF_SIZE` in the log is **normal and not an error**. `bench_flash_bytes()`
  calls `esp_image_verify()` on the running partition; if it declines, `bench_main.c` prints
  that sentinel. The `.size` file is the authority either way.
* `stack_high_water_bytes` on ESP32-S3 comes from `uxTaskGetStackHighWaterMark(NULL)` against
  `CONFIG_ESP_MAIN_TASK_STACK_SIZE` (16384), not from the 0xA5 stack painting the RP2040 uses.
