# Measurement machine environment

Recorded by running each command on the measurement machine. The version column is the first line of each command's output, pasted verbatim. Where a command failed, the error line is pasted verbatim. No version was inferred or edited.

- Recorded: `date -u` → `Sat Oct 10 08:39:50 UTC 2026`
- Repository: `git rev-parse HEAD` → `e9f6283ca6dc76311e1333b566e08377d6982f52`

"How installed" comes from the "Toolchains installed" table in `results/MILESTONE_7.md`, and from `results/MILESTONE_8.md` where it mentions a tool. Anything not in those files is `unknown`.

## Host

| tool | version (verbatim) | path | how installed |
|---|---|---|---|
| macOS (`sw_vers`) | `ProductName:		macOS` (full output below) | system | unknown |
| arch (`uname -m`) | `arm64` | system | unknown |

```
$ sw_vers
ProductName:		macOS
ProductVersion:		27.0.1
BuildVersion:		26A434
```

## Python and Python packages

| tool | version (verbatim) | path | how installed |
|---|---|---|---|
| python3 | `Python 3.14.5` | `/Users/anirudh/.local/share/mise/shims/python3` | unknown (mise shim) |
| pyserial | `pyserial 3.5` | `python3 -c "import serial"` | unknown |
| pytest | `pytest 9.1.1` (run as `python3 -m pytest`) | no `pytest` on PATH (`pytest not found`) | unknown |
| numpy | `numpy 2.4.6` | `python3 -c "import numpy"` | unknown |

## Build tools

| tool | version (verbatim) | path | how installed |
|---|---|---|---|
| cmake | `cmake version 4.4.3` | `/opt/homebrew/bin/cmake` | `brew install cmake` (MILESTONE_7.md) |
| ninja | `zsh: command not found: ninja` | not on PATH (`ninja not found`) | not installed |
| make | `make: error: couldn't create cache file '/var/folders/f_/wys08scj45573rh37ntrx02h0000gn/T/xcrun_db-a6XKcADu' (errno=Operation not permitted)` | `/usr/bin/make` (Apple xcrun shim) | unknown; see sandbox note |
| gmake | `GNU Make 4.4.1` | `/opt/homebrew/bin/gmake` | `brew install make` (MILESTONE_8.md, TFLM note) |
| gcc | `gcc: error: couldn't create cache file '/var/folders/f_/wys08scj45573rh37ntrx02h0000gn/T/xcrun_db-CGfdrI6P' (errno=Operation not permitted)` | `/usr/bin/gcc` (Apple xcrun shim) | unknown; see sandbox note |
| clang | `clang: error: couldn't create cache file '/var/folders/f_/wys08scj45573rh37ntrx02h0000gn/T/xcrun_db-a6XKcADu' (errno=Operation not permitted)` | `/usr/bin/clang` (Apple xcrun shim) | unknown; see sandbox note |

The xcrun errors happen inside the Claude sandbox, not because a compiler is missing. The xcrun shim cannot write its cache file under the sandboxed `/var/folders` temp directory. The versions of `make`, `gcc`, and `clang` were therefore not captured in this run and are not recorded here. The random suffix on the cache-file name differs between runs.

## Cross toolchains

| tool | version (verbatim) | path | how installed |
|---|---|---|---|
| arm-none-eabi-gcc (Arm GNU 15.3.rel1) | `arm-none-eabi-gcc (Arm GNU Toolchain 15.3.Rel1 (Build arm-15.149)) 15.3.1 20260627` | `/Users/anirudh/.arm-toolchain/arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi/bin/arm-none-eabi-gcc` | tarball, per MILESTONE_7.md |
| arm-none-eabi-gcc (Homebrew) | `arm-none-eabi-gcc (GCC) 16.2.0` | `/opt/homebrew/bin/arm-none-eabi-gcc` | `brew install arm-none-eabi-gcc`. **Cannot link**: ships no newlib (MILESTONE_7.md). Compile-only use. |
| xtensa-esp32s3-elf-gcc (Espressif tarball) | `xtensa-esp-elf-gcc (crosstool-NG esp-16.1.0_20260609) 16.1.0` | `/Users/anirudh/.espressif-toolchain/xtensa-esp-elf/bin/xtensa-esp32s3-elf-gcc` | tarball, per MILESTONE_7.md |
| xtensa-esp32s3-elf-gcc (IDF-pinned) | `xtensa-esp-elf-gcc (crosstool-NG esp-14.2.0_20260121) 14.2.0` | `/Users/anirudh/.espressif/tools/xtensa-esp-elf/esp-14.2.0_20260121/xtensa-esp-elf/bin/xtensa-esp32s3-elf-gcc` | installed by ESP-IDF `install.sh` (MILESTONE_7.md) |

The `$HOME/.espressif/tools/xtensa-esp-elf/` directory contains a single entry, `esp-14.2.0_20260121`. The `find ... -name xtensa-esp32s3-elf-gcc -maxdepth 4` lookup returned the IDF-pinned path above.

## SDKs and firmware tools

| tool | version (verbatim) | path | how installed |
|---|---|---|---|
| ESP-IDF | `v5.5.5` (`git describe --tags`); `version.txt` absent | `/Users/anirudh/esp/esp-idf` | `git clone --depth 1 --branch v5.5.5 --recursive --shallow-submodules` + `./install.sh esp32s3` (MILESTONE_7.md) |
| pico-sdk | `2.1.1` (`git describe --tags --always`) | `/Users/anirudh/pico-sdk` | `git clone --depth 1 --branch 2.1.1` + `git submodule update --init` (MILESTONE_7.md) |
| picotool | `picotool v2.3.1 (Darwin, AppleClang-21.0.0.21000334, Release)` | `/opt/homebrew/bin/picotool` | `brew install picotool` (MILESTONE_7.md) |
| openocd | `zsh: command not found: openocd` | not on PATH (`openocd not found`) | not installed |
| esptool | `esptool.py not found` on PATH; IDF Python env present: `idf5.5_py3.14_env` | `/Users/anirudh/.espressif/python_env/idf5.5_py3.14_env` | installed by ESP-IDF `install.sh`. MILESTONE_7.md records esptool 4.12.0 and esp-idf-size 1.7.1; neither was re-run here. |

## Emulators and document tools

| tool | version (verbatim) | path | how installed |
|---|---|---|---|
| qemu-system-arm | `QEMU emulator version 11.1.1` | `/opt/homebrew/bin/qemu-system-arm` | unknown |
| qemu-system-xtensa | `QEMU emulator version 11.1.1` | `/opt/homebrew/bin/qemu-system-xtensa` | unknown |
| qemu-xtensa (ESP tools dir) | `ls ~/.espressif/tools/qemu-xtensa` → `esp_develop_9.2.2_20260417` | `/Users/anirudh/.espressif/tools/qemu-xtensa/` | unknown |
| tectonic | `Tectonic 0.17.0` | `/opt/homebrew/bin/tectonic` | unknown |
| ruff | `zsh: command not found: ruff` | not on PATH (`ruff not found`) | not installed. MILESTONE_8.md ran it as `uvx ruff` (0.16.8). |

## Serial devices

`ls /dev/cu.usbmodem* /dev/cu.usbserial* /dev/cu.SLAB*`

- zsh: `(eval):1: no matches found: /dev/cu.usbmodem*`
- bash (same glob): `ls: /dev/cu.SLAB*: No such file or directory`, `ls: /dev/cu.usbmodem*: No such file or directory`, `ls: /dev/cu.usbserial*: No such file or directory`

**No board is attached to this machine at the time of recording.** Every `PENDING DEVICE` cell in `results/` remains unmeasured here.

## Sandbox note

The Claude Code sandbox (macOS Seatbelt) blocks the Apple xcrun shim from writing its cache. `gcc`, `clang`, and `make` (`/usr/bin/*`) fail with `couldn't create cache file ... (errno=Operation not permitted)`. This is a sandbox artifact, not a missing compiler. Re-run the three version checks outside the sandbox to record them.

## System packages installed by this run

none yet


## System packages installed by this run

| what | where | how | why |
|---|---|---|---|
| pico-tflmicro at `dfea53b977f131dc50d7060568ad4fd355d4d71e` (19 MB) | `.deps/pico-tflmicro` (gitignored, project-local) | `git clone https://github.com/raspberrypi/pico-tflmicro .deps/pico-tflmicro && git -C .deps/pico-tflmicro checkout dfea53b` (2026-10-10; the sandbox denies writes to a nested `.git/`, so the clone ran unsandboxed) | RP2040 TFLM baseline images (`firmware/tflm/rp2040`), pinned per `results/MILESTONE_8.md`; the `Makefile` and `bench/measure.py` prefer this path when it exists |
