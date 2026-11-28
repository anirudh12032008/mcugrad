.PHONY: test kernels lint check-docs help m2-mnist m6-codegen m5-quant m5-quant-cifar ablations \
        m7-firmware m8-tflm emu fuzz gpu-fuzz gpu-cpu gpu-report gpu-colab

help:
	@echo "mcugrad targets: test kernels lint m2-mnist m5-quant m5-quant-cifar m6-codegen m7-firmware m8-tflm emu fuzz ablations"
	@echo "Run 'make <target>' to invoke. See Makefile for details."

test:
	python3 -m pytest -q

kernels:
	$(MAKE) -C mcugrad/_kernels

check-docs:
	python3 bench/check_doc_numbers.py

lint: check-docs
	@for cmd in ruff 'python3 -m ruff' 'uvx ruff==0.16.8' 'pipx run ruff==0.16.8'; do \
	  if eval "command -v $$(echo $$cmd | awk '{print $$1}') >/dev/null 2>&1" || eval "$$cmd --version >/dev/null 2>&1"; then \
	    eval "$$cmd check ."; \
	    exit $$?; \
	  fi; \
	done; \
	echo "lint: ruff not found. Install via: pip install ruff==0.16.8 or pipx install ruff==0.16.8" >&2; \
	exit 1

m2-mnist:
	python3 bench/train.py --dataset mnist --epochs 5

m5-quant:
	python3 bench/bench_quant.py

# cifar: 1000 test images, not the full 10k -- see results/MILESTONE_5.md for the timing that
# picked n (the pure-Python fp32 interpreter is ~1 s/image on this net and the run needs 29 of them).
m5-quant-cifar:
	python3 bench/bench_quant.py --model cifar_mobilenet --n 1000 --calib 512 --batch 50

ablations:
	python3 bench/bench_ablations.py

m6-codegen:
	python3 bench/bench_codegen.py

# Differential fuzzer: 1000 random small CNNs, emitted C (cc -Werror) vs the int8 simulator.
# Writes results/fuzz_codegen.csv and the summary in results/notes/fuzz_codegen.md.
FUZZ_N ?= 1000
fuzz:
	python3 bench/fuzz_codegen.py --n $(FUZZ_N)

# --- GPU backend (docs/gpu-backend.md) ----------------------------------------
# gpu-fuzz: 1000 random models -> model.cu (host shim here, nvcc where it exists) vs the references.
# gpu-cpu: the int8 C backend timed on this CPU at batch 1/32/256. gpu-report: regenerate
# results/GPU_MILESTONE_{2..6}.md from results/gpu_*.csv. gpu-colab: everything, on a CUDA GPU.
gpu-fuzz:
	python3 bench/gpu/fuzz_cuda.py --n $(FUZZ_N)
	python3 bench/gpu/fuzz_cuda.py --n $(FUZZ_N) --opts cblock,dp4a,graph
gpu-cpu:
	python3 bench/gpu/bench_cpu.py
gpu-report:
	python3 bench/gpu/report.py
gpu-colab:
	bash bench/gpu/run_all.sh

# --- M7: on-device benchmark firmware ---------------------------------------
# Override these if your toolchains live elsewhere (see results/MILESTONE_7.md).
ARM_TOOLCHAIN     ?= $(HOME)/.arm-toolchain/arm-gnu-toolchain-15.3.rel1-darwin-arm64-arm-none-eabi
XTENSA_TOOLCHAIN  ?= $(HOME)/.espressif-toolchain/xtensa-esp-elf
PICO_SDK_PATH     ?= $(HOME)/pico-sdk
PICO_TFLMICRO_PATH ?= $(if $(wildcard $(CURDIR)/.deps/pico-tflmicro),$(CURDIR)/.deps/pico-tflmicro,$(HOME)/pico-tflmicro)
PICOTOOL_DIR      ?= /opt/homebrew/Cellar/picotool/2.3.1/lib/cmake/picotool
M7_MODELS         ?= $(notdir $(wildcard firmware/generated/*))

# Cross-builds the RP2040 .uf2 for every generated model, records `size -A`,
# re-runs the compile-only proof for both cross compilers, and rewrites results/device.csv.
m7-firmware:
	@mkdir -p results/sizes
	@for m in $(M7_MODELS); do \
	  echo "=== rp2040: $$m ==="; \
	  if PATH="$(ARM_TOOLCHAIN)/bin:$$PATH" PICO_SDK_PATH="$(PICO_SDK_PATH)" \
	       cmake -S firmware/rp2040 -B firmware/rp2040/build-$$m \
	         -DMCUGRAD_MODEL_DIR="$(CURDIR)/firmware/generated/$$m" \
	         -Dpicotool_DIR="$(PICOTOOL_DIR)" >/dev/null \
	     && PATH="$(ARM_TOOLCHAIN)/bin:$$PATH" cmake --build firmware/rp2040/build-$$m -j; then \
	    $(ARM_TOOLCHAIN)/bin/arm-none-eabi-size -A firmware/rp2040/build-$$m/mcugrad_bench.elf \
	      > results/sizes/rp2040_$$m.size || exit 1; \
	  else \
	    rm -f results/sizes/rp2040_$$m.size; \
	    echo "!!! rp2040 link FAILED for $$m (see above; e.g. the flash test set does not fit)."; \
	    echo "!!! Its size cells stay PENDING DEVICE. Shrink n with bench/bench_codegen.py --n."; \
	  fi; \
	  echo "=== compile-only proof: $$m (no libc/libm, freestanding) ==="; \
	  $(ARM_TOOLCHAIN)/bin/arm-none-eabi-gcc -mcpu=cortex-m0plus -mthumb -std=c99 \
	    -Wall -Wextra -pedantic -Werror -Os -ffreestanding -nostdlib \
	    -c firmware/generated/$$m/model.c -o firmware/rp2040/build-$$m/model_arm.o || exit 1; \
	  $(ARM_TOOLCHAIN)/bin/arm-none-eabi-nm -u firmware/rp2040/build-$$m/model_arm.o; \
	  $(XTENSA_TOOLCHAIN)/bin/xtensa-esp32s3-elf-gcc -mlongcalls -std=c99 \
	    -Wall -Wextra -pedantic -Werror -Os -ffreestanding -nostdlib \
	    -c firmware/generated/$$m/model.c -o firmware/rp2040/build-$$m/model_xtensa.o || exit 1; \
	  $(XTENSA_TOOLCHAIN)/bin/xtensa-esp32s3-elf-nm -u firmware/rp2040/build-$$m/model_xtensa.o; \
	done
	python3 bench/collect_static.py

# --- M8: TFLite Micro baseline ----------------------------------------------
# Exports the same int8 graphs to .tflite (no TensorFlow; bench/tflite_export) and rewrites
# results/device.csv (both runtimes). Set TFLM_ROOT to a tflite-micro checkout with the host
# library built (`gmake -f tensorflow/lite/micro/tools/make/Makefile microlite`) to also run the
# host benchmark and the per-image cross-check; see firmware/tflm/README.md, MILESTONE_8.md.
TFLM_ROOT ?= $(HOME)/tflite-micro
M8_MODELS ?= mnist_cnn cifar_mobilenet

m8-tflm:
	python3 bench/export_tflite.py
	python3 bench/collect_static.py
	@if [ -d "$(TFLM_ROOT)/gen" ]; then \
	  mkdir -p results/logs/host; \
	  for m in $(M8_MODELS); do \
	    TFLM_ROOT="$(TFLM_ROOT)" firmware/tflm/build_host.sh $$m || exit 1; \
	    "$${TMPDIR:-/tmp}/bench_tflm_$$m" > results/logs/host/tflm_host_$$m.log || exit 1; \
	    python3 firmware/parse_uart.py results/logs/host/tflm_host_$$m.log || exit 1; \
	  done; \
	  TFLM_ROOT="$(TFLM_ROOT)" python3 bench/compare_tflm_host.py $(M8_MODELS) || exit 1; \
	else \
	  echo "skipping host TFLM run: no $(TFLM_ROOT)/gen (see firmware/tflm/README.md)"; \
	fi

# --- QEMU: target-ISA correctness + instruction counts (NOT device latency) ---
# ARMv6-M on qemu-system-arm -M microbit (brew install qemu) and the real ESP32-S3 images on
# Espressif's qemu-system-xtensa (idf_tools.py install qemu-xtensa). Writes results/emulated.csv
# and results/logs/emu/; see results/notes/emulation.md. Fails if any logit differs from the host.
emu:
	PICO_TFLMICRO_PATH="$(PICO_TFLMICRO_PATH)" python3 bench/run_emulated.py

# --- M3: make measure -------------------------------------------------------
# One board on the bus: build + flash + serial capture + collect_static (bench/measure.py,
# docs/DEVICE_RUNBOOK.md section 0). Never writes device.csv itself; the log is the evidence.
#   make measure BOARD=esp32s3 RUNTIME=tflm_ref MODEL=cifar_mobilenet PORT=/dev/cu.usbserial-0
#   make measure MEASURE_ARGS="--dry-run"      (also --skip-build --skip-flash --runs N --timeout S
#                                            --tight-arena --allow-dirty --allow-unpinned --force --force-stale)
BOARD        ?= rp2040
RUNTIME      ?= mcugrad
MODEL        ?= mnist_cnn
PORT         ?=
MEASURE_ARGS ?=
MEASURE = python3 bench/measure.py --board $(BOARD) $(if $(PORT),--port $(PORT)) $(MEASURE_ARGS)

.PHONY: measure measure-all measure-selftest sizes host-logs reproduce

measure:
	$(MEASURE) --runtime $(RUNTIME) --model $(MODEL)

# Every runtime x model with a source dir for BOARD (firmware/generated/*, firmware/tflm/models/*.tflite,
# firmware/onnx2c/models/*). Re-flashes the one attached board each time; keeps going on failure.
measure-all:
	@ok=""; bad=""; \
	for rt in mcugrad tflm tflm_ref onnx2c; do \
	  case $$rt in \
	    mcugrad) models="$(notdir $(wildcard firmware/generated/*))";; \
	    onnx2c)  models="$(notdir $(wildcard firmware/onnx2c/models/*))";; \
	    *)       models="$(basename $(notdir $(wildcard firmware/tflm/models/*.tflite)))";; \
	  esac; \
	  for m in $$models; do \
	    echo "=== measure: $(BOARD) $$rt $$m ==="; \
	    if $(MEASURE) --runtime $$rt --model $$m; then ok="$$ok $$rt/$$m"; else bad="$$bad $$rt/$$m"; fi; \
	  done; \
	done; \
	echo "=== measure-all summary ($(BOARD)) ==="; \
	echo "ok:    $${ok:- none}"; echo "FAILED:$${bad:- none}"; \
	test -z "$$bad"

# Static footprint refresh for every image, no board: build + `size -A` (measure.py --sizes-only)
# for every (runtime, model) pair measure-all iterates, on each of BOARDS, then collect_static and
# collect_linkmap. Writes only results/sizes/**.size (no logs, no meta). Keeps going on failure.
#   make sizes BOARDS=rp2040     (ESP32-S3 in a sandbox: IDF_COMPONENT_CACHE_PATH=$TMPDIR/idf-component-cache)
BOARDS ?= rp2040 esp32s3

sizes:
	@ok=""; bad=""; \
	for b in $(BOARDS); do \
	for rt in mcugrad tflm tflm_ref onnx2c; do \
	  case $$rt in \
	    mcugrad) models="$(notdir $(wildcard firmware/generated/*))";; \
	    onnx2c)  models="$(notdir $(wildcard firmware/onnx2c/models/*))";; \
	    *)       models="$(basename $(notdir $(wildcard firmware/tflm/models/*.tflite)))";; \
	  esac; \
	  for m in $$models; do \
	    echo "=== sizes: $$b $$rt $$m ==="; \
	    if python3 bench/measure.py --board $$b --sizes-only $(MEASURE_ARGS) --runtime $$rt --model $$m; \
	    then ok="$$ok $$b/$$rt/$$m"; else bad="$$bad $$b/$$rt/$$m"; fi; \
	  done; \
	done; \
	done; \
	echo "=== sizes summary ($(BOARDS)) ==="; \
	echo "ok:    $${ok:- none}"; echo "FAILED:$${bad:- none}"; \
	python3 bench/collect_static.py && python3 bench/collect_linkmap.py && test -z "$$bad"

# No hardware: fake serial, a pty, command construction, --dry-run, log -> collect_static.
measure-selftest:
	python3 -m pytest -q tests/test_measure.py tests/test_device_logs.py

# Host-run evidence for the frozen harness (v2): builds firmware/common/host_main.c + bench_main.c with
# every generated model (mcugrad) and every onnx2c model, runs them, writes
# results/logs/host/{mcugrad,onnx2c}_host_<model>.log (first line `# host: <cc --version>`; parse_uart
# ignores it). out_hash is pass-0 only, so it is independent of BENCH_RUNS. TFLM host logs need a
# tflite-micro host library (make m8-tflm) and are left untouched here.
HOSTCC     ?= cc
HOST_FLAGS  = -std=c99 -O2 -Wall -Wextra -pedantic -D_POSIX_C_SOURCE=199309L -DBENCH_BOARD='"host"' \
              -Ifirmware/common
host-logs:
	@mkdir -p results/logs/host; t="$${TMPDIR:-/tmp}"; \
	for m in $(notdir $(wildcard firmware/generated/*)); do \
	  echo "=== host build: mcugrad $$m ==="; \
	  $(HOSTCC) $(HOST_FLAGS) -Werror -Ifirmware/generated/$$m firmware/common/host_main.c \
	    firmware/common/bench_main.c firmware/generated/$$m/model.c firmware/generated/$$m/testset.c \
	    -o $$t/host_$$m || exit 1; \
	  { echo "# host: $$($(HOSTCC) --version | head -n 1)"; $$t/host_$$m; } \
	    > results/logs/host/mcugrad_host_$$m.log || exit 1; \
	  python3 firmware/parse_uart.py results/logs/host/mcugrad_host_$$m.log >/dev/null || exit 1; \
	done; \
	for m in $(notdir $(wildcard firmware/onnx2c/models/*)); do \
	  echo "=== host build: onnx2c $$m ==="; \
	  $(HOSTCC) $(HOST_FLAGS) -Ifirmware/onnx2c/models/$$m -Ifirmware/generated/$$m \
	    firmware/common/host_main.c firmware/common/bench_main.c firmware/onnx2c/models/$$m/model.c \
	    firmware/generated/$$m/testset.c -o $$t/host_onnx2c_$$m -lm || exit 1; \
	  { echo "# host: $$($(HOSTCC) --version | head -n 1)"; $$t/host_onnx2c_$$m; } \
	    > results/logs/host/onnx2c_host_$$m.log || exit 1; \
	  python3 firmware/parse_uart.py results/logs/host/onnx2c_host_$$m.log >/dev/null || exit 1; \
	done; \
	echo "skipping host TFLM logs: need a tflite-micro host library (make m8-tflm); tflm_host_*.log untouched"

# Regenerate everything derived from results/*.csv. Figures need matplotlib; if they cannot be
# generated the target FAILS (a paper built from stale figures is not a reproduction).
reproduce:
	$(MAKE) -C paper tables
	@MPLCONFIGDIR=$${TMPDIR:-/tmp}/mpl $(MAKE) -C paper figures \
	  || { echo "reproduce: FAILED: the figures could not be generated (matplotlib missing or sandboxed?): python3 -m pip install matplotlib"; exit 1; }
	$(MAKE) check-docs
