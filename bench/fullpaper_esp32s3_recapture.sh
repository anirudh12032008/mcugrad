#!/usr/bin/env bash
# Full-paper gap G5 (paper/codai/GATE_STATUS.md): recapture every ESP32-S3 image with ESP-IDF
# assertions OFF, and TFLM with a measured (not derived) tight arena.
# Needs: the ESP32-S3 board on USB, ESP-IDF 5.5 at $IDF_PATH (default ~/esp/esp-idf).
# Run outside the Claude sandbox:   PORT=/dev/cu.usbmodem101 bash bench/fullpaper_esp32s3_recapture.sh
# Time: ~15 images x ~3-5 min build+flash+5 passes. The 2026-10-13 logs are kept (logs are timestamped).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PORT:?set PORT to the ESP32-S3 serial port (ls /dev/cu.*)}"

# 1. stale build dirs carry an sdkconfig generated before ASSERTIONS_DISABLE was in sdkconfig.defaults
rm -rf firmware/esp32s3/build-* firmware/tflm/esp32s3/build-* firmware/onnx2c/esp32s3/build-*
for d in firmware/esp32s3 firmware/tflm/esp32s3 firmware/onnx2c/esp32s3; do
  rm -f "$d/sdkconfig" "$d/sdkconfig.old"
  grep -q '^CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_DISABLE=y' "$d/sdkconfig.defaults" \
    || { echo "missing ASSERTIONS_DISABLE in $d/sdkconfig.defaults" >&2; exit 1; }
done

M="python3 bench/measure.py --board esp32s3 --port $PORT"
fail=()
run() { echo "=== $* ==="; $M "$@" || fail+=("$*"); }
for m in $(ls firmware/generated); do run --runtime mcugrad --model "$m"; done
for m in $(ls firmware/onnx2c/models); do run --runtime onnx2c --model "$m"; done
for m in $(basename -s .tflite firmware/tflm/models/*.tflite); do
  run --runtime tflm --model "$m"; run --runtime tflm --model "$m" --tight-arena
  run --runtime tflm_ref --model "$m"; run --runtime tflm_ref --model "$m" --tight-arena
done

# 2. prove the images were built without assertions (the sdkconfig each build actually used)
for f in firmware/esp32s3/build-*/sdkconfig firmware/tflm/esp32s3/build-*/sdkconfig firmware/onnx2c/esp32s3/build-*/sdkconfig; do
  grep -q '^CONFIG_COMPILER_OPTIMIZATION_ASSERTIONS_DISABLE=y' "$f" || { echo "ASSERTIONS ON in $f" >&2; fail+=("$f"); }
done

# 3. regenerate CSVs, tables and macros; review the diff, then commit with dated ledger rows
python3 bench/collect_static.py
make -C paper tables
git status --short results paper/tables
[ ${#fail[@]} -eq 0 ] || { printf 'FAILED: %s\n' "${fail[@]}" >&2; exit 1; }
echo "done: review 'git diff results/device.csv', add dated rows to paper/codai/CLAIMS_LEDGER.md, commit"
