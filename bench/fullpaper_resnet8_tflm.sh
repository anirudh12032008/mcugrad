#!/usr/bin/env bash
# Full-paper gap G4 (paper/codai/GATE_STATUS.md): ResNet-8 (cifar_resnet_tiny, residual add) vs TFLM.
# Step "host" needs no board. Step "device" needs a board on USB. Run outside the Claude sandbox.
#   bash bench/fullpaper_resnet8_tflm.sh host
#   BOARD=rp2040  PORT=/dev/cu.usbmodem101 bash bench/fullpaper_resnet8_tflm.sh device
#   BOARD=esp32s3 PORT=/dev/cu.usbmodem101 bash bench/fullpaper_resnet8_tflm.sh device
# Host step: ~10-20 min on one core, <1 GB RAM (Python fp32 interpreter over calib + verify images).
# Not yet run end to end: the --resnet flags were added 2026-11-07 and only --help was checked.
set -euo pipefail
cd "$(dirname "$0")/.."
M=cifar_resnet_tiny
case "${1:-}" in
host)
  # emit C (owns the test set), export the same int8 graph to .tflite, then the TFLM host diff
  python3 bench/bench_codegen.py --resnet
  python3 bench/export_tflite.py --resnet
  TFLM_ROOT="${TFLM_ROOT:-$HOME/tflite-micro}" python3 bench/compare_tflm_host.py "$M"
  echo "check results/logs/host/tflm_vs_mcugrad_$M.log: every logit must agree before 'device'"
  ;;
device)
  : "${BOARD:?BOARD=rp2040|esp32s3}"; : "${PORT:?set PORT}"
  for rt in mcugrad tflm tflm_ref; do
    python3 bench/measure.py --board "$BOARD" --port "$PORT" --runtime "$rt" --model "$M"
  done
  for rt in tflm tflm_ref; do
    python3 bench/measure.py --board "$BOARD" --port "$PORT" --runtime "$rt" --model "$M" --tight-arena
  done
  python3 bench/collect_static.py && make -C paper tables
  ;;
*) echo "usage: $0 host|device" >&2; exit 2;;
esac
