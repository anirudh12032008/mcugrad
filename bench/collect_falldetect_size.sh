#!/usr/bin/env bash
# Build firmware/falldetect for each ESP-IDF target and record its sizes under results/sizes/:
#   falldetect_<target>_total.csv  `idf.py size --format csv` (whole image, by memory type)
#   falldetect_<target>_files.csv  `idf.py size-files --format csv` (per object file)
#   falldetect_<target>_bin.txt    the app binary size line printed by the build
# Needs ESP-IDF exported (`. $IDF_PATH/export.sh`). Build dirs go to $FD_BUILD_ROOT (default /tmp).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/results/sizes"
BUILD_ROOT="${FD_BUILD_ROOT:-/tmp}"
mkdir -p "$OUT"
cd "$ROOT/firmware/falldetect"
for T in ${FD_TARGETS:-esp32 esp32s3}; do
  B="$BUILD_ROOT/falldetect-build-$T"
  rm -rf "$B"
  idf.py -B "$B" -DSDKCONFIG="$B/sdkconfig" set-target "$T" > "$B.log" 2>&1
  idf.py -B "$B" -DSDKCONFIG="$B/sdkconfig" build >> "$B.log" 2>&1
  if grep -E "warning:" "$B.log" | grep -v "/esp-idf/components/" ; then
    echo "warnings in falldetect build for $T (see $B.log)" >&2
    exit 1
  fi
  grep -E "^falldetect.bin binary size" "$B.log" > "$OUT/falldetect_${T}_bin.txt"
  idf.py -B "$B" -DSDKCONFIG="$B/sdkconfig" size --format csv 2>/dev/null \
    | grep -E '^"' > "$OUT/falldetect_${T}_total.csv"
  idf.py -B "$B" -DSDKCONFIG="$B/sdkconfig" size-files --format csv 2>/dev/null \
    | grep -E '^"' > "$OUT/falldetect_${T}_files.csv"
  echo "$T: $(cat "$OUT/falldetect_${T}_bin.txt")"
done
