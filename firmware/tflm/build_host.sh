#!/bin/sh
# Host build of the TFLite Micro baseline (M8). Links the SAME firmware/common/host_main.c
# platform hooks and the SAME generated test set as the mcugrad host build in MILESTONE_6.md,
# so the two binaries differ only in the runtime.
#
#   TFLM_ROOT=~/tflite-micro firmware/tflm/build_host.sh mnist_cnn [extra clang++ flags...]
#
# TFLM_ROOT must be a tflite-micro checkout whose host library has been built with
#   make -f tensorflow/lite/micro/tools/make/Makefile microlite
# (GNU make >= 3.82: use `gmake` on macOS). Output binary: $OUT/bench_tflm_<model>.
set -eu

MODEL="${1:-mnist_cnn}"
[ $# -gt 0 ] && shift
: "${TFLM_ROOT:?set TFLM_ROOT to a tflite-micro checkout with microlite built}"
HERE=$(cd "$(dirname "$0")" && pwd)
OUT="${OUT:-${TMPDIR:-/tmp}}"

DL="$TFLM_ROOT/tensorflow/lite/micro/tools/make/downloads"
LIB=$(find "$TFLM_ROOT/gen" -name libtensorflow-microlite.a | head -1)
[ -n "$LIB" ] || { echo "no libtensorflow-microlite.a under $TFLM_ROOT/gen; run microlite first" >&2; exit 1; }

INC="-I$TFLM_ROOT -I$DL/flatbuffers/include -I$DL/gemmlowp -I$DL/ruy"
# MUST match the library's COMMON_FLAGS: TF_LITE_STATIC_MEMORY changes the TfLiteTensor
# layout, so mixing it in/out silently reads the wrong struct fields (type=FLOAT32, then
# a segfault on tensor->dims). See tensorflow/lite/micro/tools/make/Makefile COMMON_FLAGS.
ABI="-DTF_LITE_STATIC_MEMORY -DTF_LITE_DISABLE_X86_NEON -DTF_LITE_USE_CTIME -fno-rtti -fno-exceptions"
GEN="$HERE/../generated/$MODEL"   # mcugrad codegen output: testset.{h,c} shared with the mcugrad build

set -x
cc -std=c99 -O2 -Wall -Wextra -pedantic -D_POSIX_C_SOURCE=199309L -DBENCH_BOARD='"host"' \
   -I"$HERE/../common" -c "$HERE/../common/host_main.c" -o "$OUT/host_main.o"
cc -std=c99 -O2 -Wall -Wextra -pedantic -I"$HERE/models" \
   -c "$HERE/models/${MODEL}_model.c" -o "$OUT/${MODEL}_model.o"
cc -std=c99 -O2 -Wall -Wextra -pedantic -I"$GEN" \
   -c "$GEN/testset.c" -o "$OUT/${MODEL}_testset.o"
# shellcheck disable=SC2086
clang++ -std=c++17 -O2 -DNDEBUG $ABI $INC -I"$HERE/../common" -I"$HERE/models" -I"$GEN" \
   -DBENCH_BOARD='"host"' -DTFLM_MODEL_H="\"${MODEL}_model.h\"" \
   "$@" -c "$HERE/common/tflm_main.cc" -o "$OUT/tflm_main.o"
clang++ -o "$OUT/bench_tflm_${MODEL}" \
   "$OUT/tflm_main.o" "$OUT/host_main.o" "$OUT/${MODEL}_model.o" "$OUT/${MODEL}_testset.o" "$LIB"
set +x
echo "built $OUT/bench_tflm_${MODEL}"
