#!/usr/bin/env bash
# Compile-only proof for every generated model.c: cross (arm-none-eabi-gcc, freestanding,
# -Werror) and host (cc, -Werror). Cross build must have no undefined symbol outside the
# libgcc integer-helper allowlist documented in results/MILESTONE_7.md ("Cross-compile-only
# proof"): no libc, no libm. Run by the `cross-compile` CI job, and locally via
# `bash bench/check_generated_c.sh`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARM_CC=${ARM_CC:-arm-none-eabi-gcc}
ARM_NM=${ARM_NM:-arm-none-eabi-nm}
HOST_CC=${HOST_CC:-cc}
OUT="${TMPDIR:-/tmp}/check_generated_c.$$"
mkdir -p "$OUT"
trap 'rm -rf "$OUT"' EXIT

# Exactly the libgcc integer helpers results/MILESTONE_7.md documents for Cortex-M0+
# (int64_t multiply/shift, integer divide). Nothing else -- in particular no libc/libm symbol.
ALLOWLIST='^__aeabi_(idiv|idivmod|llsl|lasr|lmul|uidiv|uidivmod|llsr)$'

command -v "$ARM_CC" >/dev/null || { echo "check_generated_c: $ARM_CC not found"; exit 1; }
command -v "$HOST_CC" >/dev/null || { echo "check_generated_c: $HOST_CC not found"; exit 1; }

fail=0
for model_c in "$ROOT"/firmware/generated/*/model.c; do
    model=$(basename "$(dirname "$model_c")")
    echo "=== $model ==="

    obj="$OUT/${model}_arm.o"
    "$ARM_CC" -mcpu=cortex-m0plus -mthumb -std=c99 -Wall -Wextra -pedantic -Werror \
        -Os -ffreestanding -nostdlib -c "$model_c" -o "$obj"
    undefined=$("$ARM_NM" -u "$obj" | awk '{print $2}')
    for sym in $undefined; do
        if ! [[ "$sym" =~ $ALLOWLIST ]]; then
            echo "check_generated_c: $model: undefined symbol '$sym' outside the libgcc allowlist" >&2
            fail=1
        fi
    done
    echo "  arm-none-eabi: OK, undefined: $(echo ${undefined:-<none>} | tr '\n' ' ')"

    "$HOST_CC" -std=c99 -Wall -Wextra -pedantic -Werror -c "$model_c" -o "$OUT/${model}_host.o"
    echo "  host cc: OK"
done

if [ "$fail" -ne 0 ]; then
    echo "check_generated_c: FAILED" >&2
    exit 1
fi
echo "check_generated_c: all generated model.c files clean"
