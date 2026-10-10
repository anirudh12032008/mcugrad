/* Hooks each board's main.c implements for the portable benchmark (bench_main.c). */
#ifndef MCUGRAD_PLATFORM_H
#define MCUGRAD_PLATFORM_H

#include <stddef.h>
#include <stdint.h>

#ifndef BENCH_BOARD
#define BENCH_BOARD "unknown"
#endif

/* --- provided by the board --- */
uint32_t bench_cycles(void);            /* free-running CPU cycle counter; diffs taken mod 2^32 */
uint64_t bench_micros(void);            /* monotonic microseconds */
uint32_t bench_clock_hz(void);          /* CPU clock */
void     bench_print(const char *fmt, ...);
size_t   bench_static_ram_bytes(void);  /* .data + .bss from linker symbols */
size_t   bench_flash_bytes(void);       /* size of the flashed image; 0 = unknown */
size_t   bench_stack_high_water_bytes(void); /* max stack used since boot */
/* harness contract v2 (docs/DECISIONS.md 2026-10-10 "Plan attack outcomes" items 5, 8, 9) */
void     bench_mark(int level);         /* energy marker pin: 1 just before the timer start, 0 just
                                           after the stop, timed passes only; no-op without a pin */
const char *bench_marker_pin(void);     /* "GP15" / "GPIO4" / "none" */
uint32_t bench_clock_measured_khz(void); /* CPU clock from an independent counter; 0 = none */
void     bench_stack_repaint(void);     /* re-paint the free stack below the caller (pre warm-up) */
size_t   bench_stack_infer_bytes(void); /* stack used since bench_stack_repaint() */

/* --- provided by bench_main.c --- */
void   mcugrad_bench_run(void);
/* Stack-paint helpers for boards without an RTOS high-water API:
 * paint [lo,hi) at boot, later count untouched bytes from lo upward. */
void   bench_stack_paint(void *lo, void *hi);
size_t bench_stack_untouched(const void *lo, const void *hi);

#endif
