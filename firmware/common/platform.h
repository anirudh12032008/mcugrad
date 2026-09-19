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

/* --- provided by bench_main.c --- */
void   mcugrad_bench_run(void);
/* Stack-paint helpers for boards without an RTOS high-water API:
 * paint [lo,hi) at boot, later count untouched bytes from lo upward. */
void   bench_stack_paint(void *lo, void *hi);
size_t bench_stack_untouched(const void *lo, const void *hi);

#endif
