/* RP2040 (Cortex-M0+) platform hooks for the mcugrad benchmark. */
#include <stdarg.h>
#include <stdio.h>
#include "pico/stdlib.h"
#include "pico/stdio_usb.h"
#include "hardware/clocks.h"
#include "platform.h"

/* pico-sdk memmap_default.ld symbols */
extern char __data_start__, __bss_end__;             /* .data .. .bss end in RAM */
extern char __flash_binary_start, __flash_binary_end;
extern char __StackBottom, __StackTop;               /* core0 stack (SCRATCH_Y) */

#define STACK_PAINT_MARGIN 128   /* leave the live frames of main() alone */

/* M0+ has no DWT cycle counter: derive cycles from the 1 MHz timer * MHz. */
uint32_t bench_cycles(void)
{
    return (uint32_t)(time_us_64() * (clock_get_hz(clk_sys) / 1000000u));
}
uint64_t bench_micros(void)   { return time_us_64(); }
uint32_t bench_clock_hz(void) { return clock_get_hz(clk_sys); }

void bench_print(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
}

size_t bench_static_ram_bytes(void) { return (size_t)(&__bss_end__ - &__data_start__); }
size_t bench_flash_bytes(void)      { return (size_t)(&__flash_binary_end - &__flash_binary_start); }

size_t bench_stack_high_water_bytes(void)
{
    size_t total = (size_t)(&__StackTop - &__StackBottom);
    size_t untouched = bench_stack_untouched(&__StackBottom, &__StackTop);
    if (untouched == 0) bench_print("MCUGRAD_WARN stack overflowed below __StackBottom\n");
    return total - untouched;
}

int main(void)
{
    /* Paint the unused stack first, while main()'s frame is the only live one. */
    bench_stack_paint(&__StackBottom, (char *)__builtin_frame_address(0) - STACK_PAINT_MARGIN);

    set_sys_clock_khz(125000, true);
    stdio_init_all();
    sleep_ms(2000);   /* give the host a moment to open the USB CDC / UART port */

    mcugrad_bench_run();

    while (true) sleep_ms(1000);   /* keep the port open; results already printed */
}
