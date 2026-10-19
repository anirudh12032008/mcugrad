/* Bare-metal ARMv6-M (Cortex-M0/M0+) platform port of the mcugrad benchmark for QEMU.
 *
 * Runs the SAME firmware/common/bench_main.c loop (or firmware/tflm/common/tflm_main.cc) over
 * the SAME generated model.c/testset.c as the RP2040 build, compiled -mcpu=cortex-m0plus
 * -mthumb, on QEMU's `microbit` machine, whose CPU model is a Cortex-M0 (ARMv6-M: QEMU UNDEFs
 * every Thumb-2 encoding outside the v6-M subset, so a stray v7-M instruction would HardFault
 * here instead of silently running). Output: ARM semihosting (SYS_WRITE0) -> QEMU stdout.
 *
 * bench_cycles() is NOT a cycle counter here: it returns the number of guest instructions
 * executed so far, written into r0 by the QEMU TCG plugin firmware/qemu/insn_count.c at the
 * `bx lr` of emu_icount(). Without the plugin it returns 0. bench_micros()/bench_clock_hz()
 * return 0: emulated time means nothing. See results/notes/emulation.md.
 *
 * -DEMU_CALIBRATE replaces the benchmark with the instruction-counter self-check.
 */
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include "platform.h"

extern char __data_load__, __data_start__, __data_end__, __bss_start__, __bss_end__;
extern char __flash_end__, __StackBottom, __StackTop;
extern void __libc_init_array(void);

#define SYS_WRITE0 0x04
#define SYS_EXIT   0x18
#define ADP_Stopped_ApplicationExit    0x20026
#define ADP_Stopped_RunTimeErrorUnknown 0x20023
#define STACK_PAINT_MARGIN 128

static int semihost(int op, const void *arg)
{
    register int r0 __asm("r0") = op;
    register const void *r1 __asm("r1") = arg;
    __asm volatile("bkpt 0xab" : "+r"(r0) : "r"(r1) : "memory");
    return r0;
}

static void __attribute__((noreturn)) emu_exit(int ok)
{
    semihost(SYS_EXIT, (const void *)(uintptr_t)(ok ? ADP_Stopped_ApplicationExit
                                                    : ADP_Stopped_RunTimeErrorUnknown));
    for (;;) {}
}

/* `movs r0,#0` then `bx lr`; insn_count.c overwrites r0 just before the `bx lr` (at
 * emu_icount+2, the address bench/run_emulated.py passes as the plugin's pc=). */
__attribute__((naked, noinline)) uint32_t emu_icount(void)
{
    __asm volatile("movs r0, #0\n\tbx lr\n");
}

uint32_t bench_cycles(void)   { return emu_icount(); }
uint64_t bench_micros(void)   { return 0; }
uint32_t bench_clock_hz(void) { return 0; }

void bench_print(const char *fmt, ...)
{
    static char buf[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    semihost(SYS_WRITE0, buf);
}

/* TFLM's porting hooks (tensorflow/lite/micro/debug_log.h). pico-tflmicro defines them in
 * system_setup.cpp next to pico-sdk stdio init, which bench/run_emulated.py leaves out; here
 * they go to semihosting. Unreferenced (and dropped by --gc-sections) in the mcugrad build. */
void DebugLog(const char *format, va_list args)
{
    static char buf[256];
    vsnprintf(buf, sizeof buf, format, args);
    semihost(SYS_WRITE0, buf);
}
int DebugVsnprintf(char *buffer, size_t buf_size, const char *format, va_list vlist)
{
    return vsnprintf(buffer, buf_size, format, vlist);
}

size_t bench_static_ram_bytes(void) { return (size_t)(&__bss_end__ - &__data_start__); }
size_t bench_flash_bytes(void)      { return (size_t)(uintptr_t)&__flash_end__; }

/* High water before the pre-warm-up repaint (which erases the paint below it): kept so that
 * stack_high_water_bytes stays whole-boot, as in harness v1 (same as firmware/rp2040/main.c). */
static size_t s_boot_hw;

size_t bench_stack_high_water_bytes(void)
{
    size_t total = (size_t)(&__StackTop - &__StackBottom);
    size_t untouched = bench_stack_untouched(&__StackBottom, &__StackTop);
    if (untouched == 0) bench_print("MCUGRAD_WARN stack overflowed below __StackBottom\n");
    return total - untouched > s_boot_hw ? total - untouched : s_boot_hw;
}

/* No marker pin and no clock under emulation; the stack repaint is real (same as RP2040). */
void bench_mark(int level)              { (void)level; }
const char *bench_marker_pin(void)      { return "none"; }
uint32_t bench_clock_measured_khz(void) { return 0; }

static char *s_repaint_hi;   /* top of the last repaint: stack_infer_bytes counts up to here */

__attribute__((noinline)) void bench_stack_repaint(void)
{
    s_boot_hw = bench_stack_high_water_bytes();   /* before painting */
    s_repaint_hi = (char *)__builtin_frame_address(0) - STACK_PAINT_MARGIN;
    bench_stack_paint(&__StackBottom, s_repaint_hi);
}

/* From the deepest byte touched since the repaint up to __StackTop, the same reference point as
 * stack_high_water_bytes, so the two keys are comparable (infer <= high water). */
size_t bench_stack_infer_bytes(void)
{
    if (!s_repaint_hi) return 0;
    return (size_t)(&__StackTop - &__StackBottom) - bench_stack_untouched(&__StackBottom, s_repaint_hi);
}

#ifdef EMU_CALIBRATE
/* Exactly 2*n instructions for n >= 1 (subs + bne per iteration). GCC wraps Thumb-1 inline asm
 * in divided syntax, where `sub rN, #1` is the 16-bit flag-setting SUBS. */
__attribute__((noinline)) static void spin(uint32_t n)
{
    __asm volatile("1: sub %0, #1\n\tbne 1b\n" : "+l"(n) : : "cc");
}
__attribute__((noinline)) static void noop(void) { __asm volatile(""); }

static uint32_t timed_spin(uint32_t n)
{
    uint32_t c0 = bench_cycles();
    spin(n);
    return bench_cycles() - c0;
}

/* Same shape as the timed region of bench_main.c: whatever it reports beyond model_run(). */
static uint32_t timed_noop(void)
{
    uint32_t c0 = bench_cycles();
    uint64_t t0 = bench_micros();
    noop();
    uint64_t t1 = bench_micros();
    uint32_t c1 = bench_cycles();
    (void)t0;
    (void)t1;
    return c1 - c0;
}

static int calibrate(void)
{
    static volatile uint32_t n1 = 1000, n2 = 1000000;
    uint32_t d1 = timed_spin(n1), d2 = timed_spin(n2), d2b = timed_spin(n2);
    uint32_t over = timed_noop();
    int ok = d2 - d1 == 2u * (n2 - n1) && d2 == d2b && d1 != 0;
    bench_print("EMU_CALIB n1=%lu d1=%lu n2=%lu d2=%lu d2_repeat=%lu diff=%lu expected=%lu "
                "harness_overhead=%lu ok=%d\n",
                (unsigned long)n1, (unsigned long)d1, (unsigned long)n2, (unsigned long)d2,
                (unsigned long)d2b, (unsigned long)(d2 - d1), (unsigned long)(2u * (n2 - n1)),
                (unsigned long)over, ok);
    return ok;
}
#endif

void hardfault_c(const uint32_t *frame)
{
    bench_print("MCUGRAD_ERROR hardfault pc=0x%08lx lr=0x%08lx\n",
                (unsigned long)frame[6], (unsigned long)frame[5]);
    emu_exit(0);
}

__attribute__((naked)) static void hardfault_handler(void)
{
    __asm volatile("mrs r0, msp\n\tldr r1, =hardfault_c\n\tbx r1\n\t.ltorg\n");
}

static void default_handler(void)
{
    bench_print("MCUGRAD_ERROR unexpected exception\n");
    emu_exit(0);
}

void reset_handler(void);

typedef union { void (*fn)(void); void *sp; } vector_t;

__attribute__((section(".vectors"), used)) static const vector_t s_vectors[16] = {
    {.sp = &__StackTop}, {.fn = reset_handler}, {.fn = default_handler},
    {.fn = hardfault_handler}, {.fn = default_handler}, {.fn = default_handler},
    {.fn = default_handler}, {0}, {0}, {0}, {0}, {.fn = default_handler},
    {.fn = default_handler}, {0}, {.fn = default_handler}, {.fn = default_handler},
};

/* no crti/crtn (-nostartfiles): __libc_init_array calls these */
void _init(void) {}
void _fini(void) {}

void reset_handler(void)
{
    char *s = &__data_load__, *d = &__data_start__;
    while (d < &__data_end__) *d++ = *s++;
    for (d = &__bss_start__; d < &__bss_end__; d++) *d = 0;
    bench_stack_paint(&__StackBottom, (char *)__builtin_frame_address(0) - STACK_PAINT_MARGIN);
    __libc_init_array();
#ifdef EMU_CALIBRATE
    emu_exit(calibrate());
#else
    mcugrad_bench_run();
    emu_exit(1);
#endif
}
