/* ESP32-S3 (ESP-IDF v5.x) platform hooks for the mcugrad benchmark. */
#include <stdarg.h>
#include <stdio.h>
#include "sdkconfig.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_cpu.h"
#include "esp_timer.h"
#include "esp_private/esp_clk.h"
#include "esp_ota_ops.h"
#include "esp_image_format.h"
#include "esp_heap_caps.h"
#include "esp_rom_gpio.h"
#include "soc/gpio_reg.h"
#include "soc/gpio_sig_map.h"
#include "platform.h"

/* ESP-IDF linker symbols (also referenced by components/esp_system/startup.c) */
extern char _data_start, _data_end, _bss_start, _bss_end;

uint32_t bench_cycles(void)   { return (uint32_t)esp_cpu_get_cycle_count(); }
uint64_t bench_micros(void)   { return (uint64_t)esp_timer_get_time(); }
uint32_t bench_clock_hz(void) { return (uint32_t)esp_clk_cpu_freq(); }

void bench_print(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
}

size_t bench_static_ram_bytes(void)
{
    return (size_t)(&_data_end - &_data_start) + (size_t)(&_bss_end - &_bss_start);
}

size_t bench_flash_bytes(void)
{
#ifdef BENCH_SKIP_IMAGE_VERIFY
    /* Espressif QEMU 9.2.2 (esp_develop_9.2.2_20260417) segfaults in esp_image_verify() after
     * "[Digital Signature] Invalid padding" (results/notes/emulation.md); the QEMU runs set this
     * and read the size from the ELF instead. Off by default: on a board nothing changes. */
    return 0;
#endif
    const esp_partition_t *part = esp_ota_get_running_partition();
    esp_image_metadata_t meta;
    esp_partition_pos_t pos;
    if (!part) return 0;
    pos.offset = part->address;
    pos.size   = part->size;
    if (esp_image_verify(ESP_IMAGE_VERIFY_SILENT, &pos, &meta) != ESP_OK) return 0;
    return (size_t)meta.image_len;
}

/* FreeRTOS pre-fills the task stack with 0xA5 and tracks the minimum free space;
 * on ESP-IDF's port uxTaskGetStackHighWaterMark() is in bytes. */
static size_t stack_used_since_paint(void)
{
    return (size_t)CONFIG_ESP_MAIN_TASK_STACK_SIZE - (size_t)uxTaskGetStackHighWaterMark(NULL);
}

/* High water before the pre-warm-up repaint (which erases the fill below it): kept so that
 * stack_high_water_bytes stays whole-boot (TFLM AllocateTensors, first printf), as in v1. */
static size_t s_boot_hw;

size_t bench_stack_high_water_bytes(void)
{
    size_t now = stack_used_since_paint();
    return now > s_boot_hw ? now : s_boot_hw;
}

/* A true repaint: re-fill [stack start, caller frame - margin) with FreeRTOS's own 0xA5 fill byte,
 * so uxTaskGetStackHighWaterMark() (which scans for that byte from the stack start) afterwards
 * reports the minimum free space since the repaint. Only dead stack below the caller is
 * written; an interrupt taken meanwhile pushes its frame below our sp and is dead on return. */
#define STACK_PAINT_MARGIN 256   /* Xtensa windowed ABI: leave the spill areas of live frames */
void bench_stack_repaint(void)
{
    s_boot_hw = stack_used_since_paint();   /* before painting */
    bench_stack_paint(pxTaskGetStackStart(NULL), (char *)esp_cpu_get_sp() - STACK_PAINT_MARGIN);
}
size_t bench_stack_infer_bytes(void) { return stack_used_since_paint(); }

/* Energy marker on GPIO4 (docs/DECISIONS.md 2026-10-10, item 5): one W1TS/W1TC register write.
 * Routed through the IO_MUX/GPIO matrix with the ROM helpers (esp_rom and soc are IDF common
 * components, so no driver dependency is added to the three images that share this file). */
#define MARK_GPIO 4
static void mark_init(void)
{
    esp_rom_gpio_pad_select_gpio(MARK_GPIO);
    esp_rom_gpio_connect_out_signal(MARK_GPIO, SIG_GPIO_OUT_IDX, false, false);
    REG_WRITE(GPIO_OUT_W1TC_REG, 1u << MARK_GPIO);
    REG_WRITE(GPIO_ENABLE_W1TS_REG, 1u << MARK_GPIO);
}
void bench_mark(int level)
{
    REG_WRITE(level ? GPIO_OUT_W1TS_REG : GPIO_OUT_W1TC_REG, 1u << MARK_GPIO);
}
const char *bench_marker_pin(void) { return "GPIO4"; }

/* CPU clock measured, not configured: CCOUNT ticks over >= 100 ms of esp_timer (driven from the
 * 40 MHz XTAL via the systimer, independent of the CPU PLL). Measured once in app_main before
 * MCUGRAD_BEGIN; interrupts are left as they are (a tick ISR only adds a few us of CCOUNT). */
static uint32_t s_clock_measured_khz;

static void measure_clock(void)
{
    uint32_t c0 = esp_cpu_get_cycle_count(), c1;
    int64_t t0 = esp_timer_get_time(), t1;
    do {
        t1 = esp_timer_get_time();
    } while (t1 - t0 < 100000);
    c1 = esp_cpu_get_cycle_count();
    s_clock_measured_khz = (uint32_t)((uint64_t)(c1 - c0) * 1000u / (uint64_t)(t1 - t0));
}

uint32_t bench_clock_measured_khz(void) { return s_clock_measured_khz; }

#ifdef BENCH_EMU_CALIBRATE
/* Emulator self-check, off by default (bench/run_emulated.py, results/notes/emulation.md):
 * the CCOUNT delta over exactly 2*n instructions (addi + bnez per iteration), interrupts
 * masked on this core, so the host can derive what one CCOUNT tick means under QEMU -icount. */
static uint32_t spin_ccount(uint32_t n)
{
    uint32_t c0, c1;
    UBaseType_t irq = portSET_INTERRUPT_MASK_FROM_ISR();
    __asm__ volatile("rsr.ccount %0" : "=r"(c0));
    __asm__ volatile("1: addi %0, %0, -1\n\tbnez %0, 1b\n" : "+r"(n));
    __asm__ volatile("rsr.ccount %0" : "=r"(c1));
    portCLEAR_INTERRUPT_MASK_FROM_ISR(irq);
    return c1 - c0;
}

static void emu_calibrate(void)
{
    static volatile uint32_t n[3] = {1000000, 2000000, 4000000};
    int i;
    for (i = 0; i < 3; i++)
        bench_print("EMU_CALIB_CCOUNT n=%lu insns=%lu ccount=%lu\n", (unsigned long)n[i],
                    (unsigned long)(2u * n[i]), (unsigned long)spin_ccount(n[i]));
}
#endif

void app_main(void)
{
    mark_init();   /* marker low from boot */
    vTaskDelay(pdMS_TO_TICKS(500));
#ifdef BENCH_EMU_CALIBRATE
    emu_calibrate();
#endif
    bench_print("MCUGRAD_RESULT heap_free_bytes=%lu\n",
                (unsigned long)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    measure_clock();
    mcugrad_bench_run();
    for (;;) vTaskDelay(pdMS_TO_TICKS(1000));
}
