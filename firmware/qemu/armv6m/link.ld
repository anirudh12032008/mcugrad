/* QEMU `microbit` machine (nRF51 SoC, Cortex-M0 CPU model) with its flash/SRAM enlarged to
 * the Raspberry Pi Pico's sizes (2 MB flash, 264 KB SRAM) via
 *   -global nrf51-soc.flash-size=0x200000 -global nrf51-soc.sram-size=0x42000
 * See results/notes/emulation.md. Code, rodata (weights, test set) execute from flash at 0;
 * .data/.bss/stack live in SRAM at 0x20000000. */
ENTRY(reset_handler)

MEMORY
{
    FLASH (rx)  : ORIGIN = 0x00000000, LENGTH = 0x200000
    RAM   (rwx) : ORIGIN = 0x20000000, LENGTH = 0x42000
}

STACK_SIZE = 0x4000;   /* painted at boot; high-water mark reported */

SECTIONS
{
    .text :
    {
        KEEP(*(.vectors))
        *(.text*)
        KEEP(*(.init)) KEEP(*(.fini))
        . = ALIGN(4);
        __preinit_array_start = .; KEEP(*(.preinit_array*)) __preinit_array_end = .;
        __init_array_start = .;    KEEP(*(SORT(.init_array.*))) KEEP(*(.init_array*)) __init_array_end = .;
        __fini_array_start = .;    KEEP(*(.fini_array*)) __fini_array_end = .;
        *(.rodata*)
        . = ALIGN(4);
    } > FLASH

    .ARM.exidx : { *(.ARM.exidx* .gnu.linkonce.armexidx.*) } > FLASH

    __data_load__ = LOADADDR(.data);
    .data : ALIGN(4)
    {
        __data_start__ = .;
        *(.data*)
        . = ALIGN(4);
        __data_end__ = .;
    } > RAM AT > FLASH
    __flash_end__ = __data_load__ + SIZEOF(.data);

    .bss (NOLOAD) : ALIGN(4)
    {
        __bss_start__ = .;
        *(.bss*) *(COMMON)
        . = ALIGN(4);
        __bss_end__ = .;
    } > RAM

    .heap (NOLOAD) : ALIGN(8) { end = .; _end = .; } > RAM

    __StackTop = ORIGIN(RAM) + LENGTH(RAM);
    __StackBottom = __StackTop - STACK_SIZE;
    ASSERT(__StackBottom >= end, "RAM overflow: .data+.bss collide with the stack")
}
