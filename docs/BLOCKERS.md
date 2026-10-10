# Blockers (mcugrad-finish)

Things that failed three times or cannot be done on this machine, what was tried, and the
narrower fallback chosen. Hardware gaps live in `HARDWARE_TODO.md`, not here.

## No RP2040 or ESP32-S3 attached (2026-10-10)
`ls /dev/cu.usbmodem* /dev/cu.usbserial* /dev/cu.SLAB*` finds nothing. Every device latency,
accuracy, stack and clock cell therefore stays `PENDING DEVICE` / `\todo{MEASURE}`.
Fallback: the full host path is exercised end to end against a pseudo-terminal fake board
(`make measure-selftest`), and the target-ISA correctness + instruction counts come from QEMU
(`results/emulated.csv`). Procedure for the user: `HARDWARE_TODO.md`.
