# Energy per inference: bench procedure

Fills `results/energy.csv` (schema: `results/schema.md`, section `energy.csv`). Nothing here has been
run on hardware: **every number that would come from the instrument is "measured, not available
yet"**. Never type a number into the CSV; the only path is *raw export -> `bench/energy.py` -> CSV*.

Energy per inference = integral of v*i over each marker-high window. The firmware drives a marker
GPIO HIGH right before each timed inference and LOW right after, on the timed passes only
(`BENCH_RUNS=5` passes over `n` images: n=1000 MNIST, 400 CIFAR), so a clean capture holds exactly
`n * 5` windows.

## Equipment
- Nordic Power Profiler Kit II (source-meter mode) or Joulescope JS110/JS220, sampling >= 100 kS/s.
- 3.3 V supply: the PPK2 supplies it itself (set 3300 mV); a Joulescope only measures, so put it in
  series with an external 3.3 V bench supply.
- A UART adapter for the console (3.3 V logic), jumper wires, the instrument's logic-input lead.

## Wiring
Common to both: instrument supply/current output -> board 3V3 rail, instrument GND -> board GND,
marker pin -> instrument logic input (PPK2 `D0`; Joulescope `IN0`) with a shared ground.

| | RP2040 (Pico) | ESP32-S3 (DevKitC) |
|---|---|---|
| marker pin | GP15 | GPIO4 |
| supply point | 3V3(OUT) pin 36 | 3V3 pin |
| disconnect | VBUS unplugged (no USB cable); tie 3V3_EN (pin 37) to GND so the on-board regulator is off and cannot back-feed | both USB ports unplugged during capture |
| console | UART0 GP0 (TX) / GP1 (RX) to the adapter's RX / TX, GND common, **adapter VCC not connected** | UART0 TXD/RXD to the adapter; bridge isolated, or powered from the DUT supply and its draw accounted for (see below) |
| baud | 115200 | 115200 |

The ESP32-S3-DevKitC's on-board USB-UART bridge is powered from USB and leaks current through the
RX/TX pins. Either unplug USB and use an external adapter with VCC unconnected, or power the bridge
from the DUT rail and state that in the run note; the energy figure then includes the bridge.
Use the same arrangement for every runtime on that board.

## Instrument settings
- Source/supply 3.3 V; PPK2 in **source meter** mode, ampere-meter range on auto; Joulescope current
  range auto, voltage channel enabled.
- Sample rate >= 100 kS/s (PPK2 samples at 100 kS/s). A window must hold >= 2 marker-high samples:
  at 100 kS/s inferences shorter than ~20 us are rejected by the script.
- Marker on `D0` (PPK2) / `IN0` (Joulescope); the board's output is 3.3 V logic.
- Record raw data to disk (do not rely on the live graph). Export **CSV at full rate** (see
  "Raw formats" below); expect ~hundreds of MB per capture.

## Capture sequence (per board, runtime, model)
1. Wire as above with the board unpowered. Flash the image with the marker-enabled firmware first
   (power from USB for programming, then unplug USB), note `git rev-parse --short HEAD`.
2. **Open the console first**: start the serial logger on the adapter (115200) writing to
   `results/logs/energy/<board>_<runtime>_<model>.serial.log`.
3. Start the instrument capture, then enable the supply output (power on the board).
4. Wait for `MCUGRAD_DONE` in the console log. Stop the capture only after it appears.
5. Export the raw CSV to `results/logs/energy/<board>_<runtime>_<model>.csv`.
6. From the serial log read `us_median`, `runs`, `n_images` (keys `MCUGRAD_RESULT us_median=`,
   `runs=`, `n_images=`).

## Ingest
```sh
python3 bench/energy.py --board rp2040 --runtime mcugrad --model mnist_cnn \
    --raw results/logs/energy/rp2040_mcugrad_mnist_cnn.csv --instrument ppk2 \
    --supply-v 3.3 --expect-n 1000 --expect-runs 5 --us-median <us_median from the serial log> \
    --commit <sha measured>
```
Add `--dry-run` first to see the row. The command refuses to write unless `--expect-n` and
`--expect-runs` are given. It writes the row and `<raw>.summary.json` (format, window-width
min/median/max, sample rate, warnings). Re-running replaces the row for that board/runtime/model.

## Raw formats
`--format generic` is the only verified one: header `t_s,i_a[,v_v],marker` (seconds, amperes, volts,
0/1). `ppk2` (`Timestamp(ms),Current(uA),D0..D7`) and `joulescope` (`#time,current,voltage,...`, GPI
column) are parsed by header name with units from a `(unit)` suffix, but have **not been checked
against a real export**. On the first real capture run `--dry-run`; if it errors on the header,
convert the file to `generic` and note it in the run note rather than editing the parser blind.

## Consistency checks (same session as the capture)
- Window count == `n * runs` (the script enforces it; `n_images` and `runs` come from the serial log).
- Median window width within 1% of the serial `us_median` (`--us-median`); else a warning is
  printed and stored in `<raw>.summary.json`. A larger gap means the marker brackets more or less
  than the timed inference: investigate before committing the row.
- Serial `accuracy` and `correct` match the committed `device.csv` row for the same image.
- `power_mw_mean` plausible against the instrument's own average over the active period.

## Do not
- **Do not subtract idle power** from the headline `energy_uj_*`: it is total energy while the
  inference runs. Idle power is reported separately (table below).
- Do not mix boards or voltages: the same physical board, the same 3.3 V and the same console
  topology for every runtime of that board.
- Do not measure over USB power, with the Pico's regulator enabled, or with the adapter's VCC wired.
- Do not edit `results/energy.csv` or the raw export by hand; do not reuse a capture for another
  model; do not average across sessions in the script.

## Table template
Idle power: board powered, sitting in the firmware's end-of-run state after `MCUGRAD_DONE`, marker
low, >= 10 s mean, same wiring. Copy from the instrument's statistics, not from the script.

| board | runtime | model | energy_uj_median | power_mw_mean | idle_mw |
|---|---|---|---|---|---|
| rp2040 | mcugrad | mnist_cnn | measured, not available yet | measured, not available yet | measured, not available yet |
| rp2040 | tflm | mnist_cnn | measured, not available yet | measured, not available yet | measured, not available yet |
| esp32s3 | mcugrad | mnist_cnn | measured, not available yet | measured, not available yet | measured, not available yet |
| esp32s3 | tflm | mnist_cnn | measured, not available yet | measured, not available yet | measured, not available yet |
