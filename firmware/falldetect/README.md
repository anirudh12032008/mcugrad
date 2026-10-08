# Wearable fall detector (ESP32 + MPU6050 + mcugrad)

A belt-worn device for elderly people who live alone. A small neural network, trained and
compiled to C by mcugrad, watches the accelerometer and recognises a fall on the device, with no
internet or cloud involved. After a fall it beeps and flashes for 15 s. If the wearer does not
press "I'm OK", it sends a push notification to a family member's phone through
[ntfy](https://ntfy.sh).

```
MPU6050 --I2C--> ESP32 --------------------------------------------> WiFi --> ntfy --> phone
200 Hz           average 4 -> 50 Hz -> last 2.56 s -> fall_cnn (int8 C, 8,146 weights)
                 every 0.5 s: "fall"? -> buzzer + LED countdown -> button = "I'm OK"
```

Accuracy on held-out people from the SisFall dataset: [`results/falldetect.md`](../../results/falldetect.md).
Measured on the host, not on a worn device; see "Limitations".

## Schematic

![Fall-detector schematic](docs/schematic.png)

Vector version: [`docs/schematic.pdf`](docs/schematic.pdf), drawn from
[`docs/schematic_body.tex`](docs/schematic_body.tex), the same source as the paper's figure.

## Parts

| Part | Qty | Notes |
|---|---|---|
| ESP32-WROVER dev board (ESP32-S3 boards also work) | 1 | Has WiFi. Firmware builds for `esp32` and `esp32s3`. RP2040-Zero has no WiFi and cannot send the alert. |
| MPU6050 module (GY-521) | 1 | Accelerometer + gyro on I2C; only the accelerometer is used. |
| Active buzzer, 5 V or 3.3 V | 1 | "Active" = beeps when powered, no tone generation needed. |
| NPN transistor BC547 or 2N2222 | 1 | Switches the buzzer; a GPIO pin should not drive it directly. |
| 1 kΩ resistor | 1 | Transistor base resistor. |
| 1N4148 diode | 1 | Across the buzzer, only if it is a magnetic (coil) buzzer. |
| Red LED + 220 Ω resistor | 1 + 1 | Alarm light. |
| Push button (momentary) | 1 | "I'm OK" / acknowledge / hold 2 s for SOS. |
| Power: USB power bank, **or** 1-cell LiPo (e.g. 1000 mAh) + TP4056 charger module (with protection) + MT3608 boost module set to 5 V | 1 set | See "Power". |
| Slide switch, small box, belt clip, wires | - | |

## Wiring (ESP32-WROVER dev board; pins are `idf.py menuconfig` options)

| From | To | Why |
|---|---|---|
| GY-521 VCC | 3V3 | The module has its own regulator; 3.3 V keeps I2C at 3.3 V logic. |
| GY-521 GND | GND | |
| GY-521 SDA | GPIO 21 | I2C data (GY-521 already has pull-up resistors). |
| GY-521 SCL | GPIO 22 | I2C clock. |
| GY-521 AD0 | GND | I2C address 0x68. |
| GPIO 25 | 1 kΩ -> transistor base | Base current ≈ (3.3 − 0.7) V / 1 kΩ ≈ 2.6 mA, enough to saturate it. |
| Transistor emitter | GND | |
| Transistor collector | buzzer (−) | Buzzer (+) to 5V (or 3V3 for a 3.3 V buzzer). The transistor is a low-side switch. |
| GPIO 26 | 220 Ω -> LED anode, cathode -> GND | LED current ≈ (3.3 − 2.0) V / 220 Ω ≈ 6 mA. |
| GPIO 27 | button -> GND | Internal pull-up: pin reads 1 when released, 0 when pressed. |

ESP32-S3 defaults (the S3 has no GPIO 22/25/26/27): SDA 8, SCL 9, buzzer 4, LED 5, button 6.
Avoid GPIO 16/17 on WROVER boards; the PSRAM uses them.

## Power

- **Easiest:** a small USB power bank into the board's USB port.
- **Wearable:** LiPo -> TP4056 (charges over USB, cuts off an over-discharged cell) -> MT3608
  boost, adjusted to 5.0 V with a multimeter **before** connecting -> board's 5V/VIN pin. A dev
  board's 3.3 V regulator needs about 4.4 V or more in, which a LiPo (4.2 V full, 3.0 V empty)
  cannot supply, hence the boost. Do not plug in the board's USB while the boost feeds 5V.
- **Battery life:** measure the current with a multimeter in series with the battery, then
  hours ≈ capacity (mAh) × 0.8 / current (mA). Nobody has measured it yet: **PENDING DEVICE**.

## Mounting: match the training data

The model learned from SisFall, whose sensor sat at the front of the waist with these axes. Mount
the GY-521 the same way (its axes are printed on the board):

- **Y** arrow pointing **down**, towards the feet. Standing, the Y reading is about −1 g.
- **Z** (out of the chip's top face) pointing **forward**, away from the belly.
- **X** then points to the wearer's **right**.

Training used random tilts of up to ±15°, so the mounting does not need to be exact, but it must
not be rotated 90° or upside down.

## Software

1. **Phone:** install the ntfy app (Android or iOS). Subscribe to a topic with a long, hard-to-guess
   name such as `fall-grandma-7f3k9q2x`. Anyone who knows the name can read it.
2. **ESP-IDF v5.5** (the version this was built with, v5.5.5):
   https://docs.espressif.com/projects/esp-idf/en/stable/esp32/get-started/
3. Build and flash:
   ```sh
   cd firmware/falldetect
   idf.py set-target esp32          # or esp32s3
   idf.py menuconfig                # "Fall detector": WiFi SSID/password, ntfy topic, pins
   idf.py build flash monitor       # monitor shows the log; Ctrl+] to quit
   ```
   The model comes from `../generated/fall_cnn/model.c`. To retrain and regenerate it:
   ```sh
   python3 bench/train.py --dataset sisfall --epochs 30 --augment --seed 0 --run fall_cnn-sgd-s0
   python3 bench/bench_codegen.py --models fall_cnn --fusion on
   python3 bench/eval_falls.py      # writes main/input_lut.h and results/falldetect.*
   ```

## Testing on the device

The checks below are what turns "should work" into "works". Write down what happens.

1. **Boot:** one short beep. The phone gets "Fall detector online" (low priority).
2. **SOS:** hold the button for 2 s. The phone gets "SOS button pressed", and the LED stays on
   with a beep every 2 s. A short press acknowledges it and sends "Wearer is OK".
3. **Daily activities:** wear it and walk, sit, stand up, climb stairs and lie down for
   10-15 minutes. Count any false alarms (each one starts the beeping countdown).
4. **Fall, cancelled:** fall onto a thick mattress (knees first, arms out, never onto a hard floor).
   The beeping countdown should start within about 2 s. Press the button and it stops.
5. **Fall, not cancelled:** repeat and do not press. After 15 s the phone gets "Fall detected".
6. Repeat 4/5 for falls forward, backward and to the side, about 10 each, and record how many
   are detected.

The serial log prints `FALL detected` with the model's two output values each time. Set the
log level to Debug to see the outputs of every inference.

## Recording the on-device measurements

Every minute the firmware prints an `FD_STATS` line with the inference time, the detector
task's stack headroom and the free heap. Capture the serial log, write down your multimeter
readings and fall counts, and run `bench/parse_falldetect_log.py`. The step-by-step procedure
is in [`results/notes/falldetect_device.md`](../../results/notes/falldetect_device.md), and the
result lands in `results/falldetect_device.csv` and the paper's on-device table.

## Collecting your own data

Enable *Fall detector → Print every 50 Hz sample* in menuconfig. The serial port then prints
`S,x,y,z` lines in exactly the coding the model was trained on (1/16 g steps, 128 = 0 g). Save
them with `idf.py monitor | tee walk_01.txt` while doing one labelled activity per file. These
recordings can later be used to fine-tune the model on your own sensor and body.

## How the pieces were checked (all on a PC, none on a device)

- The C code that decides "fall or not" (`main/fd_core.c`: sensor coding, sliding window,
  K-in-a-row rule, lockout) runs inside `tests/test_falldetect_fw.py`. On real validation
  recordings it produces exactly the same model outputs and alarm times as
  `bench/eval_falls.py`, which produced the accuracy numbers.
- The model's C code is checked byte-for-byte against mcugrad's int8 simulator
  (`results/host_bitexact.csv`).
- The whole firmware compiles with ESP-IDF v5.5.5 for `esp32` and `esp32s3` with no warnings.
  It has **not** run on a board yet: I2C, WiFi, ntfy and the buzzer/button logic are untested.

## Limitations

- **Not a medical device.** It can miss falls and raise false alarms.
- The falls in SisFall were acted out by young adults onto soft mats, plus one 60-year-old judo
  expert. Real falls of elderly people, such as slow slides to the floor, can look different.
- SisFall used a different accelerometer (ADXL345). Both are converted to g, but the difference
  is not measured.
- WiFi only: no alert outside WiFi range. A GSM module (e.g. SIM800L) could send SMS instead.
