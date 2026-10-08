# Fall detector on the device: measurement procedure

Every cell of `results/falldetect_device.csv` is `PENDING DEVICE` until this procedure has been
run on a built device (firmware/falldetect, wiring in its README and `docs/schematic.pdf`). The
CSV is never edited by hand: it is written by `bench/parse_falldetect_log.py` from the two files
below. The paper's on-device table is generated from that CSV.

## What you need

- The assembled device: ESP32 dev board, MPU6050, buzzer stage, LED, button, LiPo + TP4056 + MT3608.
- A digital multimeter that can measure DC current (the 200 mA or 10 A range).
- A thick mattress or crash mat, a phone with the ntfy app subscribed to the device's topic, a
  stopwatch.

## 1. Inference time, stack and heap (serial log)

1. Flash the firmware and start logging over USB:
   `idf.py -p <PORT> flash monitor | tee results/logs/device/falldetect_esp32.log`
2. Leave it running, worn or on a table, for at least 10 minutes. Every minute it prints one
   `FD_STATS` line: the time of every inference (`infer_us_*`), the detector task's stack
   headroom and the free heap.
3. Stop the monitor (Ctrl+]).

## 2. Currents, falls and false alarms (`falldetect_esp32_bench.csv`)

Create `results/logs/device/falldetect_esp32_bench.csv` with a `metric,value` header and one row
per item you measured (leave out what you did not measure; it stays PENDING DEVICE):

| metric | how |
|---|---|
| `current_idle_ma` | Multimeter in series with the battery's + wire (between battery and TP4056 B+), device on, WiFi connected, no alarm. Read the average over about 30 s. |
| `current_alarm_ma` | Same, during the beeping countdown (trigger it with a fall onto the mattress). |
| `battery_mah` | The capacity printed on the cell. |
| `falls_attempted` | Number of falls onto the mattress (mix forward, backward, sideways; knees first, never onto a hard floor). |
| `falls_detected` | How many of them started the countdown within about 4 s. |
| `wear_minutes` | Minutes of normal activity while wearing it (walking, sitting, stairs, lying down). |
| `false_alarms` | Countdowns that started during those minutes. |
| `alert_delay_s` | Stopwatch from the end of an uncancelled countdown to the phone notification. |

Example:

```
metric,value
current_idle_ma,<your multimeter reading>
battery_mah,<capacity printed on the cell>
falls_attempted,<count>
falls_detected,<count>
```

## 3. Regenerate

```
python3 bench/parse_falldetect_log.py
python3 bench/make_falldetect_tables.py && make -C paper/falldetect pdf
```

The battery life row is derived as 0.8 x capacity / idle current, and only once both inputs exist.
