# Static footprint refresh, 2026-10-10

Every `runtime=mcugrad` image was rebuilt from the generated C at HEAD (model.c regenerated 2026-10-03 by
5f51cf3; the committed `.size` files dated from 2026-09-24, commit 5285b78). Toolchains: `docs/ENVIRONMENT.md`.
Commands: `make m7-firmware` (RP2040, Arm GNU 15.3.Rel1, pico-sdk 2.1.1) and `idf.py build` per model
(ESP-IDF v5.5.5, see `results/notes/esp32s3_build.md`), then `python3 bench/collect_static.py`.
TFLM and onnx2c images do not compile model.c and were not rebuilt (their `testset.c` is unchanged since 2026-09-22).
Rationale: `docs/DECISIONS.md` (2026-10-10, stale static footprint numbers).

| board | model | fusion | flash_bytes before | after | Δ | static_ram before | after | Δ |
|---|---|---|---|---|---|---|---|---|
| esp32s3 | cifar_mobilenet | off | 1,494,015 | 1,494,027 | +12 | 50,084 | 50,084 | +0 |
| esp32s3 | cifar_mobilenet | on | 1,473,239 | 1,473,251 | +12 | 37,796 | 37,796 | +0 |
| esp32s3 | cifar_mobilenet_randinit | on | 858,663 | 858,675 | +12 | 36,196 | 36,196 | +0 |
| esp32s3 | mnist_cnn | off | 991,163 | 991,135 | -28 | 34,660 | 34,660 | +0 |
| esp32s3 | mnist_cnn | on | 989,967 | 989,971 | +4 | 29,956 | 29,956 | +0 |
| rp2040 | cifar_mobilenet | off | 1,355,160 | 1,355,160 | +0 | 44,008 | 44,008 | +0 |
| rp2040 | cifar_mobilenet | on | 1,333,456 | 1,329,944 | -3,512 | 31,720 | 31,720 | +0 |
| rp2040 | cifar_mobilenet_randinit | on | 718,848 | 715,344 | -3,504 | 30,120 | 30,120 | +0 |
| rp2040 | mnist_cnn | off | 840,032 | 840,760 | +728 | 28,584 | 28,584 | +0 |
| rp2040 | mnist_cnn | on | 838,112 | 838,672 | +560 | 23,880 | 23,880 | +0 |

Latency, accuracy, stack and clock cells are unchanged: still `PENDING DEVICE` (no board attached).
These numbers will be refreshed once more when the harness freeze (`fin-m2`) lands, since that rebuild
changes the harness code linked into every image.
