# results/sizes/ — verbatim cross-compiler size output

One `<board>_<model>.size` per link, captured as **sysv** `size -A <elf>` (never Berkeley
format — see the docstring in `bench/collect_static.py`). `.idfsize` files beside them hold
the ESP-IDF `idf.py size` summary and the per-component breakdown; nothing reads them, they
are provenance for `results/MILESTONE_7.md` / `MILESTONE_8.md`.

```
<board>_<model>.size            mcugrad firmware   -> bench/collect_static.py
<board>_<model>_nofuse.size     same, fusion off   -> row model=<model>, fusion=off
tflm/<board>_<model>.size       TFLM baseline      -> bench/collect_static.py (runtime=tflm)
onnx2c/<board>_<model>.size     onnx2c baseline    -> bench/collect_static.py (runtime=onnx2c;
                                                   results/notes/onnx2c_baseline.md)
```

`<model>_nofuse` is the link of `firmware/generated/<model>_nofuse/`, the same checkpoint
emitted with `ir.passes.fuse` removed (`bench/bench_codegen.py --fusion off`). The collector
splits the suffix off into the `fusion` column rather than inventing a model
(`bench/collect_static.size_stem()`), so `results/ABLATIONS.md` can put an emitted binary
behind its fusion-off row.

A file with an extra dotted qualifier before `.size`
(`tflm/rp2040_mnist_cnn.tight-arena-10368.size`,
`tflm/esp32s3_cifar_mobilenet.OVERSIZE-testset400.size`) is **not** picked up by the collector:
the name no longer matches `<board>_<model>.size`. That is deliberate — those links are
variants, not the shipping configuration. `OVERSIZE-*` means the image linked but does not fit
the target's flash or app partition, so its cells stay `PENDING DEVICE`; the tail after
`OVERSIZE-` records the test set it was built with.

## ESP32-S3 section classification (as implemented in `bench/collect_static.py`)

Derived from real ESP-IDF v5.5.5 links and checked against `idf.py size` on both models that fit.

| set | sections |
|---|---|
| `FLASH` | `.rtc.text` `.rtc.force_fast` `.rtc.force_slow` `.iram0.vectors` `.iram0.text` `.flash.text` `.flash.appdesc` `.flash.rodata` |
| `INIT_IN_FLASH` | `.dram0.data` (image in flash, live in DRAM — counted in both totals) |
| `RAM` | `.dram0.data` `.dram0.bss` `.noinit` `.rtc_noinit` |
| `RESERVED` | `.dram0.dummy` `.flash_rodata_dummy` `.ext_ram.dummy` `.rtc_reserved` `.iram0.text_end` `.dram0.heap_start` |

Why each `RESERVED` entry is excluded:

* `.dram0.dummy`, `.flash_rodata_dummy`, `.ext_ram.dummy` are **linker address-space
  placeholders**, not content. IDF emits them so the DRAM/flash-cache windows line up with
  the IRAM/rodata actually used. Counting them would roughly double `flash_bytes`
  (`.ext_ram.dummy` alone is 983008 B on `mnist_cnn`).
* `.rtc_reserved` (24 B) is RTC memory the ROM reserves, not application `.data`/`.bss`.
* `.iram0.text_end` (73 B mcugrad / 245 B TFLM) is the IRAM segment's alignment tail.
  Excluding it is what makes the total agree with `idf.py size` **exactly**; see below.
* `.dram0.heap_start` is a zero-size marker.

### The classification is verified, not guessed

With the sets above, `flash_bytes` equals `idf.py size`'s **"Total image size"** to the byte:

| model | runtime | computed `flash_bytes` | `idf.py size` "Total image size" | flashed `.bin` |
|---|---|---|---|---|
| mnist_cnn | mcugrad | 989967 | 989967 | 990080 |
| cifar_mobilenet | mcugrad | 1473239 | 1473239 | 1473360 |
| cifar_mobilenet_randinit | mcugrad | 858663 | 858663 | 858784 |
| mnist_cnn | tflm | 1079351 | 1079351 | 1079460 |

(mcugrad rows: the re-links after the int8 kernel optimisation, `results/MILESTONE_6.md`.)

The `.bin` is **109-121 bytes larger** (109 B on every row above before the kernel
optimisation, 113-121 B on the mcugrad re-links): the `esp_image` header, the per-segment
headers, checksum padding and the trailing SHA-256, which exist in the flashed file but in no
ELF section.
`flash_bytes` is the section sum (what `results/schema.md` asks for); the `.bin` size is
recorded in the `.idfsize` files because that is what `esptool` actually writes.

And `static_ram_bytes` equals what the board itself prints at run time — `main.c`'s
`bench_static_ram_bytes()` is `(_data_end-_data_start) + (_bss_end-_bss_start)`, and on
`mnist_cnn` both the ELF symbols and `.dram0.data + .dram0.bss + .noinit` give **29956**.
So the size-file cell and the UART cell cannot disagree.

### IRAM is real SRAM and is not in `static_ram_bytes`

`.iram0.vectors + .iram0.text + .iram0.data + .iram0.bss` is **55479 B** (mcugrad) /
**55563 B** (TFLM) of the ESP32-S3's unified 512 KiB SRAM that the heap can never hand out.
It is deliberately **not** in `static_ram_bytes`, because `results/schema.md` defines that
column as `.data + .bss` and the RP2040 rows have no analogue (there all code is XIP from
flash). Compare boards on `static_ram_bytes`; quote the IRAM figure separately.
