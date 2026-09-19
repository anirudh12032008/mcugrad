#!/usr/bin/env python3
"""Turn a saved UART log from firmware/ into one CSV row.

    python3 firmware/parse_uart.py rp2040_lenet.log [--model NAME --quant Q]

Emits header + row:
    board,model,quant,n,acc,cycles_median,us_median,arena,static_ram,flash,stack
Model/quant come from the log (MODEL_NAME/MODEL_QUANT in model.h) unless overridden.
"""
import argparse
import re
import sys

COLS = [("board", "board"), ("model", "model"), ("quant", "quant"), ("n", "n_images"),
        ("acc", "accuracy"), ("cycles_median", "cycles_median"), ("us_median", "us_median"),
        ("arena", "arena_bytes"), ("static_ram", "static_ram_bytes"),
        ("flash", "flash_bytes"), ("stack", "stack_high_water_bytes")]
LINE = re.compile(r"MCUGRAD_RESULT\s+(\w+)=(\S+)")


def parse(text: str) -> dict[str, str]:
    kv = dict(LINE.findall(text))   # last run in the log wins
    if "MCUGRAD_DONE" not in text:
        sys.exit("error: no MCUGRAD_DONE in log (run incomplete or truncated)")
    return kv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--model")
    ap.add_argument("--quant")
    ap.add_argument("--no-header", action="store_true")
    a = ap.parse_args()
    with open(a.log, errors="replace") as f:
        kv = parse(f.read())
    if a.model:
        kv["model"] = a.model
    if a.quant:
        kv["quant"] = a.quant
    missing = [k for _, k in COLS if k not in kv]
    if missing:
        sys.exit(f"error: log missing keys: {missing}")
    if not a.no_header:
        print(",".join(c for c, _ in COLS))
    print(",".join(kv[k] for _, k in COLS))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        sample = ("MCUGRAD_RESULT board=host\nMCUGRAD_RESULT model=stub\nMCUGRAD_RESULT quant=none\n"
                  "MCUGRAD_RESULT n_images=4\nMCUGRAD_RESULT accuracy=1.0000\nMCUGRAD_RESULT cycles_median=7\n"
                  "MCUGRAD_RESULT us_median=1\nMCUGRAD_RESULT arena_bytes=64\nMCUGRAD_RESULT static_ram_bytes=0\n"
                  "MCUGRAD_RESULT flash_bytes=SEE_IDF_SIZE\nMCUGRAD_RESULT stack_high_water_bytes=3996\nMCUGRAD_DONE\n")
        kv = parse(sample)
        assert kv["accuracy"] == "1.0000" and kv["flash_bytes"] == "SEE_IDF_SIZE", kv
        print("ok")
    else:
        main()
