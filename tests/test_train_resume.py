"""bench/train.py --resume: replays from the best-val checkpoint without duplicate epoch rows."""
import csv
import importlib.util
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("train", os.path.join(ROOT, "bench", "train.py"))
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


def test_skip_augment_matches_augment_rng_draws():
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    train.augment(np.zeros((5, 8, 8, 3), np.uint8), a)
    train.skip_augment(b, 5)
    assert a.random() == b.random()


def test_resume_from_best_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "CURVES", str(tmp_path / "curves.csv"))
    # val_acc 0.5 then 0.4: the best-val checkpoint is epoch 1, so epoch 2 must be replayed.
    vals = iter([0.5, 0.4, 0.4])
    monkeypatch.setattr(train, "evaluate", lambda *a: next(vals))
    log, mcg = str(tmp_path / "r.jsonl"), str(tmp_path / "r.mcg")
    # lr=0 so the weights cannot drift; train_loss (batch-stat BN) must replay exactly.
    args = ["--dataset", "mnist", "--epochs", "2", "--limit-train", "128", "--lr", "0",
            "--run", "r", "--out", log, "--save", mcg]
    train.main(args)
    first = [r for r in map(json.loads, open(log)) if "epoch" in r]
    train.main(args + ["--resume"])

    rows = list(map(json.loads, open(log)))
    assert [r["epoch"] for r in rows if "epoch" in r] == [1, 2]
    resumed = [r["meta"] for r in rows if r.get("header")][-1]
    assert (resumed["resumed_at_epoch"], resumed["from_checkpoint_epoch"],
            resumed["last_logged_epoch"]) == (2, 1, 2)
    archived = list(map(json.loads, open(str(tmp_path / "r.interrupted.jsonl"))))
    assert [r["epoch"] for r in archived] == [2]
    assert rows[-1]["train_loss"] == first[1]["train_loss"] == archived[0]["train_loss"]
    with open(train.CURVES) as f:
        assert [int(r["epoch"]) for r in csv.DictReader(f)] == [1, 2]
