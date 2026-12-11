"""HW4: does the network need to see a whole stride to tell the activities apart?

Run from the project folder:  .venv/bin/python -m training.hw4_experiment

Walking and stair steps take about 0.5 s (2 steps per second, measured from the data), so a
full stride (left + right step) is about 1 s. This trains the HW2 MLP and three 1D CNNs that
are identical (same layers, same 29,060 weights) except for the dilation, which sets how much
time each one sees:

  HW2 MLP                  the baseline from Homework 2
  CNN, sees 0.25 s         dilations 1, 1, 1, 1   (half a step)
  TCN, sees 0.91 s         dilations 1, 2, 4, 8   (about one stride)
  TCN, sees 1.81 s         dilations 2, 4, 8, 16  (about two strides)
  TCN 1.81 s, magnitude    the same TCN given one value per sample, the length of (x, y, z)

Each is trained 3 times (seeds 7400-7402) with the same data, split, loss, optimizer and early
stopping as HW2. The CNNs train on the Mac GPU when one is available. Results go to hw4/.
The magnitude TCN was added after 8-fold cross-validation over all 32 people
(training/hw4_crossval.py) showed it was the best version, so its seed-7400 weights are saved
to backend/model/tcn.pt for the app.

To train only some versions and keep the other saved runs, name them, for example:
  .venv/bin/python -m training.hw4_experiment --models "TCN 1.81 s, magnitude"
"""

import argparse
import json
import time

import numpy as np
import torch

from training.model import TemporalConvNet, count_parameters
from training.train import CLASS_CODES, PROJECT, evaluate, prepare_data, train_network

OUT = PROJECT / "hw4"
SEEDS = [7400, 7401, 7402]
SETTINGS = dict(epochs=100, patience=15, lr=1e-3, batch=128, dropout=0.2, activation="relu", weight_decay=1e-4)
MODELS = [  # name, dilations (None = the HW2 MLP), magnitude input
    ("HW2 MLP", None, False),
    ("CNN, sees 0.25 s", (1, 1, 1, 1), False),
    ("TCN, sees 0.91 s", (1, 2, 4, 8), False),
    ("TCN, sees 1.81 s", (2, 4, 8, 16), False),
    ("TCN 1.81 s, magnitude", (2, 4, 8, 16), True),
]
APP_MODEL = "TCN 1.81 s, magnitude"   # chosen by cross-validation, not by the test set
GPU = "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=[name for name, _, _ in MODELS])
    chosen = parser.parse_args().models
    results = OUT / "results.json"
    runs = [r for r in json.loads(results.read_text()) if r["model"] not in chosen] if results.is_file() else []
    for name, dilations, use_magnitude in MODELS:
        if name not in chosen:
            continue
        prepared = prepare_data(use_magnitude=use_magnitude)
        data, loss_fn = prepared["data"], prepared["loss_fn"]
        in_channels = 1 if use_magnitude else 3
        for seed in SEEDS:
            print(f"\n{name}, seed {seed}")
            args = argparse.Namespace(seed=seed, device="cpu" if dilations is None else GPU, **SETTINGS)
            build = None if dilations is None else (lambda d=dilations: TemporalConvNet(d, in_channels=in_channels))
            start = time.time()
            model, history, best_epoch = train_network([64, 64], data, loss_fn, args,
                                                       on_epoch=lambda row: None, build=build)
            minutes = (time.time() - start) / 60
            scores = {split: evaluate(model, *data[split], loss_fn) for split in ("train", "val", "test")}
            runs.append({
                "model": name, "seed": seed, "best_epoch": best_epoch, "epochs_run": history["epoch"][-1],
                "minutes": minutes, "parameters": count_parameters(model),
                "train_acc": scores["train"]["accuracy"], "val_acc": scores["val"]["accuracy"],
                "val_f1": scores["val"]["macro_f1"], "test_acc": scores["test"]["accuracy"],
                "test_macro_f1": scores["test"]["macro_f1"], "test_confusion": scores["test"]["confusion"],
                "history": history,
            })
            r = runs[-1]
            print(f"  best epoch {best_epoch}  train {r['train_acc']:.3f}  val {r['val_acc']:.3f}  "
                  f"test {r['test_acc']:.3f}  test F1 {r['test_macro_f1']:.3f}  ({minutes:.1f} min)")
            if name == APP_MODEL and seed == SEEDS[0]:
                torch.save({"state_dict": model.state_dict(), "dilations": list(dilations), "name": name,
                            "in_channels": in_channels, "magnitude": use_magnitude,
                            "mean": prepared["mean"], "std": prepared["std"], "class_codes": CLASS_CODES},
                           PROJECT / "backend" / "model" / "tcn.pt")
                print("  saved to backend/model/tcn.pt for the app")
            OUT.mkdir(exist_ok=True)
            order = [n for n, _, _ in MODELS]
            runs.sort(key=lambda r: (order.index(r["model"]), r["seed"]))
            results.write_text(json.dumps(runs, indent=2) + "\n")   # saved as it goes
    print(summary(runs))


def summary(runs):
    lines = ["model | test acc | test macro-F1 | train-val gap | val macro-F1 | minutes"]
    for name, _, _ in MODELS:
        rs = [r for r in runs if r["model"] == name]
        f = lambda key: f"{np.mean([r[key] for r in rs]):.3f} ± {np.std([r[key] for r in rs]):.3f}"
        gap = [r["train_acc"] - r["val_acc"] for r in rs]
        lines.append(f"{name} | {f('test_acc')} | {f('test_macro_f1')} | {np.mean(gap):.3f} | {f('val_f1')} | "
                     f"{np.mean([r['minutes'] for r in rs]):.1f}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
