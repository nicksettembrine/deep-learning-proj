"""HW4 follow-up: three fixes for weaknesses found in the HW4 results.

Run from the project folder:  .venv/bin/python -m training.hw4_crossval

1. More than one split (cross-validation by person). HW4 used one split, so every test number
   came from the same 5 people. Here the 32 people are put into 8 folds of 4 (balanced by sex).
   Each fold is the test set once, the next fold is the validation set, and the other 24 people
   are the training set. Every person is tested exactly once.

2. Remove how the watch sits on the wrist. Within a window, the average of each axis is mostly
   gravity, which depends on the angle of the wrist. "Centered" models subtract each window's
   own average from each axis before scaling, so only the movement is left. "Magnitude" models
   follow Koffman et al. (2024) and use only the length of the (x, y, z) vector, which does not
   depend on how the watch is turned.

3. An "Other" class. HW2-HW4 trained only on the four activities, so the model had to call
   non-study time (standing around before and after the protocol) one of them. "+ Other"
   models add a fifth class trained on windows that are entirely non-study time.

Everything else (windows, scaling, loss, optimizer, early stopping, model sizes) is the same
as HW4. One training run per fold (seed 7400). Results go to hw4/crossval.json.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

import training.train as T
from training.data import WINDOW, TRAIN_STEP, load_wrist, fit_scaler, scale_and_flatten
from training.model import ActivityNet, TemporalConvNet, count_parameters
from training.train import PROJECT, find_raw_dir, train_network

OUT = PROJECT / "hw4"
CACHE = PROJECT / "training" / "cache" / "windows_other.npz"
ACTIVITY_CODES = [1, 2, 3, 4]          # walking, descending, ascending, driving
OTHER_CODE = 99                        # non-study time
N_FOLDS = 8
SEED = 7400
SETTINGS = dict(epochs=100, patience=15, lr=1e-3, batch=128, dropout=0.2, activation="relu",
                weight_decay=1e-4, seed=SEED)
GPU = "mps" if torch.backends.mps.is_available() else "cpu"

#  name,                      dilations,      input,      other
CONFIGS = [
    ("HW2 MLP",                 None,           False,    False),
    ("CNN, sees 0.25 s",        (1, 1, 1, 1),   False,    False),
    ("TCN, sees 0.91 s",        (1, 2, 4, 8),   False,    False),
    ("TCN, sees 1.81 s",        (2, 4, 8, 16),  False,    False),
    ("TCN 1.81 s, centered",    (2, 4, 8, 16),  True,     False),
    ("TCN 1.81 s, + Other",     (2, 4, 8, 16),  False,    True),
    ("TCN 1.81 s, centered + Other", (2, 4, 8, 16), True, True),
    ("TCN 1.81 s, magnitude",   (2, 4, 8, 16),  "magnitude", False),
]


def build_windows():
    """4-s windows (50% overlap) whose 400 labels are all one activity or all non-study time."""
    if CACHE.is_file():
        c = np.load(CACHE)
        return c["windows"], c["codes"], c["groups"]
    raw = find_raw_dir(PROJECT / "data" / "physionet")
    X, codes, groups = [], [], []
    for csv in sorted(raw.glob("*.csv")):
        xyz, labels = load_wrist(csv)
        starts = np.arange(0, len(xyz) - WINDOW + 1, TRAIN_STEP)
        lab = np.stack([labels[s:s + WINDOW] for s in starts])
        pure = (lab == lab[:, :1]).all(axis=1) & np.isin(lab[:, 0], ACTIVITY_CODES + [OTHER_CODE])
        X.append(np.stack([xyz[s:s + WINDOW] for s in starts[pure]]))
        codes.append(lab[pure, 0].astype(int))
        groups += [csv.stem] * int(pure.sum())
        print(f"  {csv.stem}: {pure.sum()} windows")
    X, codes, groups = np.concatenate(X), np.concatenate(codes), np.array(groups)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, windows=X, codes=codes, groups=groups)
    return X, codes, groups


def make_folds():
    """8 folds of 4 people, balanced by sex: shuffle each sex, then deal people out in turn."""
    demog = pd.read_csv(next(find_raw_dir(PROJECT / "data" / "physionet").parent.rglob("participant_demog.csv")))
    rng = np.random.default_rng(SEED)
    order = []
    for sex in ("female", "male"):
        ids = demog.loc[demog.gender == sex, "subj_id"].to_numpy()
        order += list(rng.permutation(ids))
    folds = [[] for _ in range(N_FOLDS)]
    for i, pid in enumerate(order):
        folds[i % N_FOLDS].append(pid)
    return folds


def center(windows):
    """Subtract each window's own average from each axis (removes gravity and wrist angle)."""
    return windows - windows.mean(axis=1, keepdims=True)


def score(model, X, codes):
    """Scores on activity windows (4 classes) and on non-study windows."""
    model.eval()
    with torch.no_grad():
        pred_idx = torch.cat([model(X[i:i + 2048]) for i in range(0, len(X), 2048)]).argmax(1).numpy()
    n_out = model.out.out_features if hasattr(model, "out") else model.net[-1].out_features
    out_codes = np.array(ACTIVITY_CODES + ([OTHER_CODE] if n_out == 5 else []))
    pred = out_codes[pred_idx]
    act = np.isin(codes, ACTIVITY_CODES)
    from sklearn.metrics import confusion_matrix, f1_score
    labels = ACTIVITY_CODES + [OTHER_CODE]
    ns = codes == OTHER_CODE
    return {
        "accuracy": float((pred[act] == codes[act]).mean()),
        "macro_f1": float(f1_score(codes[act], pred[act], labels=ACTIVITY_CODES, average="macro", zero_division=0)),
        "activity_called_other": float((pred[act] == OTHER_CODE).mean()),
        "nonstudy_windows": int(ns.sum()),
        "nonstudy_called_other": float((pred[ns] == OTHER_CODE).mean()) if ns.any() else None,
        "nonstudy_called_walking": float((pred[ns] == 1).mean()) if ns.any() else None,
        "nonstudy_called_driving": float((pred[ns] == 4).mean()) if ns.any() else None,
        "confusion": confusion_matrix(codes, pred, labels=labels).tolist(),
    }


def run_one(name, dilations, centered, other, windows, codes, groups, train_ids, val_ids, test_ids):
    keep_codes = ACTIVITY_CODES + ([OTHER_CODE] if other else [])
    out_codes = keep_codes
    n_classes = len(out_codes)
    if centered == "magnitude":   # Koffman et al. (2024): one value per sample, the length of (x, y, z)
        w = np.linalg.norm(windows, axis=2, keepdims=True)
    else:
        w = center(windows) if centered else windows
    in_channels = w.shape[-1]
    m = {k: np.isin(groups, ids) for k, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids))}
    fit = m["train"] & np.isin(codes, keep_codes)
    mean, std = fit_scaler(w[fit])
    data = {}
    for k in ("train", "val"):
        sel = m[k] & np.isin(codes, keep_codes)
        y = np.array([out_codes.index(c) for c in codes[sel]], dtype=np.int64)
        data[k] = (torch.from_numpy(scale_and_flatten(w[sel], mean, std)), torch.from_numpy(y))
    counts = np.bincount(data["train"][1].numpy(), minlength=n_classes)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (n_classes * counts), dtype=torch.float32))

    T.N_CLASSES = n_classes                        # evaluate() and early stopping use this
    args = argparse.Namespace(device="cpu" if dilations is None else GPU, **SETTINGS)
    if dilations is None:
        build = lambda: ActivityNet(1200, n_classes, [64, 64], SETTINGS["dropout"], "relu")
    else:
        build = lambda: TemporalConvNet(dilations, n_classes=n_classes, in_channels=in_channels)
    start = time.time()
    model, history, best_epoch = train_network([64, 64], data, loss_fn, args, on_epoch=lambda r: None, build=build)
    T.N_CLASSES = 4

    test_sel = m["test"] & np.isin(codes, ACTIVITY_CODES + [OTHER_CODE])
    Xt = torch.from_numpy(scale_and_flatten(w[test_sel], mean, std))
    result = score(model, Xt, codes[test_sel])
    i = history["epoch"].index(best_epoch)
    result.update({"train_acc": history["train_acc"][i], "val_acc": history["val_acc"][i],
                   "val_f1": history["val_f1"][i], "best_epoch": best_epoch,
                   "minutes": (time.time() - start) / 60, "parameters": count_parameters(model)})
    return result


def main():
    windows, codes, groups = build_windows()
    folds = make_folds()
    path = OUT / "crossval.json"
    runs = json.loads(path.read_text()) if path.is_file() else []
    done = {(r["model"], r["fold"]) for r in runs}
    for name, dilations, centered, other in CONFIGS:
        for f in range(N_FOLDS):
            if (name, f) in done:
                continue
            test_ids, val_ids = folds[f], folds[(f + 1) % N_FOLDS]
            train_ids = [p for g, fold in enumerate(folds) if g not in (f, (f + 1) % N_FOLDS) for p in fold]
            r = run_one(name, dilations, centered, other, windows, codes, groups, train_ids, val_ids, test_ids)
            r.update({"model": name, "fold": f, "test_people": test_ids})
            runs.append(r)
            OUT.mkdir(exist_ok=True)
            path.write_text(json.dumps(runs, indent=2) + "\n")
            print(f"{name:32s} fold {f}  test acc {r['accuracy']:.3f}  F1 {r['macro_f1']:.3f}  "
                  f"non-study->other {r['nonstudy_called_other']}  ({r['minutes']:.1f} min)", flush=True)
    print(summary(runs))


def summary(runs):
    lines = ["model | test acc | test macro-F1 | train-val gap | non-study called Other | activity called Other"]
    for name, *_ in CONFIGS:
        rs = [r for r in runs if r["model"] == name]
        if not rs:
            continue
        f = lambda k: f"{np.mean([r[k] for r in rs]):.3f} ± {np.std([r[k] for r in rs]):.3f}"
        gap = np.mean([r["train_acc"] - r["val_acc"] for r in rs])
        lines.append(f"{name} ({len(rs)} folds) | {f('accuracy')} | {f('macro_f1')} | {gap:.3f} | "
                     f"{f('nonstudy_called_other')} | {f('activity_called_other')}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
