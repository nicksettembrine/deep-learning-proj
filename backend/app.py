"""Local annotation API. SQLite stores user notes separately from research data."""
from contextlib import asynccontextmanager, contextmanager
from functools import lru_cache
from pathlib import Path
import json
import os
import sqlite3

from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend import trainer

PROJECT = Path(__file__).resolve().parents[1]
# A configurable file path allows tests to use a temporary database.
DB_PATH = Path(os.environ.get("ACCEL_DB", PROJECT / "backend/data/annotations.sqlite3"))
CATALOG_PATH = PROJECT / "public/data/recordings.json"


@contextmanager
def database():
    """Open one connection per operation; commit writes and always close it."""
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


@asynccontextmanager
async def lifespan(app):
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with database() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS annotations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recording_id TEXT NOT NULL,
            start_seconds REAL NOT NULL,
            end_seconds REAL NOT NULL CHECK(end_seconds > start_seconds),
            label TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
            updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
        )""")
        db.execute("CREATE INDEX IF NOT EXISTS recording_annotations ON annotations(recording_id)")
    yield


app = FastAPI(title="Accelerometry Activity Viewer API", lifespan=lifespan)


class AnnotationInput(BaseModel):
    # Store seconds, not chart hours, to preserve meaningful interval precision.
    model_config = ConfigDict(str_strip_whitespace=True, allow_inf_nan=False, extra="forbid")
    start_seconds: float
    end_seconds: float
    label: str = Field(min_length=1, max_length=100)
    note: str = Field(default="", max_length=2000)

    @model_validator(mode="after")
    def ordered_interval(self):
        if self.end_seconds <= self.start_seconds:
            raise ValueError("End time must be after start time.")
        return self


@lru_cache(maxsize=256)
def recording_bounds(recording_id):
    """Validate IDs against the catalog; sessions run from 0 to their duration in seconds."""
    catalog = json.loads(CATALOG_PATH.read_text())
    recording = next((r for r in catalog if r["id"] == recording_id), None)
    if recording is None:
        raise HTTPException(404, "Recording not found.")
    return 0.0, float(recording["duration_s"])


def validate_interval(recording_id, annotation):
    low, high = recording_bounds(recording_id)
    if annotation.start_seconds < low or annotation.end_seconds > high:
        raise HTTPException(422, "Annotation must stay within the recording's time range.")


@app.get("/api/recordings/{recording_id}/annotations")
def list_annotations(recording_id: str):
    recording_bounds(recording_id)
    with database() as db:
        return [dict(row) for row in db.execute(
            "SELECT * FROM annotations WHERE recording_id=? ORDER BY start_seconds, id",
            (recording_id,),
        )]


@app.post("/api/recordings/{recording_id}/annotations", status_code=201)
def create_annotation(recording_id: str, annotation: AnnotationInput):
    validate_interval(recording_id, annotation)
    with database() as db:
        cursor = db.execute(
            "INSERT INTO annotations(recording_id,start_seconds,end_seconds,label,note) VALUES(?,?,?,?,?)",
            (recording_id, annotation.start_seconds, annotation.end_seconds, annotation.label, annotation.note),
        )
        return dict(db.execute("SELECT * FROM annotations WHERE id=?", (cursor.lastrowid,)).fetchone())


@app.put("/api/recordings/{recording_id}/annotations/{annotation_id}")
def update_annotation(recording_id: str, annotation_id: int, annotation: AnnotationInput):
    validate_interval(recording_id, annotation)
    with database() as db:
        cursor = db.execute(
            """UPDATE annotations SET start_seconds=?, end_seconds=?, label=?, note=?,
            updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=? AND recording_id=?""",
            (annotation.start_seconds, annotation.end_seconds, annotation.label, annotation.note,
             annotation_id, recording_id),
        )
        if not cursor.rowcount:
            raise HTTPException(404, "Annotation not found for this recording.")
        return dict(db.execute("SELECT * FROM annotations WHERE id=?", (annotation_id,)).fetchone())


@app.delete("/api/recordings/{recording_id}/annotations/{annotation_id}", status_code=204)
def delete_annotation(recording_id: str, annotation_id: int):
    recording_bounds(recording_id)
    with database() as db:
        cursor = db.execute("DELETE FROM annotations WHERE id=? AND recording_id=?", (annotation_id, recording_id))
        if not cursor.rowcount:
            raise HTTPException(404, "Annotation not found for this recording.")


# ---------------------------------------------------------------------------
# HW2: neural-network predictions. Model files come from `python -m training.train`.
# ---------------------------------------------------------------------------
MODEL_DIR = PROJECT / "backend" / "model"
SAMPLES_DIR = PROJECT / "backend" / "samples"


@lru_cache(maxsize=1)
def model_bundle():
    """Load the trained MLP once; later requests reuse it."""
    path = MODEL_DIR / "mlp.pt"
    if not path.is_file():
        raise HTTPException(503, "No trained model found. Run: python -m training.train")
    from training.model import load_model   # imported lazily so annotation-only use needs no torch
    return load_model(path)


@app.get("/api/model")
def model_info():
    """Training history and metrics shown in the Model tab, plus per-person test scores."""
    path = MODEL_DIR / "metrics.json"
    if not path.is_file():
        raise HTTPException(503, "No trained model found. Run: python -m training.train")
    return {**json.loads(path.read_text()), "per_person": per_person_scores()}


@app.get("/api/hw3")
def hw3_results():
    """HW3 experiment runs (training/hw3_experiment.py), shown in the Model tab's HW3 section."""
    path = PROJECT / "hw3" / "results.json"
    if not path.is_file():
        raise HTTPException(404, "No HW3 results yet. Run: python -m training.hw3_experiment")
    return json.loads(path.read_text())


@app.get("/api/hw4")
def hw4_results():
    """HW4 model comparison runs (training/hw4_experiment.py), shown in the Model tab."""
    path = PROJECT / "hw4" / "results.json"
    if not path.is_file():
        raise HTTPException(404, "No HW4 results yet. Run: python -m training.hw4_experiment")
    return json.loads(path.read_text())


@app.get("/api/hw4/crossval")
def hw4_crossval():
    """8-fold cross-validation by person over all 32 participants (training/hw4_crossval.py)."""
    path = PROJECT / "hw4" / "crossval.json"
    if not path.is_file():
        raise HTTPException(404, "No cross-validation results yet. Run: python -m training.hw4_crossval")
    return json.loads(path.read_text())


@app.get("/api/hw4/examples")
def hw4_examples():
    """Test windows the TCN got right and wrong, for the Model tab (qualitative results)."""
    return dict(hw4_example_windows())


@lru_cache(maxsize=1)
def hw4_example_windows():
    """One typical correct window per activity and the four most common kinds of mistake.

    "Typical" means the window whose confidence is the median for that group, so the examples are
    neither the easiest nor the hardest cases. Only test participants are used.
    """
    import numpy as np
    import torch
    from training.data import CLASSES, CLASS_CODES, magnitude, scale_and_flatten
    from training.train import CACHE, SPLIT_PATH

    model, checkpoint = tcn_bundle()
    cached = np.load(CACHE)
    test = np.isin(cached["groups"], json.loads(SPLIT_PATH.read_text())["test"])
    windows, y, people = cached["windows"][test], cached["y"][test], cached["groups"][test]
    with torch.no_grad():
        inputs = magnitude(windows) if checkpoint.get("magnitude") else windows
        probs = torch.softmax(model(torch.from_numpy(scale_and_flatten(inputs, checkpoint["mean"], checkpoint["std"]))), 1).numpy()
    pred = probs.argmax(1)

    def typical(mask):
        idx = np.flatnonzero(mask)
        conf = probs[idx, pred[idx]]
        return int(idx[np.argsort(conf)[len(idx) // 2]])

    def describe(i):
        return {"person": str(people[i]), "true": CLASSES[CLASS_CODES[y[i]]], "pred": CLASSES[CLASS_CODES[pred[i]]],
                "probs": [round(float(v), 3) for v in probs[i]],
                # 50 Hz magnitude in g, 200 points, for a small plot of the 4-second window.
                "vm": np.round(np.linalg.norm(windows[i][::2], axis=1), 3).tolist()}

    right = [describe(typical((y == c) & (pred == c))) for c in range(len(CLASS_CODES))]
    pairs = [(t, q) for t in range(4) for q in range(4) if t != q]
    common = sorted(pairs, key=lambda tq: -np.sum((y == tq[0]) & (pred == tq[1])))[:4]
    wrong = [dict(describe(typical((y == t) & (pred == q))), count=int(np.sum((y == t) & (pred == q))))
             for t, q in common if np.any((y == t) & (pred == q))]
    return {"classes": [CLASSES[c] for c in CLASS_CODES], "right": right, "wrong": wrong, "model": checkpoint["name"]}


@lru_cache(maxsize=1)
def per_person_scores():
    """Agreement for each test participant in the viewer, computed exactly as the Data Viewer does."""
    catalog = json.loads(CATALOG_PATH.read_text())
    rows = []
    for recording in catalog:
        if recording.get("split") != "test":
            continue
        result = predict_recording(recording["id"], use_saved=True)
        rows.append({"id": recording["id"], "scored_windows": result["scored_windows"],
                     "correct": result["correct"], "accuracy": result["accuracy"]})
    return rows


MODELS = ("mlp", "tcn")   # HW2 MLP, HW4 dilated CNN (TCN)
CLASS_NAMES = {1: "Walking", 2: "Descending stairs", 3: "Ascending stairs", 4: "Driving", 99: "Other"}


def model_classes(used):
    """Activity codes the model outputs, and whether it expects magnitude windows.

    The HW2 MLP always outputs the four activities from x, y and z. The TCN checkpoint records
    its own codes and whether it was trained on the magnitude of (x, y, z)."""
    if used != "tcn":
        return [1, 2, 3, 4], False
    _, checkpoint = tcn_bundle()
    return list(checkpoint.get("class_codes", [1, 2, 3, 4])), bool(checkpoint.get("magnitude", False))


@lru_cache(maxsize=1)
def tcn_bundle():
    """Load the HW4 TCN once (written by training/hw4_experiment.py)."""
    path = MODEL_DIR / "tcn.pt"
    if not path.is_file():
        raise HTTPException(503, "No TCN found. Run: python -m training.hw4_experiment")
    import torch
    from training.model import TemporalConvNet
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = TemporalConvNet(checkpoint["dilations"], n_classes=len(checkpoint.get("class_codes", [1, 2, 3, 4])),
                            in_channels=checkpoint.get("in_channels", 3))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def pick_model(name, use_saved=False):
    """(model, mean, std, label) for "mlp" or "tcn". A Train-tab experiment replaces the MLP while in use."""
    if name not in MODELS:
        raise HTTPException(422, f"Unknown model {name!r}. Choose one of: {', '.join(MODELS)}.")
    if name == "tcn":
        model, checkpoint = tcn_bundle()
        return model, checkpoint["mean"], checkpoint["std"], "tcn"
    experiment = None if use_saved else trainer.active_experiment()
    if experiment:
        model, mean, std = experiment
        return model, mean, std, "experiment"
    model, checkpoint = model_bundle()
    return model, checkpoint["mean"], checkpoint["std"], "saved"


@app.post("/api/recordings/{recording_id}/predict")
def predict(recording_id: str, model: str = "tcn"):
    """Run model button for a test participant."""
    return predict_recording(recording_id, model_name=model)


def predict_recording(recording_id, use_saved=False, model_name="mlp"):
    """Predict every window of a stored test participant's wrist signal."""
    import numpy as np
    recording_bounds(recording_id)  # 404 for unknown recordings
    sample = SAMPLES_DIR / f"{recording_id}.npz"
    if not sample.is_file():
        raise HTTPException(404, "No wrist signal stored for this recording. Re-run scripts/preprocess.py.")
    data = np.load(sample)
    return predict_signal(data["xyz"], data["activity"], int(data["fs"]), model_name, use_saved)


def predict_signal(xyz, activity, fs, model_name="mlp", use_saved=False):
    """Classify every back-to-back (non-overlapping) 4-second window of a 100 Hz wrist signal.

    Uses the same window cutting and scaling as training (training/data.py), with the
    training-set mean and standard deviation stored with the model. activity may be None
    (an uploaded file without labels); then no agreement is computed.
    """
    import torch
    from training.data import CLASS_CODES, CLASSES, WINDOW, magnitude, make_windows, scale_and_flatten

    model, mean, std, used = pick_model(model_name, use_saved)
    codes, use_magnitude = model_classes(used)
    windows, _, starts = make_windows(xyz, step=WINDOW)              # step = 400: no overlap
    if use_magnitude:   # the model was trained on the length of (x, y, z) at each sample
        windows = magnitude(windows)
    inputs = scale_and_flatten(windows, mean, std)
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(inputs)), dim=1).numpy()   # logits -> probabilities

    results, correct, scored = [], 0, 0
    for start, p in zip(starts, probs):
        true = None
        if activity is not None:
            labels = activity[start:start + WINDOW]
            # A window has a single true class only if all its samples share one studied activity.
            true = int(labels[0]) if (labels == labels[0]).all() and labels[0] in CLASS_CODES else None
        pred = codes[int(p.argmax())]
        if true is not None:
            scored += 1
            correct += int(pred == true)
        results.append({"start": round(start / fs, 2), "end": round((start + WINDOW) / fs, 2),
                        "pred": pred, "true": true, "probs": [round(float(v), 4) for v in p]})
    return {"classes": [CLASS_NAMES[c] for c in codes], "class_codes": codes,
            "model": used, "windows": results, "scored_windows": scored, "correct": correct,
            "accuracy": round(correct / scored, 4) if scored else None}


# ---------------------------------------------------------------------------
# HW4: upload a wrist recording (CSV) and run a model on it.
# ---------------------------------------------------------------------------
MAX_UPLOAD_MB = 50
MAX_SAMPLES = 2 * 60 * 60 * 100      # 2 hours at 100 Hz


@app.post("/api/upload")
async def upload(request: Request, model: str = "tcn"):
    """Body: CSV text with x, y, z columns (or lw_x, lw_y, lw_z) in g at 100 Hz, and an optional
    activity column with the dataset's codes. Returns the signal for plotting plus predictions."""
    import io
    import numpy as np
    import pandas as pd

    body = await request.body()
    if len(body) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"The file is larger than {MAX_UPLOAD_MB} MB.")
    try:
        table = pd.read_csv(io.BytesIO(body))
    except Exception:
        raise HTTPException(422, "Could not read the file as a CSV table.")
    columns = {c.strip().lower(): c for c in table.columns}
    axes = next((names for names in (["x", "y", "z"], ["lw_x", "lw_y", "lw_z"]) if all(n in columns for n in names)), None)
    if axes is None:
        raise HTTPException(422, "The CSV needs columns named x, y and z (or lw_x, lw_y and lw_z).")
    xyz = table[[columns[n] for n in axes]].apply(pd.to_numeric, errors="coerce")
    if xyz.isna().any().any():
        raise HTTPException(422, "The x, y and z columns must contain only numbers (in g), with no blanks.")
    xyz = xyz.to_numpy(np.float32)
    if len(xyz) < 400:
        raise HTTPException(422, f"The recording has {len(xyz)} rows. It needs at least 400 (4 seconds at 100 Hz).")
    if len(xyz) > MAX_SAMPLES:
        raise HTTPException(422, "The recording is longer than 2 hours at 100 Hz.")
    if np.abs(xyz).max() > 16:
        raise HTTPException(422, "Some values are larger than 16 g. Check that the units are g, not m/s².")
    activity = None
    if "activity" in columns:
        activity = pd.to_numeric(table[columns["activity"]], errors="coerce").fillna(99).to_numpy(np.int16)

    result = predict_signal(xyz, activity, 100, model)
    # The signal for plotting, like the viewer's files: 25 Hz block means, in milli-g.
    n = len(xyz) // 4 * 4
    blocks = xyz[:n].reshape(-1, 4, 3).mean(axis=1)
    result["signal"] = {"fs": 25, "duration_s": len(xyz) / 100,
                        "vm": np.round(np.linalg.norm(blocks, axis=1) * 1000).astype(int).tolist(),
                        "xyz": {a: np.round(blocks[:, i] * 1000).astype(int).tolist() for i, a in enumerate("xyz")}}
    result["has_labels"] = activity is not None
    # True-label segments (seconds), drawn as the activity band when the file has labels.
    segments = []
    if activity is not None:
        names = {1: "Walking", 2: "Descending stairs", 3: "Ascending stairs", 4: "Driving", 77: "Clapping", 99: "Non-study"}
        change = np.flatnonzero(np.diff(activity)) + 1
        for a, b in zip(np.r_[0, change], np.r_[change, len(activity)]):
            code = int(activity[a]) if int(activity[a]) in names else 99
            segments.append({"start": a / 100, "end": b / 100, "code": code, "label": names[code]})
    result["segments"] = segments
    return result


# ---------------------------------------------------------------------------
# HW2 optional challenges: interactive training with a live training monitor.
# ---------------------------------------------------------------------------
class TrainSettings(BaseModel):
    """Settings the Train tab can change; everything else matches the saved model."""
    model_config = ConfigDict(extra="forbid")
    hidden_layers: int = Field(ge=0, le=3)          # 0 = logistic regression
    units: int = Field(ge=16, le=256)
    activation: Literal["relu", "tanh", "sigmoid"]
    learning_rate: float = Field(gt=0, le=0.1)
    epochs: int = Field(ge=1, le=200)
    dropout: float = Field(ge=0, le=0.8)


@app.get("/api/train")
def training_status():
    """Polled by the Train tab about twice a second for the live curve and final scores."""
    return trainer.snapshot()


@app.post("/api/train", status_code=202)
def start_training(settings: TrainSettings):
    if not trainer.CACHE_PATH.is_file():
        raise HTTPException(503, "Training data not found: training/cache/windows.npz. "
                                 "Download the dataset and run python -m training.train --rebuild.")
    if not trainer.start(settings.model_dump()):
        raise HTTPException(409, "A training run is already in progress.")
    return trainer.snapshot()


@app.post("/api/train/stop")
def stop_training():
    trainer.stop()
    return trainer.snapshot()


@app.post("/api/train/use")
def use_trained_model():
    """Make the finished experiment the model behind Run model."""
    if not trainer.use_experiment():
        raise HTTPException(409, "Finish a training run first.")
    return trainer.snapshot()


@app.post("/api/train/reset")
def reset_model():
    """Return Run model to the saved model in backend/model/."""
    trainer.reset()
    return trainer.snapshot()
