import json
import csv
import pickle
import hashlib
import joblib
import numpy as np

from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesRegressor

OUT = Path(__file__).resolve().parent
DATA = Path.home() / "CSER_DATA/processed/CHSIMS/unaligned_39.pkl"

SEED = 42

print("===== FEATURE QUALITY AUDIT =====", flush=True)

with DATA.open("rb") as f:
    raw = pickle.load(f)

data = {s: raw[s] for s in ["train", "valid"]}
del raw

assert len(data["train"]["id"]) == 1368
assert len(data["valid"]["id"]) == 456

assert not (
    set(map(str, data["train"]["id"]))
    & set(map(str, data["valid"]["id"]))
)

def prepare(d, modality):

    x = np.asarray(d[modality], dtype=np.float32)

    lengths = np.asarray(
        d[modality + "_lengths"],
        dtype=np.int64
    ).reshape(-1)

    assert x.ndim == 3
    assert len(lengths) == len(x)
    assert np.isfinite(x).all()

    features = []
    frames = []
    zero_frames = 0
    total_frames = 0
    nonzero_padding = 0
    padding_frames = 0

    for seq, length in zip(x, lengths):

        length = int(np.clip(length, 1, len(seq)))
        valid = seq[:length]
        padding = seq[length:]

        zero_frames += int(
            np.all(valid == 0, axis=1).sum()
        )

        total_frames += len(valid)

        nonzero_padding += int(
            np.any(padding != 0, axis=1).sum()
        )

        padding_frames += len(padding)

        frames.append(valid)

        motion = (
            np.abs(np.diff(valid, axis=0)).mean(axis=0)
            if len(valid) > 1
            else np.zeros(valid.shape[-1])
        )

        features.append(np.concatenate([
            valid.mean(axis=0),
            valid.std(axis=0),
            valid.min(axis=0),
            valid.max(axis=0),
            motion
        ]))

    frames = np.concatenate(frames, axis=0)

    sd = frames.std(axis=0)

    audit = {
        "shape": list(x.shape),
        "length_min": int(lengths.min()),
        "length_max": int(lengths.max()),
        "length_median": float(np.median(lengths)),
        "zero_length_count": int((lengths <= 0).sum()),
        "length_above_capacity": int(
            (lengths > x.shape[1]).sum()
        ),
        "constant_feature_dimensions": int(
            (sd < 1e-8).sum()
        ),
        "feature_std_min": float(sd.min()),
        "feature_std_max": float(sd.max()),
        "feature_std_median": float(np.median(sd)),
        "zero_frame_fraction": (
            zero_frames / total_frames
        ),
        "padding_frames": padding_frames,
        "nonzero_padding_frames": nonzero_padding
    }

    features = np.asarray(features, dtype=np.float64)

    assert np.isfinite(features).all()

    return features, audit

def metrics(y, p):

    p = np.clip(p, -1, 1)

    return {
        "mae": float(np.abs(y-p).mean()),
        "corr": float(np.corrcoef(y, p)[0, 1])
                if np.std(p) > 0 and np.std(y) > 0
                else None,
        "acc2": float(np.mean((y > 0) == (p > 0)))
    }

results = {}
audit = {}

for modality, label_key in [
    ("audio", "regression_labels_A"),
    ("vision", "regression_labels_V")
]:

    print(f"\n===== {modality.upper()} =====")

    xt, at = prepare(data["train"], modality)
    xv, av = prepare(data["valid"], modality)

    audit[modality] = {"train": at, "valid": av}

    print(json.dumps(audit[modality], indent=2))

    yt = np.asarray(
        data["train"][label_key]
    ).reshape(-1)

    yv = np.asarray(
        data["valid"][label_key]
    ).reshape(-1)

    yo = np.asarray(
        data["valid"]["regression_labels"]
    ).reshape(-1)

    baseline = float(
        np.abs(yv - np.median(yt)).mean()
    )

    results[modality] = {
        "native_median_baseline_mae": baseline
    }

    models = {
        "ridge": make_pipeline(
            StandardScaler(),
            Ridge(alpha=10.0)
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=200,
            min_samples_leaf=5,
            max_features=0.7,
            random_state=SEED,
            n_jobs=4
        )
    }

    for name, model in models.items():

        print(
            f"TRAINING {modality}_{name}",
            flush=True
        )

        model.fit(xt, yt)

        p = np.clip(model.predict(xv), -1, 1)

        assert np.isfinite(p).all()

        result = {
            "native_validation": metrics(yv, p),
            "overall_validation": metrics(yo, p),
            "native_median_baseline_mae": baseline,
            "native_mae_gain": float(
                baseline - np.abs(yv-p).mean()
            )
        }

        results[modality][name] = result

        joblib.dump(
            model,
            OUT / f"{modality}_{name}.joblib"
        )

        with (
            OUT / f"{modality}_{name}_predictions.csv"
        ).open("x", newline="") as f:

            w = csv.writer(f)

            w.writerow([
                "id", "native_label",
                "overall_label", "prediction"
            ])

            w.writerows(zip(
                data["valid"]["id"], yv, yo, p
            ))

        print(json.dumps(result, indent=2))

(OUT / "feature_audit.json").write_text(
    json.dumps(audit, indent=2)
)

(OUT / "feature_probe_results.json").write_text(
    json.dumps(results, indent=2)
)

(OUT / "manifest.json").write_text(
    json.dumps({
        "dataset": str(DATA),
        "seed": SEED,
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "features": [
            "mean", "std", "min",
            "max", "mean_absolute_frame_difference"
        ],
        "training": True,
        "test_evaluated": False
    }, indent=2)
)

print("\n===== FINAL FEATURE PROBE RESULTS =====")
print(json.dumps(results, indent=2))
print("SAVED:", OUT)
print("NO TEST-BASED MODEL SELECTION")
