import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path("/home/insuper/CSER-Net")


def corr(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)

    if np.std(y) < 1e-12 or np.std(p) < 1e-12:
        return 0.0

    return float(np.corrcoef(y, p)[0, 1])


def mean_std(values):
    x = np.asarray(values, float)

    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1))
        if len(x) > 1 else 0.0,
    }


def standard_metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)

    nz = y != 0

    yt_nz = (y[nz] > 0).astype(int)
    yp_nz = (p[nz] > 0).astype(int)

    yt_h0 = (y >= 0).astype(int)
    yp_h0 = (p >= 0).astype(int)

    return {
        "MAE": float(np.mean(np.abs(y - p))),
        "Corr": corr(y, p),
        "Acc2_nonzero": float(
            accuracy_score(yt_nz, yp_nz)
        ),
        "F1_nonzero": float(
            f1_score(
                yt_nz,
                yp_nz,
                average="weighted",
                zero_division=0,
            )
        ),
        "Acc2_has0": float(
            accuracy_score(yt_h0, yp_h0)
        ),
        "F1_has0": float(
            f1_score(
                yt_h0,
                yp_h0,
                average="weighted",
                zero_division=0,
            )
        ),
    }


def sims_metrics(y, p):
    y = np.clip(np.asarray(y, float), -1, 1)
    p = np.clip(np.asarray(p, float), -1, 1)

    yt = (y > 0).astype(int)
    yp = (p > 0).astype(int)

    bins3 = np.array(
        [-1.01, -0.1, 0.1, 1.01]
    )

    bins5 = np.array(
        [-1.01, -0.7, -0.1, 0.1, 0.7, 1.01]
    )

    y3 = np.digitize(y, bins3, right=True)
    p3 = np.digitize(p, bins3, right=True)

    y5 = np.digitize(y, bins5, right=True)
    p5 = np.digitize(p, bins5, right=True)

    return {
        "MAE": float(np.mean(np.abs(y - p))),
        "Corr": corr(y, p),
        "Acc2": float(accuracy_score(yt, yp)),
        "F1": float(
            f1_score(
                yt,
                yp,
                average="weighted",
                zero_division=0,
            )
        ),
        "Acc3": float(accuracy_score(y3, p3)),
        "Acc5": float(accuracy_score(y5, p5)),
    }


def aggregate_metrics(rows):
    keys = rows[0].keys()

    return {
        k: mean_std([r[k] for r in rows])
        for k in keys
    }


def load_json(path):
    p = ROOT / path

    if not p.exists():
        return None

    return json.loads(
        p.read_text(encoding="utf-8")
    )


def sha256(path):
    p = ROOT / path

    if not p.exists():
        return None

    h = hashlib.sha256()

    with open(p, "rb") as f:
        while True:
            b = f.read(1024 * 1024)

            if not b:
                break

            h.update(b)

    return h.hexdigest()
