import csv
import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("CSER_ROOT", "/home/insuper/CSER-Net"))
OUT = ROOT / "outputs" / "final_review"
OUT.mkdir(parents=True, exist_ok=True)


def weighted_f1(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    total = len(y_true)
    score = 0.0
    for c in np.unique(y_true):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        score += f * np.sum(y_true == c) / total
    return float(score)


def _bin(x, edges):
    x = np.clip(np.asarray(x, float), -1.0, 1.0)
    out = np.zeros(len(x), dtype=int)
    for i in range(len(edges) - 1):
        out[(x > edges[i]) & (x <= edges[i + 1])] = i
    return out


def sims_class_arrays(y, p):
    e2 = [-1.01, 0.0, 1.01]
    e3 = [-1.01, -0.1, 0.1, 1.01]
    e5 = [-1.01, -0.7, -0.1, 0.1, 0.7, 1.01]
    yc = np.clip(np.asarray(y, float), -1, 1)
    pc = np.clip(np.asarray(p, float), -1, 1)
    return {
        "a2": (_bin(yc, e2), _bin(pc, e2)),
        "a3": (_bin(yc, e3), _bin(pc, e3)),
        "a5": (_bin(yc, e5), _bin(pc, e5)),
        "a2_zero_pos": ((yc >= 0).astype(int), (pc >= 0).astype(int)),
    }


def sims_metrics(y, p):
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), -1, 1)
    yc = np.clip(y, -1, 1)
    cls = sims_class_arrays(y, p)
    res = {"MAE": float(np.mean(np.abs(p - yc))),
           "Corr": float(np.corrcoef(p, yc)[0, 1])}
    for name, label in [("a2", "Acc2"), ("a3", "Acc3"), ("a5", "Acc5"),
                        ("a2_zero_pos", "Acc2_zero_positive")]:
        t, q = cls[name]
        res[label] = float(np.mean(t == q))
    t, q = cls["a2"]
    res["F1"] = weighted_f1(t, q)
    t, q = cls["a2_zero_pos"]
    res["F1_zero_positive"] = weighted_f1(t, q)
    return res


def rowwise_corr(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return (a * b).sum(1) / den


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def summarize_samples(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()),
            "ci95_low": float(np.percentile(x, 2.5)),
            "ci95_high": float(np.percentile(x, 97.5)),
            "prob_gt_0": float(np.mean(x > 0))}


def load_predictions(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    cols = rows[0].keys()
    seeds = sorted(int(c.split("_")[-1]) for c in cols if c.startswith("vision_seed_"))
    ids = [r["id"] for r in rows]
    y = np.array([float(r["label"]) for r in rows])
    base = np.array([float(r["base_prediction"]) for r in rows])
    vis = {s: np.array([float(r[f"vision_seed_{s}"]) for r in rows]) for s in seeds}
    return ids, y, base, vis


def load_torch(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def first_key(node, names):
    for n in names:
        if n in node:
            return node[n]
    raise KeyError(f"none of {names} in node keys {sorted(node.keys())}")


def node_key(sample, node):
    return (str(sample["id"]), int(node["start"]), int(node["end"]),
            str(node["type"]), str(node["surface"]))


def node_qvr(node):
    q = float(first_key(node, ["relevance_q", "q"]))
    v = float(first_key(node, ["valence_v", "v"]))
    r = float(first_key(node, ["reliability_r", "reliability", "r"]))
    return q, v, r


def save_json(obj, name):
    path = OUT / name
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED:", path)
    return path
