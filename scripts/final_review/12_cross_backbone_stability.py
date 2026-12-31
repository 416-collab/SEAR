import json
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path("/home/insuper/CSER-Net")
COLLATED = ROOT / "outputs/final_review/b0_collated.json"
OUT = ROOT / "outputs/final_review/b0_cross_backbone_stability.json"
TABLE_OUT = ROOT / "outputs/final_review/paper_table_stability.md"

QTY = ["q", "v", "r", "S", "C"]
REL_ORDER = ["IRRELEVANT", "NEUTRAL", "SUPPORT", "CONTRADICT"]


def rankdata(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def pearson(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    return pearson(rankdata(a), rankdata(b))


def icc21(matrix):
    X = np.asarray(matrix, dtype=float)
    n, k = X.shape
    if n < 2 or k < 2:
        return float("nan")
    grand = X.mean()
    ss_tot = ((X - grand) ** 2).sum()
    ss_rows = k * ((X.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((X.mean(axis=0) - grand) ** 2).sum()
    ss_err = ss_tot - ss_rows - ss_cols
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))
    denom = ms_rows + (k - 1) * ms_err + k * (ms_cols - ms_err) / n
    if denom <= 0:
        return float("nan")
    return float((ms_rows - ms_err) / denom)


def fleiss_kappa(labels):
    L = np.asarray(labels)
    n, k = L.shape
    cats = np.unique(L)
    N = len(cats)
    if N < 2:
        return float("nan")
    P = np.zeros((n, N))
    for ci, c in enumerate(cats):
        P[:, ci] = (L == c).sum(axis=1) / k
    P_bar = (P ** 2).sum(axis=1).mean()
    P_e = ((P.mean(axis=0)) ** 2).sum()
    if abs(1 - P_e) < 1e-12:
        return float("nan")
    return float((P_bar - P_e) / (1 - P_e))


def bootstrap_kappa(labels, reps=2000, seed=42):
    rng = np.random.default_rng(seed)
    L = np.asarray(labels)
    n = L.shape[0]
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        k = fleiss_kappa(L[idx])
        if not np.isnan(k):
            vals.append(k)
    if not vals:
        return [float("nan")] * 3
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(np.mean(vals)), float(lo), float(hi)]


def main():
    data = json.loads(COLLATED.read_text())
    nodes = data["nodes"]
    backbones = sorted(nodes, key=int)

    common = None
    for bb in backbones:
        keys = set(nodes[bb].keys())
        common = keys if common is None else (common & keys)
    common = sorted(common)
    print("Backbones:", backbones)
    print("Common aligned test nodes:", len(common))

    # saturation per backbone
    saturation = {}
    for bb in backbones:
        v = np.array([abs(nodes[bb][k]["v"]) for k in common])
        q = np.array([nodes[bb][k]["q"] for k in common])
        saturation[bb] = {
            "frac_abs_v_gt_0.99": float((v > 0.99).mean()),
            "frac_q_gt_0.99": float((q > 0.99).mean()),
            "mean_abs_v": float(v.mean()),
        }

    # pairwise cross-backbone stats
    pairwise = {}
    for a, b in combinations(backbones, 2):
        entry = {}
        for qty in QTY:
            xa = [nodes[a][k][qty] for k in common]
            xb = [nodes[b][k][qty] for k in common]
            entry[qty] = {
                "spearman": spearman(xa, xb),
                "pearson": pearson(xa, xb),
                "mad": float(np.mean(np.abs(np.array(xa) - np.array(xb)))),
            }
        va = np.sign([nodes[a][k]["v"] for k in common])
        vb = np.sign([nodes[b][k]["v"] for k in common])
        entry["v_sign_agreement"] = float((va == vb).mean())
        la = [nodes[a][k]["relation"] for k in common]
        lb = [nodes[b][k]["relation"] for k in common]
        both = [(x, y) for x, y in zip(la, lb) if x and y]
        entry["relation_agreement"] = (
            float(np.mean([x == y for x, y in both])) if both else float("nan")
        )
        pairwise[f"{a}_vs_{b}"] = entry

    # matrix-level ICC(2,1) across backbones
    icc = {}
    for qty in QTY:
        M = np.array([[nodes[bb][k][qty] for bb in backbones]
                      for k in common])
        icc[qty] = icc21(M)

    # Fleiss kappa across backbones (majority relation per backbone)
    rel_idx = []
    rows = []
    for k in common:
        labels = [nodes[bb][k]["relation"] for bb in backbones]
        if any(x is None for x in labels):
            continue
        rows.append([REL_ORDER.index(x) for x in labels])
    if rows:
        L = np.array(rows)
        kappa = fleiss_kappa(L)
        k_mean, k_lo, k_hi = bootstrap_kappa(L)
        all_same = float((L == L[:, :1]).all(axis=1).mean())
        maj = np.apply_along_axis(
            lambda r: np.bincount(r, minlength=4).max() / len(backbones),
            axis=1, arr=L,
        )
    else:
        kappa = k_mean = k_lo = k_hi = all_same = float("nan")
        maj = np.array([])

    result = {
        "protocol": "cross_backbone_test_node_stability_independent_b0",
        "backbones": [int(b) for b in backbones],
        "n_common_nodes": len(common),
        "saturation": saturation,
        "pairwise": pairwise,
        "icc21_across_backbones": icc,
        "relation_fleiss_kappa": kappa,
        "relation_fleiss_kappa_bootstrap_mean": k_mean,
        "relation_fleiss_kappa_ci95": [k_lo, k_hi],
        "relation_all_backbones_same_fraction": all_same,
        "relation_majority_vote_fraction_mean": (
            float(maj.mean()) if len(maj) else float("nan")
        ),
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2)[:2000])
    print("OUTPUT:", OUT)

    # ---- markdown table for the paper ----
    lines = []
    lines.append("| Pair | q (Spearman) | v (Spearman) | r (Spearman) "
                 "| S (Spearman) | v sign agr. | relation agr. |")
    lines.append("|---|---|---|---|---|---|---|")
    for pair, e in pairwise.items():
        lines.append(
            "| %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |"
            % (pair, e["q"]["spearman"], e["v"]["spearman"],
               e["r"]["spearman"], e["S"]["spearman"],
               e["v_sign_agreement"], e["relation_agreement"])
        )
    lines.append("")
    lines.append("ICC(2,1) across %d backbones: q=%.3f v=%.3f r=%.3f "
                 "S=%.3f" % (len(backbones), icc["q"], icc["v"],
                             icc["r"], icc["S"]))
    lines.append("Fleiss kappa (relations) = %.3f, bootstrap 95%% CI "
                 "[%.3f, %.3f]" % (kappa, k_lo, k_hi))
    lines.append("All-backbone relation agreement = %.3f" % all_same)
    TABLE_OUT.write_text("\n".join(lines))
    print("TABLE:", TABLE_OUT)


if __name__ == "__main__":
    main()
