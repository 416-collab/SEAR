import json, itertools
from pathlib import Path
import numpy as np

ROOT = Path("/home/insuper/CSER-Net")
OUTD = ROOT / "outputs/final_review"
SEEDS = [1, 12, 42, 111, 2026]
GROUPS = {"A_best_epoch2": [1, 12, 42], "B_trained": [111, 2026]}
THRESH = [0.0, 0.01, 0.03, 0.05]


def fleiss(M):
    M = np.asarray(M)
    n, k = M.shape
    cats = np.unique(M)
    c = np.stack([(M == x).sum(1) for x in cats], 1)
    pj = c.sum(0) / (n * k)
    Pi = ((c ** 2).sum(1) - k) / (k * (k - 1))
    Pe = (pj ** 2).sum()
    return float((Pi.mean() - Pe) / (1 - Pe)) if Pe < 1 else 1.0


def pair_stats(mu, i, j):
    s = np.sign(mu[:, i]) == np.sign(mu[:, j])
    return float(s.mean()), float(np.corrcoef(mu[:, i], mu[:, j])[0, 1])


def analyze(mu):
    idx = {s: k for k, s in enumerate(SEEDS)}
    res = {"n_nodes": int(mu.shape[0]),
           "median_abs_mu_by_seed": {str(s): float(np.median(np.abs(mu[:, idx[s]]))) for s in SEEDS},
           "by_threshold": {}}
    for t in THRESH:
        m = np.abs(mu).mean(1) >= t
        x = mu[m]
        if len(x) < 20:
            continue
        sg = np.sign(x)
        sg[sg == 0] = 1
        wa = [pair_stats(x, idx[a], idx[b]) for a, b in itertools.combinations(GROUPS["A_best_epoch2"], 2)]
        wb = [pair_stats(x, idx[a], idx[b]) for a, b in itertools.combinations(GROUPS["B_trained"], 2)]
        bt = [pair_stats(x, idx[a], idx[b]) for a in GROUPS["A_best_epoch2"] for b in GROUPS["B_trained"]]
        res["by_threshold"][str(t)] = {
            "n_nodes": int(m.sum()),
            "all_five_same_sign": float(np.mean(np.all(sg == sg[:, :1], 1))),
            "fleiss_kappa_all5": fleiss(sg.astype(int)),
            "fleiss_kappa_groupA": fleiss(sg[:, [idx[s] for s in GROUPS["A_best_epoch2"]]].astype(int)),
            "sign_agree_within_A": float(np.mean([a for a, _ in wa])),
            "sign_agree_within_B": float(np.mean([a for a, _ in wb])),
            "sign_agree_between_A_B": float(np.mean([a for a, _ in bt])),
            "pearson_within_A": float(np.mean([c for _, c in wa])),
            "pearson_within_B": float(np.mean([c for _, c in wb])),
            "pearson_between_A_B": float(np.mean([c for _, c in bt]))}
    return res


def main():
    mu = np.load(OUTD / "b0_mu_matrix.npy")
    assert mu.shape[1] == len(SEEDS), mu.shape
    res = analyze(mu)
    (OUTD / "chsims_b0_groupwise_agreement.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
