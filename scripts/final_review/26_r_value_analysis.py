import csv, sys
from pathlib import Path
import numpy as np

D = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/insuper/CSER-Net/outputs/final_review/chsims_attribution_baseline")
SEEDS = [1, 42, 2026]
rows = {s: list(csv.DictReader(open(D / f"nodes_seed_{s}.csv", encoding="utf-8"))) for s in SEEDS}

for key in ["r", "q", "S"]:
    print(f"== by {key} tercile (low/mid/high), averaged over 3 seeds")
    agg = {0: [], 1: [], 2: []}
    for s in SEEDS:
        R = rows[s]
        v = np.array([float(r[key]) for r in R])
        t = np.digitize(v, np.quantile(v, [1 / 3, 2 / 3]))
        dl = np.array([float(r["del"]) for r in R])
        mu = np.array([float(r["mu"]) for r in R])
        ig = np.array([float(r["ig_signed"]) for r in R])
        for g in range(3):
            m1 = (t == g) & (np.abs(dl) > 1e-8) & (np.abs(mu) > 1e-8)
            m2 = (t == g) & (np.abs(dl) > 1e-8) & (np.abs(ig) > 1e-8)
            agg[g].append((m1.sum(), np.mean(np.sign(mu[m1]) == np.sign(dl[m1])),
                           np.mean(np.sign(ig[m2]) == np.sign(dl[m2])), np.mean(np.abs(dl[t == g]))))
    for g, name in enumerate(["low ", "mid ", "high"]):
        a = np.array(agg[g])
        print(f"  {name} n/seed={a[:, 0].mean():.0f}  dir_agree(mu,deletion)={a[:, 1].mean():.3f}  "
              f"dir_agree(IG,deletion)={a[:, 2].mean():.3f}  mean|deletion change|={a[:, 3].mean():.3f}")
