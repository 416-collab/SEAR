import csv, sys
from pathlib import Path
import numpy as np

D = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/insuper/CSER-Net/outputs/final_review/chsims_attribution_baseline")
SEEDS = [1, 42, 2026]
res = {}
for s in SEEDS:
    R = list(csv.DictReader(open(D / f"nodes_seed_{s}.csv", encoding="utf-8")))
    q = np.array([float(r["q"]) for r in R])
    r_ = np.array([float(r["r"]) for r in R])
    dl = np.array([float(r["del"]) for r in R])
    mu = np.array([float(r["mu"]) for r in R])
    qt = np.digitize(q, np.quantile(q, [1 / 3, 2 / 3]))
    rhi = r_ >= np.median(r_)
    for g in range(3):
        for hi in (False, True):
            m = (qt == g) & (rhi == hi) & (np.abs(dl) > 1e-8) & (np.abs(mu) > 1e-8)
            res.setdefault((g, hi), []).append((m.sum(), np.mean(np.sign(mu[m]) == np.sign(dl[m])) if m.sum() else np.nan))
print("direction agreement(mu, deletion) inside each q tercile, split by r (below/above median); mean over 3 seeds")
for g, name in enumerate(["q low ", "q mid ", "q high"]):
    lo = np.array(res[(g, False)])
    hi = np.array(res[(g, True)])
    print(f"  {name}: r_low n={lo[:, 0].mean():.0f} agree={np.nanmean(lo[:, 1]):.3f} | r_high n={hi[:, 0].mean():.0f} agree={np.nanmean(hi[:, 1]):.3f}")
