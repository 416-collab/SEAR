import csv, sys
from pathlib import Path
import numpy as np

D = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/insuper/CSER-Net/outputs/final_review/chsims_deletion_controls")
rng = np.random.default_rng(0)


def span(r, k):
    return (r[k + "_start"], r[k + "_end"])


def report(label, rows, other):
    x = np.array([float(r["S_top_change"]) for r in rows])
    y = np.array([float(r[other + "_change"]) for r in rows])
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5:
        print(f"   {label}: n={len(x)} (too few)")
        return
    d = x - y
    bs = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
    print(f"   {label}: n={len(x)} ratio={x.mean() / max(y.mean(), 1e-12):.2f} diff={d.mean():.4f} "
          f"CI=[{np.percentile(bs, 2.5):.4f},{np.percentile(bs, 97.5):.4f}] top>other={np.mean(x > y):.3f}")


for seed in [1, 42, 2026]:
    rows = list(csv.DictReader(open(D / f"seed_{seed}_rows.csv", encoding="utf-8")))
    ge3 = [r for r in rows if int(r["n_nodes"]) >= 3]
    eq2 = [r for r in rows if int(r["n_nodes"]) == 2]
    print(f"seed {seed}: rows={len(rows)} nodes==2: {len(eq2)}  nodes>=3: {len(ge3)}")
    report("rand_all, only where rand != top", [r for r in rows if span(r, "rand_all") != span(r, "S_top")], "rand_all")
    report("rand_excl_top, nodes>=3", ge3, "rand_excl_top")
    report("rand_excl_top, nodes>=3, rand != bottom", [r for r in ge3 if r["rand_excl_top_is_bottom"] == "0"], "rand_excl_top")
    report("pos_first, only where first != top", [r for r in rows if span(r, "pos_first") != span(r, "S_top")], "pos_first")
    report("pos_last,  only where last  != top", [r for r in rows if span(r, "pos_last") != span(r, "S_top")], "pos_last")
    report("ctrl_len, nodes==2", eq2, "ctrl_len")
    report("ctrl_len, nodes>=3", ge3, "ctrl_len")
