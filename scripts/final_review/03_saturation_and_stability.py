import argparse, itertools
import numpy as np
import frv_common as C


def fleiss_kappa(M):
    M = np.asarray(M)
    n, k = M.shape
    cats = np.unique(M)
    counts = np.stack([(M == c).sum(1) for c in cats], 1)
    pj = counts.sum(0) / (n * k)
    Pi = ((counts ** 2).sum(1) - k) / (k * (k - 1))
    Pe = (pj ** 2).sum()
    Pb = Pi.mean()
    return float((Pb - Pe) / (1 - Pe)) if Pe < 1 else 1.0


def icc21(X):
    X = np.asarray(X, float)
    n, k = X.shape
    gm = X.mean()
    rm = X.mean(1)
    cm = X.mean(0)
    msr = k * ((rm - gm) ** 2).sum() / (n - 1)
    msc = n * ((cm - gm) ** 2).sum() / (k - 1)
    sse = ((X - rm[:, None] - cm[None] + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def analyze(per_seed):
    from scipy.stats import spearmanr
    seeds = sorted(per_seed)
    keys = sorted(set.intersection(*[set(per_seed[s]) for s in seeds]))
    arr = np.array([[per_seed[s][k] for s in seeds] for k in keys])
    q, v, r = arr[..., 0], arr[..., 1], arr[..., 2]
    S = q * r
    Cc = q * r * v
    res = {"seeds": seeds, "n_common_nodes": len(keys), "saturation": {}, "stability": {}}
    for i, s in enumerate(seeds):
        res["saturation"][str(s)] = {
            "frac_|v|>0.99": float(np.mean(np.abs(v[:, i]) > .99)),
            "frac_q>0.99": float(np.mean(q[:, i] > .99)),
            "frac_r>0.99": float(np.mean(r[:, i] > .99)),
            "mean_|v|": float(np.mean(np.abs(v[:, i])))}
    unsat = (np.abs(v) < .99).all(1) & (q < .99).all(1)
    res["n_unsaturated_all_seeds"] = int(unsat.sum())
    pairs = list(itertools.combinations(range(len(seeds)), 2))
    for name, M in [("q", q), ("v", v), ("r", r), ("S", S), ("C", Cc)]:
        pe = [np.corrcoef(M[:, i], M[:, j])[0, 1] for i, j in pairs]
        sp = [spearmanr(M[:, i], M[:, j])[0] for i, j in pairs]
        d = {"pearson_mean": float(np.mean(pe)), "spearman_mean": float(np.mean(sp)),
             "icc21": icc21(M),
             "mad_mean": float(np.mean([np.abs(M[:, i] - M[:, j]).mean() for i, j in pairs]))}
        if unsat.sum() > 5:
            d["pearson_mean_unsaturated"] = float(np.mean([np.corrcoef(M[unsat, i], M[unsat, j])[0, 1] for i, j in pairs]))
        res["stability"][name] = d
    sg = np.sign(v)
    sg[sg == 0] = 1
    res["sign_v"] = {"all_seed_agreement": float(np.mean(np.all(sg == sg[:, :1], 1))),
                     "fleiss_kappa": fleiss_kappa(sg.astype(int))}
    return res


def load_seed(seed, split="test"):
    cache = C.load_torch(C.ROOT / f"outputs/chsims_semantic/qvr/seed_{seed}.pt")
    samples = cache["splits"][split] if "splits" in cache else cache[split]
    d = {}
    for smp in samples:
        for nd in smp.get("metadata", smp.get("nodes", [])):
            try:
                d[C.node_key(smp, nd)] = C.node_qvr(nd)
            except KeyError:
                continue
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 42, 2026])
    a = ap.parse_args()
    res = analyze({s: load_seed(s) for s in a.seeds})
    C.save_json(res, "chsims_saturation_stability.json")
    print(res["saturation"])
    print(res["stability"])
    print(res["sign_v"])


if __name__ == "__main__":
    main()
