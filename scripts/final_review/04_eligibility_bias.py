import argparse
import numpy as np
import frv_common as C


def analyze(y, base, vis_mean, eligible):
    from scipy.stats import mannwhitneyu, ks_2samp
    out = {}
    for name, m in [("eligible", eligible), ("non_eligible", ~eligible)]:
        if m.sum() < 6:
            continue
        yy, bb, vv = y[m], base[m], vis_mean[m]
        out[name] = {"n": int(m.sum()), "mean_label": float(yy.mean()),
                     "mean_abs_label": float(np.abs(yy).mean()),
                     "frac_zero": float(np.mean(yy == 0)), "frac_pos": float(np.mean(yy > 0)),
                     "frac_neg": float(np.mean(yy < 0)),
                     "base": C.sims_metrics(yy, bb), "vision": C.sims_metrics(yy, vv)}
    if eligible.sum() and (~eligible).sum():
        e, n = eligible, ~eligible
        out["tests"] = {
            "mannwhitney_label_p": float(mannwhitneyu(y[e], y[n])[1]),
            "ks_label_p": float(ks_2samp(y[e], y[n])[1]),
            "mannwhitney_base_abs_err_p": float(mannwhitneyu(np.abs(base - y)[e], np.abs(base - y)[n])[1])}
    return out


def eligible_dicts(seeds):
    res = []
    for s in seeds:
        cache = C.load_torch(C.ROOT / f"outputs/chsims_semantic/qvr/seed_{s}.pt")
        samples = cache["splits"]["test"] if "splits" in cache else cache["test"]
        el = {}
        for smp in samples:
            st = []
            for nd in smp.get("metadata", smp.get("nodes", [])):
                try:
                    q, v, r = C.node_qvr(nd)
                    st.append(q * r)
                except KeyError:
                    pass
            el[str(smp["id"])] = len(st) >= 2 and max(st) != min(st)
        res.append(el)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=str(C.ROOT / "outputs/chsims_oof/frozen_vision_test/predictions.csv"))
    a = ap.parse_args()
    ids, y, base, vis = C.load_predictions(a.pred)
    vm = np.mean([vis[s] for s in vis], 0)
    seeds = (1, 42, 2026)
    res = {}
    for s, el in zip(seeds, eligible_dicts(seeds)):
        m = np.array([el.get(i, False) for i in ids])
        res[f"seed_{s}"] = analyze(y, base, vm, m)
        print("seed", s, "eligible", int(m.sum()), "/", len(m))
    C.save_json(res, "chsims_eligibility_bias.json")
    for s, r in res.items():
        for g in ("eligible", "non_eligible"):
            if g in r:
                print(s, g, r[g]["n"], "frac_zero %.3f" % r[g]["frac_zero"], "baseMAE %.4f" % r[g]["base"]["MAE"])
        print(s, r.get("tests"))


if __name__ == "__main__":
    main()
