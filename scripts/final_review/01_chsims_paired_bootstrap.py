import argparse
import numpy as np
import frv_common as C


def run(ids, y, base, vis, B=10000, seed=0):
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    yc = np.clip(y, -1, 1)

    def per_sample(p):
        p = np.clip(p, -1, 1)
        cls = C.sims_class_arrays(y, p)
        return {"MAE": np.abs(p - yc),
                "Acc2": (cls["a2"][0] == cls["a2"][1]).astype(float),
                "Acc2_zero_positive": (cls["a2_zero_pos"][0] == cls["a2_zero_pos"][1]).astype(float)}

    def boot(p):
        ps = per_sample(p)
        out = {k: v[idx].mean(1) for k, v in ps.items()}
        pc = np.clip(p, -1, 1)
        out["Corr"] = C.rowwise_corr(pc[idx], yc[idx])
        return out

    bb = boot(base)
    res = {"n": n, "base": C.sims_metrics(y, base), "seeds": {}}
    allv = np.mean([vis[s] for s in vis], axis=0)
    for name, p in list(vis.items()) + [("mean_of_seeds", allv)]:
        bv = boot(p)
        d = {}
        for k in ["MAE", "Corr", "Acc2", "Acc2_zero_positive"]:
            delta = bv[k] - bb[k]
            if k == "MAE":
                delta = -delta
            d[f"delta_{k}"] = C.summarize_samples(delta)
        cb = C.sims_class_arrays(y, base)
        cv = C.sims_class_arrays(y, p)
        for key in ["a2", "a2_zero_pos"]:
            okb = cb[key][0] == cb[key][1]
            okv = cv[key][0] == cv[key][1]
            b_ = int(np.sum(okb & ~okv))
            c_ = int(np.sum(~okb & okv))
            d[f"mcnemar_{key}"] = {"base_only_correct": b_, "vision_only_correct": c_,
                                   "p_exact": C.exact_mcnemar(b_, c_)}
        res["seeds"][str(name)] = {"metrics": C.sims_metrics(y, p), **d}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=str(C.ROOT / "outputs/chsims_oof/frozen_vision_test/predictions.csv"))
    ap.add_argument("--B", type=int, default=10000)
    a = ap.parse_args()
    ids, y, base, vis = C.load_predictions(a.pred)
    r = run(ids, y, base, vis, a.B)
    C.save_json(r, "chsims_paired_bootstrap.json")
    print("BASE", r["base"])
    for s, v in r["seeds"].items():
        print(s, "MAE-gain %.4f CI[%.4f,%.4f]" % (v["delta_MAE"]["mean"], v["delta_MAE"]["ci95_low"], v["delta_MAE"]["ci95_high"]),
              "Acc2 d=%.4f" % v["delta_Acc2"]["mean"], "McNemar p=%.3f" % v["mcnemar_a2"]["p_exact"])


if __name__ == "__main__":
    main()
