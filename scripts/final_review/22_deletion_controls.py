import csv, json, sys, zlib
from pathlib import Path
import numpy as np

ROOT = Path("/home/insuper/CSER-Net")
OUT = ROOT / "outputs/final_review/chsims_deletion_controls"
SEEDS = [1, 42, 2026]
NBOOT = 5000
PAIRS = [("S_top", "S_bottom"), ("S_top", "rand_all"), ("S_top", "rand_excl_top"),
         ("S_top", "ctrl_len"), ("q_top", "q_bottom"), ("eff_top", "eff_bottom"),
         ("r_top", "r_bottom"), ("len_top", "len_bottom"),
         ("S_top", "pos_first"), ("S_top", "pos_last")]


def argpick(nodes, fn):
    order = sorted(range(len(nodes)), key=lambda i: (fn(nodes[i]), int(nodes[i]["start"])))
    lo, hi = nodes[order[0]], nodes[order[-1]]
    if fn(hi) <= fn(lo) + 1e-12:
        return None, None
    return hi, lo


def ctrl_span(text, nodes, length, rng):
    n = len(text)
    occ = np.zeros(n, bool)
    for nd in nodes:
        occ[int(nd["start"]):int(nd["end"])] = True
    cands = [s for s in range(0, n - length + 1)
             if not occ[s:s + length].any() and text[s:s + length].strip()]
    if not cands:
        return None
    s = cands[int(rng.integers(len(cands)))]
    return (s, s + length)


def pick_all(nodes, text, top, bottom, rng):
    p = {"S_top": top, "S_bottom": bottom}
    p["rand_all"] = nodes[int(rng.integers(len(nodes)))]
    others = [n for n in nodes if n is not top]
    p["rand_excl_top"] = others[int(rng.integers(len(others)))]
    for tag, fn in [("q", lambda n: float(n["relevance_q"])),
                    ("eff", lambda n: float(n["robust_absolute_effect"])),
                    ("r", lambda n: float(n["reliability_r"])),
                    ("len", lambda n: int(n["end"]) - int(n["start"]))]:
        p[tag + "_top"], p[tag + "_bottom"] = argpick(nodes, fn)
    ordered = sorted(nodes, key=lambda n: int(n["start"]))
    p["pos_first"], p["pos_last"] = ordered[0], ordered[-1]
    sp = ctrl_span(text, nodes, int(top["end"]) - int(top["start"]), rng)
    p["ctrl_len"] = None if sp is None else {"start": sp[0], "end": sp[1]}
    return p


def summarize(rows, seed):
    out = {"seed": seed, "n_rows": len(rows), "mean_change": {}, "pairs": {}}
    names = sorted({k[:-7] for k in rows[0] if k.endswith("_change")})
    for nm in names:
        v = np.array([r[nm + "_change"] for r in rows], float)
        v = v[np.isfinite(v)]
        out["mean_change"][nm] = {"n": int(len(v)), "mean": float(v.mean()) if len(v) else None}
    rng = np.random.default_rng(seed)
    for a, b in PAIRS:
        x = np.array([r[a + "_change"] for r in rows], float)
        y = np.array([r[b + "_change"] for r in rows], float)
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 5:
            continue
        d = x[m] - y[m]
        bs = d[rng.integers(0, len(d), (NBOOT, len(d)))].mean(1)
        out["pairs"][a + "_vs_" + b] = {
            "n": int(m.sum()), "mean_a": float(x[m].mean()), "mean_b": float(y[m].mean()),
            "ratio": float(x[m].mean() / max(y[m].mean(), 1e-12)),
            "frac_a_gt_b": float(np.mean(x[m] > y[m])), "diff_mean": float(d.mean()),
            "diff_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    out["rand_all_is_bottom_fraction"] = float(np.mean([r["rand_all_is_bottom"] for r in rows]))
    out["rand_excl_top_is_bottom_fraction"] = float(np.mean([r["rand_excl_top_is_bottom"] for r in rows]))
    return out


def aggregate(per_seed):
    agg = {}
    keys = set.intersection(*[set(s["pairs"]) for s in per_seed.values()])
    for k in sorted(keys):
        agg[k] = {}
        for f in ["ratio", "frac_a_gt_b", "diff_mean"]:
            v = [s["pairs"][k][f] for s in per_seed.values()]
            agg[k][f] = {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
    return agg


def run_seed(E, seed, dataset, tok, base_model, rv, rm, device):
    torch = E.torch
    cache = torch.load(E.QVR_ROOT / f"seed_{seed}.pt", map_location="cpu", weights_only=False)
    cache_map = E.make_cache_map(cache)
    residual_model, ck = E.load_residual(seed, device)
    rows = []
    for index in range(len(dataset)):
        item = dataset[index]
        sid = str(item["id"])
        cached = cache_map[sid]
        nodes = cached["metadata"]
        if len(nodes) < 2:
            continue
        top, bottom = E.choose_top_bottom(nodes)
        if top is None:
            continue
        text = str(cached["model_text"])
        rng = np.random.default_rng([seed, zlib.crc32(sid.encode())])
        picks = pick_all(nodes, text, top, bottom, rng)
        stored = item["text_bert"].long()
        length = int(stored.shape[-1])
        spans = {}
        for nd in picks.values():
            if nd is not None:
                spans.setdefault((int(nd["start"]), int(nd["end"])), len(spans) + 1)
        variants = [stored] + [None] * len(spans)
        for (s, e), i in spans.items():
            variants[i] = E.encode_text(tok, E.delete_span(text, s, e), length)
        base_pred = E.predict_b0_variants(base_model, item, torch.stack(variants), device)
        final = E.final_predictions(residual_model, ck, base_pred, rv[index], rm[index], device)
        preds = final.detach().cpu().numpy().astype(float)
        diff = abs(preds[0] - float(cached["original_final_prediction"]))
        if diff > E.TOLERANCE:
            raise RuntimeError(f"reproduction failed seed={seed} id={sid} diff={diff}")
        row = {"id": sid, "label": float(cached["label"]), "original_prediction": float(preds[0]),
               "n_nodes": len(nodes)}
        for name, nd in picks.items():
            if nd is None:
                row[name + "_change"] = float("nan")
                row[name + "_start"] = row[name + "_end"] = -1
            else:
                s, e = int(nd["start"]), int(nd["end"])
                row[name + "_change"] = float(abs(preds[0] - preds[spans[(s, e)]]))
                row[name + "_start"], row[name + "_end"] = s, e
        row["rand_all_is_bottom"] = int(picks["rand_all"] is bottom)
        row["rand_excl_top_is_bottom"] = int(picks["rand_excl_top"] is bottom)
        rows.append(row)
        if len(rows) % 50 == 0:
            print(f"seed={seed} rows={len(rows)}", flush=True)
    return rows


def main():
    txt = (ROOT / "scripts/evaluate_chsims_deletion_faithfulness.py").read_text()
    if "__main__" not in txt:
        sys.exit("STOP: evaluate_chsims_deletion_faithfulness.py has no __main__ guard.")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate_chsims_deletion_faithfulness as E
    OUT.mkdir(parents=True, exist_ok=True)
    device = E.torch.device("cuda:0" if E.torch.cuda.is_available() else "cpu")
    tok = E.AutoTokenizer.from_pretrained(E.BERT_PATH, local_files_only=True, use_fast=True)
    dataset = E.MMSAPickleDataset(E.DATA_PATH, "test")
    rv, rm = E.vision_features(dataset)
    base_model, _ = E.load_base_model(dataset, device)
    per_seed = {}
    for seed in SEEDS:
        rows = run_seed(E, seed, dataset, tok, base_model, rv, rm, device)
        with open(OUT / f"seed_{seed}_rows.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        per_seed[str(seed)] = summarize(rows, seed)
        print(json.dumps(per_seed[str(seed)], indent=1))
    final = {"protocol": "deletion controls on the same eligible samples as the primary analysis",
             "note": "ctrl_len = random span of the same length as the top node, outside every candidate node",
             "per_seed": per_seed, "aggregate": aggregate(per_seed)}
    (OUT / "controls_summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps(final["aggregate"], indent=1))
    print("SAVED:", OUT / "controls_summary.json")


if __name__ == "__main__":
    main()
