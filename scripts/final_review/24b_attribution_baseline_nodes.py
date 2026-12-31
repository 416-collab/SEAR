import json, sys, zlib
from pathlib import Path
import numpy as np

ROOT = Path("/home/insuper/CSER-Net")
OUT = ROOT / "outputs/final_review/chsims_attribution_baseline"
SEEDS = [1, 42, 2026]
STEPS = 16
NBOOT = 5000
METHODS = ["S", "q", "eff", "r", "len", "ig_abs", "rand"]


def concordance(score, truth):
    s, t = np.asarray(score, float), np.asarray(truth, float)
    num, den = 0.0, 0
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            if abs(t[i] - t[j]) < 1e-9:
                continue
            den += 1
            if abs(s[i] - s[j]) < 1e-12:
                num += 0.5
            elif (s[i] - s[j]) * (t[i] - t[j]) > 0:
                num += 1.0
    return None if den == 0 else num / den


def top1_hit(score, truth):
    s, t = np.asarray(score, float), np.asarray(truth, float)
    if t.max() - t.min() < 1e-9:
        return None
    tops = np.where(s >= s.max() - 1e-12)[0]
    return float(int(np.argmax(t)) in tops) / len(tops)


def sample_metrics(scores, truth):
    out = {}
    for m, sc in scores.items():
        out[m] = (concordance(sc, truth), top1_hit(sc, truth))
    return out


def summarize(per_sample, dir_rows, seed):
    rng = np.random.default_rng(seed)
    res = {"seed": seed, "n_samples": len(per_sample), "methods": {}, "paired": {}}
    arr = {}
    for m in METHODS:
        c = np.array([p[m][0] if p[m][0] is not None else np.nan for p in per_sample], float)
        h = np.array([p[m][1] if p[m][1] is not None else np.nan for p in per_sample], float)
        arr[m] = (c, h)
        res["methods"][m] = {"concordance": float(np.nanmean(c)), "top1_hit": float(np.nanmean(h)),
                             "n_conc": int(np.isfinite(c).sum()), "n_top1": int(np.isfinite(h).sum())}
    for other in [m for m in METHODS if m != "S"]:
        for k, name in [(0, "concordance"), (1, "top1_hit")]:
            a, b = arr["S"][k], arr[other][k]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() < 5:
                continue
            d = a[ok] - b[ok]
            bs = d[rng.integers(0, len(d), (NBOOT, len(d)))].mean(1)
            res["paired"][f"S_minus_{other}_{name}"] = {
                "n": int(ok.sum()), "mean": float(d.mean()),
                "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    for key in ["ig_signed", "mu"]:
        d = [np.sign(r[key]) == np.sign(r["del"]) for r in dir_rows
             if abs(r["del"]) > 1e-8 and abs(r[key]) > 1e-8]
        res["direction_agreement_with_deletion_" + key] = {
            "n": len(d), "fraction": float(np.mean(d)) if d else None}
    return res


def aggregate(per_seed):
    agg = {}
    for m in METHODS:
        for f in ["concordance", "top1_hit"]:
            v = [s["methods"][m][f] for s in per_seed.values()]
            agg[f"{m}_{f}"] = {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))}
    for k in sorted(set.intersection(*[set(s["paired"]) for s in per_seed.values()])):
        v = [s["paired"][k]["mean"] for s in per_seed.values()]
        agg[k] = {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)),
                  "ci95_per_seed": [s["paired"][k]["ci95"] for s in per_seed.values()]}
    return agg


def ig_attribution(torch, model, item, stored, device, steps=STEPS):
    text = stored.unsqueeze(0).repeat(steps, 1, 1).to(device)
    audio = item["audio"].unsqueeze(0).repeat(steps, 1, 1).to(device)
    vision = item["vision"].unsqueeze(0).repeat(steps, 1, 1).to(device)
    al = torch.full((steps,), int(item["audio_length"]), dtype=torch.long, device=device)
    vl = torch.full((steps,), int(item["vision_length"]), dtype=torch.long, device=device)
    alphas = torch.arange(1, steps + 1, dtype=torch.float32, device=device) / steps
    cap = {}

    def hook(m, i, o):
        cap["orig"] = o.detach()
        scaled = (o.detach() * alphas.view(-1, 1, 1)).requires_grad_(True)
        cap["scaled"] = scaled
        return scaled

    h = model.bert.embeddings.word_embeddings.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            pred = model(text, audio, vision, al, vl)
            grads = torch.autograd.grad(pred.sum(), cap["scaled"])[0]
    finally:
        h.remove()
    attr = (cap["orig"][0] * grads.mean(0)).sum(-1)
    return attr.detach().cpu().numpy()


def node_ig(attr, node):
    idx = [int(i) for i in node["token_indices"] if 0 <= int(i) < len(attr)]
    return float(attr[idx].sum()) if idx else 0.0


def run_seed(E, seed, dataset, tok, base_model, rv, rm, device, ig_cache):
    torch = E.torch
    cache = torch.load(E.QVR_ROOT / f"seed_{seed}.pt", map_location="cpu", weights_only=False)
    cache_map = E.make_cache_map(cache)
    residual_model, ck = E.load_residual(seed, device)
    per_sample, dir_rows = [], []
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
        stored = item["text_bert"].long()
        length = int(stored.shape[-1])
        spans = {}
        for nd in nodes:
            spans.setdefault((int(nd["start"]), int(nd["end"])), len(spans) + 1)
        variants = [stored] + [None] * len(spans)
        for (s, e), i in spans.items():
            variants[i] = E.encode_text(tok, E.delete_span(text, s, e), length)
        base_pred = E.predict_b0_variants(base_model, item, torch.stack(variants), device)
        final = E.final_predictions(residual_model, ck, base_pred, rv[index], rm[index], device)
        preds = final.detach().cpu().numpy().astype(float)
        if abs(preds[0] - float(cached["original_final_prediction"])) > E.TOLERANCE:
            raise RuntimeError(f"reproduction failed seed={seed} id={sid}")
        eff = [preds[0] - preds[spans[(int(n["start"]), int(n["end"]))]] for n in nodes]
        truth = [abs(x) for x in eff]
        if sid not in ig_cache:
            ig_cache[sid] = ig_attribution(torch, base_model, item, stored, device)
        attr = ig_cache[sid]
        ig_s = [node_ig(attr, n) for n in nodes]
        rng = np.random.default_rng([seed, zlib.crc32(sid.encode())])
        scores = {"S": [float(n["evidence_strength"]) for n in nodes],
                  "q": [float(n["relevance_q"]) for n in nodes],
                  "eff": [float(n["robust_absolute_effect"]) for n in nodes],
                  "r": [float(n["reliability_r"]) for n in nodes],
                  "len": [int(n["end"]) - int(n["start"]) for n in nodes],
                  "ig_abs": [abs(x) for x in ig_s],
                  "rand": list(rng.random(len(nodes)))}
        per_sample.append(sample_metrics(scores, truth))
        for n, e_, g in zip(nodes, eff, ig_s):
            dir_rows.append({"seed": seed, "id": sid, "del": float(e_), "ig_signed": g, "mu": float(n["robust_effect"]), "q": float(n["relevance_q"]), "r": float(n["reliability_r"]), "S": float(n["evidence_strength"])})
        if len(per_sample) % 50 == 0:
            print(f"seed={seed} samples={len(per_sample)}", flush=True)
    import csv as _csv
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"nodes_seed_{seed}.csv", "w", newline="", encoding="utf-8") as _f:
        _w = _csv.DictWriter(_f, fieldnames=list(dir_rows[0].keys()))
        _w.writeheader()
        _w.writerows(dir_rows)
    return summarize(per_sample, dir_rows, seed)


def main():
    txt = (ROOT / "scripts/evaluate_chsims_deletion_faithfulness.py").read_text()
    if "__main__" not in txt:
        sys.exit("STOP: no __main__ guard in evaluate_chsims_deletion_faithfulness.py")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate_chsims_deletion_faithfulness as E
    OUT.mkdir(parents=True, exist_ok=True)
    device = E.torch.device("cuda:0" if E.torch.cuda.is_available() else "cpu")
    tok = E.AutoTokenizer.from_pretrained(E.BERT_PATH, local_files_only=True, use_fast=True)
    dataset = E.MMSAPickleDataset(E.DATA_PATH, "test")
    rv, rm = E.vision_features(dataset)
    base_model, _ = E.load_base_model(dataset, device)
    ig_cache, per_seed = {}, {}
    for seed in SEEDS:
        per_seed[str(seed)] = run_seed(E, seed, dataset, tok, base_model, rv, rm, device, ig_cache)
        print(json.dumps(per_seed[str(seed)], indent=1))
    final = {"protocol": "which node ranking best predicts physical-deletion influence (pairwise concordance, top-1 hit)",
             "truth": "absolute change of the final prediction after deleting each node span",
             "ig_target": "integrated gradients (16 steps, zero word-embedding baseline) on the B0 output",
             "per_seed": per_seed, "aggregate": aggregate(per_seed)}
    (OUT / "attribution_baseline_summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps(final["aggregate"], indent=1))
    print("SAVED:", OUT / "attribution_baseline_summary.json")


if __name__ == "__main__":
    main()
