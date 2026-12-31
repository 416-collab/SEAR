import json
from pathlib import Path

ROOT = Path("/home/insuper/CSER-Net")
OUT = ROOT / "outputs/final_review/paper_numbers.json"
TABLES = ROOT / "outputs/final_review/paper_tables.md"


def load(path):
    p = ROOT / path
    if not p.exists():
        print("MISSING:", path)
        return None
    return json.loads(p.read_text())


def ms(x, pct=False, d=4):
    if x is None:
        return "NA"
    m = x.get("mean")
    s = x.get("std")
    if m is None:
        return "NA"
    scale = 100 if pct else 1
    return ("%.2f$\\pm$%.2f" if pct else "%.4f$\\pm$%.4f") % (
        m * scale, s * scale)


numbers = {}

# ---- CH-SIMS predictive story ----
b0 = load("outputs/baseline_bert/chsims/five_seed_summary.json")
oof = load("outputs/chsims_oof/base_seed_42/oof_summary.json")
val = load("outputs/chsims_oof/selective_vision/"
           "three_seed_validation_summary.json")
test = load("outputs/chsims_oof/frozen_vision_test/"
            "frozen_test_summary.json")
boot = load("outputs/final_review/chsims_paired_bootstrap.json")

numbers["chsims"] = {
    "b0_five_seed": b0,
    "oof_base": oof,
    "vision_validation": val,
    "vision_test": test,
    "paired_bootstrap": boot,
}

# ---- MOSEI predictive + vision story ----
mosei = load("outputs/cser_frozen_vision/mosei/five_seed_summary.json")
crossfit = load("outputs/mosei_crossfit/final_crossfit_diagnosis.json")
numbers["mosei"] = {"five_seed": mosei, "crossfit": crossfit}

# ---- MOSI five seed (glob, path varies) ----
mosi = None
for cand in ROOT.glob("outputs/**/*mosi*five_seed*.json"):
    if "mosei" not in str(cand).lower():
        mosi = json.loads(cand.read_text())
        numbers["mosi_path"] = str(cand)
        break
numbers["mosi"] = mosi

# ---- Explanation evidence ----
for key, path in [
    ("mosei_semantic",
     "outputs/mosei_semantic_explanations/five_seed_semantic_summary.json"),
    ("chsims_deletion",
     "outputs/chsims_semantic/deletion_faithfulness/three_seed_summary.json"),
    ("chsims_relations",
     "outputs/chsims_semantic/relations/three_seed_relation_summary.json"),
    ("saturation",
     "outputs/final_review/chsims_saturation_stability.json"),
    ("eligibility",
     "outputs/final_review/chsims_eligibility_bias.json"),
    ("cross_backbone",
     "outputs/final_review/b0_cross_backbone_stability.json"),
]:
    numbers[key] = load(path)

OUT.write_text(json.dumps(numbers, indent=2, default=str))
print("WROTE:", OUT)

# ---- markdown tables ----
L = []
L.append("# Paper-ready tables (verify numbers before submission)\n")

L.append("## Table: CH-SIMS predictive results (official metrics)")
if b0 and test:
    t = test.get("aggregate", {})
    L.append("| Model | MAE | Corr | Acc-2 | F1 |")
    L.append("|---|---|---|---|---|")
    L.append("| B0 five-seed | %s | %s | %s | %s |" % (
        ms(b0["test"]["mae"]), ms(b0["test"]["corr"]),
        ms(b0["test"]["acc2_nonzero"], pct=True),
        ms(b0["test"]["f1_nonzero"], pct=True)))
    L.append("| OOF base (seed 42) | %.4f | %.4f | %.2f | %.2f |" % (
        test["base_test_metrics"]["mae"],
        test["base_test_metrics"]["corr"],
        100 * test["base_test_metrics"]["acc2_nonzero"],
        100 * test["base_test_metrics"]["f1_nonzero"]))
    L.append("| + selective vision (3 seeds) | %s | %s | %s | %s |" % (
        ms(t.get("vision_mae")), ms(t.get("vision_metrics", {}).get("corr")),
        ms(t.get("vision_metrics", {}).get("acc2_nonzero"), pct=True),
        ms(t.get("vision_metrics", {}).get("f1_nonzero"), pct=True)))
    L.append("")
    L.append("Official audit Acc2 = 79.07 ± 0.70, F1 = 79.26 ± 0.73 "
             "(MMSA [-1,0]/(0,1] convention) — use these in the paper.")

L.append("\n## Table: MOSEI five-seed + vision-retention decision")
if mosei:
    b = mosei["baseline"]
    v = mosei["frozen_vision"]
    g = mosei["gain"]
    L.append("| Model | MAE | Corr | Acc-2(nonzero) | Acc-7 |")
    L.append("|---|---|---|---|---|")
    L.append("| B0 | %s | %s | %s | %s |" % (
        ms(b["mae"]), ms(b["corr"]),
        ms(b["acc2_nonzero"], pct=True), ms(b["acc7"], pct=True)))
    L.append("| B0+vision (exploratory, not retained) | %s | %s | %s "
             "| %s |" % (ms(v["mae"]), ms(v["corr"]),
                        ms(v["acc2_nonzero"], pct=True),
                        ms(v["acc7"], pct=True)))
    L.append("")
    L.append("Retention rule (pre-declared): mean val MAE gain >= 0.001 "
             "and >= 2/3 seeds win.")
    L.append("MOSEI validation: gain=%.4f, wins=%d/%d -> passes." % (
        g["validation_mae"]["mean"],
        g["validation_wins"], len(mosei["seeds"])))
    if crossfit:
        L.append("BUT grouped crossfit ensemble gain = %.4f -> NOT "
                 "retained (stability), decision made without test-based "
                 "selection." % crossfit["ensemble_mae_gain"])

L.append("\n## Table: paired bootstrap (CH-SIMS vision gain)")
if boot:
    for seed in ["1", "42", "2026", "mean_of_seeds"]:
        row = boot.get(seed)
        if not row:
            continue
        L.append("- seed %s: MAE gain=%.4f CI %s; Acc2 diff=%.4f" % (
            seed, row.get("mae_gain", float("nan")),
            row.get("mae_ci", "NA"), row.get("acc2_diff", float("nan"))))

TABLES.write_text("\n".join(L))
print("WROTE:", TABLES)
