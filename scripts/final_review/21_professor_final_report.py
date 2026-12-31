import json
from pathlib import Path


ROOT = Path("/home/insuper/CSER-Net")

OUT = (
    ROOT
    / "outputs/final_review/"
      "Professor_Final_Review_Report.md"
)


def load(path):
    p = ROOT / path

    if not p.exists():
        return None

    return json.loads(
        p.read_text()
    )


raw = load(
    "outputs/final_review/"
    "chsims_raw_effect_stability.json"
)

relations = load(
    "outputs/final_review/"
    "chsims_verified_relation_agreement.json"
)

eligibility = load(
    "outputs/final_review/"
    "chsims_eligibility_bias.json"
)

types = load(
    "outputs/final_review/"
    "chsims_faithfulness_by_type_per_seed.json"
)

backbone = load(
    "outputs/final_review/"
    "chsims_five_b0_attribution_robustness.json"
)

ensemble = load(
    "outputs/final_review/"
    "ensemble_fair_audit.json"
)

mosei_vision = load(
    "outputs/mosei_crossfit/"
    "final_crossfit_diagnosis.json"
)


lines = []

lines.append(
    "# Final Research Review and Resolution Report"
)

lines.append("")
lines.append(
    "## Purpose"
)

lines.append(
    "This report records the final methodological "
    "checks performed before manuscript revision. "
    "No additional architecture was selected using "
    "test-set performance."
)

lines.append("")
lines.append(
    "## 1. Predictive Performance"
)

lines.append("")
lines.append(
    "| Dataset | Main single-model result | "
    "Fixed uniform ensemble | Decision |"
)

lines.append(
    "|---|---:|---:|---|"
)

lines.append(
    "| CMU-MOSI | MAE 0.7155 ± 0.0108 | "
    "MAE 0.6946 | Exploratory ensemble only |"
)

lines.append(
    "| CMU-MOSEI | MAE 0.5327 ± 0.0039 | "
    "MAE 0.5146 | Report as fixed ensemble analysis |"
)

lines.append(
    "| CH-SIMS | MAE 0.4087 ± 0.0026 | "
    "MAE 0.4058 | Do not promote ensemble |"
)

if ensemble:
    mosi = ensemble["mosi"]
    mosei = ensemble["mosei"]

    lines.append("")
    lines.append(
        "For MOSI, validation selected seed 42. "
        f"The ensemble MAE improvement was "
        f"{mosi['ensemble_vs_validation_selected_seed']['reference_minus_ensemble_mae_gain']:.4f}, "
        "but its bootstrap interval included zero; "
        "therefore this result is treated as exploratory."
    )

    lines.append("")
    lines.append(
        "For MOSEI, validation selected seed 111. "
        f"The fixed ensemble improved MAE by "
        f"{mosei['ensemble_vs_validation_selected_seed']['reference_minus_ensemble_mae_gain']:.4f}; "
        "the paired bootstrap interval remained above zero. "
        "No ensemble weights were fitted."
    )


lines.append("")
lines.append(
    "## 2. Saturation and Raw-Effect Stability"
)

if raw:
    mu = raw["metrics"]["mu"]
    a = raw["metrics"]["a"]

    lines.append(
        f"Raw signed perturbation effects showed "
        f"mean Pearson {mu['pearson_mean']:.4f}, "
        f"Spearman {mu['spearman_mean']:.4f}, "
        f"and ICC {mu['icc_2_1']:.4f} across "
        "the three frozen-final-predictor residual seeds."
    )

    lines.append("")
    lines.append(
        f"Raw absolute effects showed mean Pearson "
        f"{a['pearson_mean']:.4f}, "
        f"Spearman {a['spearman_mean']:.4f}, "
        f"and ICC {a['icc_2_1']:.4f}."
    )

    sign = raw[
        "raw_effect_sign_agreement"
    ]

    lines.append("")
    lines.append(
        f"Among {sign['eligible_nonzero_nodes']} "
        f"non-zero evidence nodes, "
        f"{100 * sign['all_three_same_sign']:.2f}% "
        "had the same raw-effect direction across "
        "all three residual seeds."
    )

    lines.append("")
    lines.append(
        "Therefore, the previously observed q/v "
        "stability cannot be attributed only to "
        "bounded-transformation saturation."
    )


lines.append("")
lines.append(
    "## 3. Independent-Backbone Robustness"
)

if backbone:
    mu = backbone["metrics"]["mu"]
    a = backbone["metrics"]["a"]
    r = backbone["metrics"]["r"]
    s = backbone["metrics"]["S"]
    c = backbone["metrics"]["C"]

    sign = backbone[
        "raw_effect_all_five_sign_agreement"
    ]

    lines.append(
        "An auxiliary analysis used five independently "
        "trained CH-SIMS B0 checkpoints with the same "
        "frozen semantic candidates and perturbations."
    )

    lines.append("")
    lines.append(
        f"Raw signed effects retained moderate "
        f"cross-backbone reproducibility "
        f"(Pearson={mu['pearson_mean']:.4f}, "
        f"Spearman={mu['spearman_mean']:.4f}, "
        f"ICC={mu['icc_2_1']:.4f})."
    )

    lines.append("")
    lines.append(
        f"Raw absolute effects had ICC="
        f"{a['icc_2_1']:.4f}. "
        f"Reliability was less stable "
        f"(ICC={r['icc_2_1']:.4f}), "
        f"as was reliability-weighted strength "
        f"(ICC={s['icc_2_1']:.4f}). "
        f"Signed contribution retained moderate "
        f"agreement (ICC={c['icc_2_1']:.4f})."
    )

    lines.append("")
    lines.append(
        f"All-five raw-effect sign agreement was "
        f"{100 * sign['fraction']:.2f}%."
    )

    lines.append("")
    lines.append(
        "**Conclusion:** the manuscript must not claim "
        "backbone-invariant explanations. The primary "
        "stability claim is restricted to the frozen "
        "final predictor; the five-B0 analysis is "
        "reported as an auxiliary robustness limitation."
    )


lines.append("")
lines.append(
    "## 4. Categorical Relation Agreement"
)

if relations:
    lines.append(
        f"Across 727 CH-SIMS test evidence nodes, "
        f"exact three-seed relation agreement was "
        f"{100 * relations['exact_all_three_agreement']:.2f}%, "
        f"majority agreement was "
        f"{100 * relations['majority_at_least_two_of_three']:.2f}%, "
        f"mean pairwise agreement was "
        f"{100 * relations['mean_pairwise_agreement']:.2f}%, "
        f"and Fleiss' kappa was "
        f"{relations['fleiss_kappa']:.4f}."
    )

    neutral = (
        relations["distributions"]["42"]
        ["NEUTRAL"]["fraction"]
    )

    lines.append("")
    lines.append(
        f"The NEUTRAL relation represented only "
        f"{100 * neutral:.2f}% of nodes. "
        "No class-specific conclusion will be made "
        "for this rare category."
    )


lines.append("")
lines.append(
    "## 5. Deletion Faithfulness by Semantic Type"
)

if types:
    content = (
        types["aggregate_across_seeds"]
        ["content"]
    )

    appraisal = (
        types["aggregate_across_seeds"]
        ["appraisal"]
    )

    lines.append(
        "For content evidence, the mean top/bottom "
        f"deletion ratio was "
        f"{content['top_bottom_ratio']['mean']:.3f} ± "
        f"{content['top_bottom_ratio']['std']:.3f}, "
        "with top-ranked evidence producing a larger "
        f"prediction change in "
        f"{100 * content['fraction_top_gt_bottom']['mean']:.2f}% "
        "of same-type eligible pairs."
    )

    lines.append("")
    lines.append(
        "For appraisal evidence, the corresponding "
        f"ratio was "
        f"{appraisal['top_bottom_ratio']['mean']:.3f} ± "
        f"{appraisal['top_bottom_ratio']['std']:.3f}, "
        "with top > bottom in "
        f"{100 * appraisal['fraction_top_gt_bottom']['mean']:.2f}% "
        "of same-type eligible pairs."
    )

    lines.append("")
    lines.append(
        "The appraisal-only subset was small "
        "(12–13 same-type pairs per seed), so its "
        "apparently stronger effect is descriptive "
        "rather than a formal superiority claim."
    )


lines.append("")
lines.append(
    "## 6. Deletion Eligibility"
)

if eligibility:
    lines.append(
        "CH-SIMS deletion faithfulness is evaluated "
        "only on samples containing at least two "
        "distinct evidence nodes with unequal strength "
        "(approximately 203–205 of 457 test samples "
        "per seed)."
    )

    lines.append("")
    lines.append(
        "Eligible and non-eligible samples differed "
        "in label distribution, while their baseline "
        "absolute-error distributions did not show "
        "evidence of a systematic difference. "
        "Therefore deletion faithfulness is explicitly "
        "reported as an eligible-subset analysis, not "
        "a full-test-set estimate."
    )


lines.append("")
lines.append(
    "## 7. MOSEI Visual Residual"
)

lines.append(
    "The exploratory MOSEI visual residual passed "
    "the initial seed-level validation rule "
    "(mean validation MAE gain approximately 0.0025; "
    "4/5 seeds improved). However, the later "
    "cross-fitted ensemble diagnostic was unstable. "
    "Therefore B0 remains the confirmatory MOSEI "
    "architecture, while the visual-residual result "
    "is reported only as exploratory."
)


lines.append("")
lines.append(
    "## 8. Manuscript Framing Changes"
)

lines.append("")
lines.append(
    "1. Remove any claim of backbone-invariant explanations."
)

lines.append(
    "2. Replace 'Reasoning Network' terminology with "
    "'Semantic Evidence Attribution and Reliability (SEAR)'."
)

lines.append(
    "3. Describe q/v/r as model-conditioned evidence "
    "quantities, not human semantic ground truth."
)

lines.append(
    "4. Describe SUPPORT/CONTRADICT as operational "
    "relations relative to the frozen model prediction."
)

lines.append(
    "5. Prediction experiments cover MOSI, MOSEI, and "
    "CH-SIMS; semantic explanation experiments cover "
    "MOSEI and CH-SIMS."
)

lines.append(
    "6. Keep top-vs-bottom physical deletion as the "
    "primary faithfulness comparison; do not rely on "
    "the weak random comparator."
)

lines.append(
    "7. Add XAI faithfulness and feature-removal "
    "literature to Related Work."
)


lines.append("")
lines.append(
    "## 9. Final Experimental Status"
)

lines.append("")
lines.append(
    "**Experiments are now frozen.** "
    "No further test-driven architecture, ensemble-weight, "
    "threshold, or hyperparameter search should be performed."
)

lines.append("")
lines.append(
    "Remaining work consists of verifying published "
    "comparison baselines, updating manuscript wording, "
    "adding XAI literature, correcting references, "
    "and preparing the final Results and Discussion sections."
)


OUT.write_text(
    "\n".join(lines),
    encoding="utf-8",
)

print("SAVED:", OUT)
print()
print(OUT.read_text())
