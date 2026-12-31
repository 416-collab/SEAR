import json
from pathlib import Path

import numpy as np
import pandas as pd

from paper_numbers_helpers import (
    ROOT,
    load_json,
    sha256,
)

from paper_numbers_predictive import (
    build_predictive,
)


OUT = (
    ROOT
    / "outputs/final_review"
    / "paper_numbers.json"
)


def r_analysis():
    base = (
        ROOT
        / "outputs/final_review"
        / "chsims_attribution_baseline"
    )

    seeds = [1, 42, 2026]

    tercile = {
        "low": [],
        "mid": [],
        "high": [],
    }

    conditional = {
        "q_low": {"r_low": [], "r_high": []},
        "q_mid": {"r_low": [], "r_high": []},
        "q_high": {"r_low": [], "r_high": []},
    }

    qnames = ["q_low", "q_mid", "q_high"]

    for seed in seeds:
        df = pd.read_csv(
            base / f"nodes_seed_{seed}.csv"
        )

        r = df["r"].to_numpy(float)
        q = df["q"].to_numpy(float)
        deletion = df["del"].to_numpy(float)
        mu = df["mu"].to_numpy(float)

        active = (
            (np.abs(deletion) > 1e-8)
            &
            (np.abs(mu) > 1e-8)
        )

        rt = np.digitize(
            r,
            np.quantile(r, [1/3, 2/3]),
        )

        for g, name in enumerate(
            ["low", "mid", "high"]
        ):
            m = active & (rt == g)

            tercile[name].append({
                "n": int(m.sum()),
                "direction_agreement": float(
                    np.mean(
                        np.sign(mu[m])
                        ==
                        np.sign(deletion[m])
                    )
                ),
                "mean_abs_deletion_change": float(
                    np.mean(np.abs(deletion[m]))
                ),
            })

        qt = np.digitize(
            q,
            np.quantile(q, [1/3, 2/3]),
        )

        r_high = r >= np.median(r)

        for g, qname in enumerate(qnames):
            for high, rname in [
                (False, "r_low"),
                (True, "r_high"),
            ]:
                m = (
                    active
                    &
                    (qt == g)
                    &
                    (r_high == high)
                )

                conditional[qname][rname].append({
                    "n": int(m.sum()),
                    "direction_agreement": float(
                        np.mean(
                            np.sign(mu[m])
                            ==
                            np.sign(deletion[m])
                        )
                    ),
                })

    def avg(rows, key):
        return float(
            np.mean([x[key] for x in rows])
        )

    tercile_out = {}

    for name, rows in tercile.items():
        tercile_out[name] = {
            "mean_n_per_seed": avg(rows, "n"),
            "direction_agreement": avg(
                rows,
                "direction_agreement",
            ),
            "mean_abs_deletion_change": avg(
                rows,
                "mean_abs_deletion_change",
            ),
        }

    conditional_out = {}

    for qname, blocks in conditional.items():
        conditional_out[qname] = {}

        for rname, rows in blocks.items():
            conditional_out[qname][rname] = {
                "mean_n_per_seed": avg(rows, "n"),
                "direction_agreement": avg(
                    rows,
                    "direction_agreement",
                ),
            }

    return {
        "r_terciles": tercile_out,
        "r_beyond_q": conditional_out,
        "interpretation": (
            "r is treated as a reliability/confidence "
            "indicator. It is not claimed to improve "
            "physical-deletion ranking over q."
        ),
    }


def five_b0_groupwise():
    p = (
        ROOT
        / "outputs/final_review"
        / "b0_mu_matrix.npy"
    )

    if not p.exists():
        return None

    mu = np.load(p)

    seeds = [1, 12, 42, 111, 2026]

    idx = {
        seed: i
        for i, seed in enumerate(seeds)
    }

    A = [1, 12, 42]
    B = [111, 2026]

    def sign_agreement(a, b, mask):
        return float(
            np.mean(
                np.sign(mu[mask, idx[a]])
                ==
                np.sign(mu[mask, idx[b]])
            )
        )

    out = {}

    for threshold in [0.0, 0.01, 0.03, 0.05]:
        mask = (
            np.abs(mu).mean(axis=1)
            >= threshold
        )

        within_a = [
            sign_agreement(a, b, mask)
            for a, b in [
                (1, 12),
                (1, 42),
                (12, 42),
            ]
        ]

        within_b = [
            sign_agreement(111, 2026, mask)
        ]

        between = [
            sign_agreement(a, b, mask)
            for a in A
            for b in B
        ]

        same5 = np.all(
            np.sign(mu[mask])
            ==
            np.sign(mu[mask])[:, :1],
            axis=1,
        )

        out[str(threshold)] = {
            "nodes": int(mask.sum()),
            "all_five_same_sign": float(
                np.mean(same5)
            ),
            "mean_pairwise_sign_agreement_within_A":
                float(np.mean(within_a)),
            "mean_pairwise_sign_agreement_within_B":
                float(np.mean(within_b)),
            "mean_pairwise_sign_agreement_between_A_B":
                float(np.mean(between)),
        }

    return {
        "scope": (
            "Auxiliary cross-B0 robustness. "
            "Do not claim backbone invariance."
        ),
        "threshold_analysis": out,
    }


raw = load_json(
    "outputs/final_review/"
    "chsims_raw_effect_stability.json"
)

relations = load_json(
    "outputs/final_review/"
    "chsims_verified_relation_agreement.json"
)

types = load_json(
    "outputs/final_review/"
    "chsims_faithfulness_by_type_per_seed.json"
)

eligibility = load_json(
    "outputs/final_review/"
    "chsims_eligibility_bias.json"
)

controls = load_json(
    "outputs/final_review/"
    "chsims_deletion_controls/"
    "controls_summary.json"
)

attrib = load_json(
    "outputs/final_review/"
    "chsims_attribution_baseline/"
    "attribution_baseline_summary.json"
)

five_b0 = load_json(
    "outputs/final_review/"
    "chsims_five_b0_attribution_robustness.json"
)

mosei_vision = load_json(
    "outputs/cser_frozen_vision/"
    "mosei/five_seed_summary.json"
)

mosei_crossfit = load_json(
    "outputs/mosei_crossfit/"
    "crossfit_summary.json"
)


source_paths = [
    "outputs/baseline_bert/mosi/seed_1/predictions.csv",
    "outputs/baseline_bert/mosi/seed_12/predictions.csv",
    "outputs/baseline_bert/mosi/seed_42/predictions.csv",
    "outputs/baseline_bert/mosi/seed_111/predictions.csv",
    "outputs/baseline_bert/mosi/seed_2026/predictions.csv",
    "outputs/baseline_bert/mosei/seed_1/predictions.csv",
    "outputs/baseline_bert/mosei/seed_12/predictions.csv",
    "outputs/baseline_bert/mosei/seed_42/predictions.csv",
    "outputs/baseline_bert/mosei/seed_111/predictions.csv",
    "outputs/baseline_bert/mosei/seed_2026/predictions.csv",
    "outputs/chsims_oof/frozen_vision_test/predictions.csv",
    "outputs/final_review/chsims_raw_effect_stability.json",
    "outputs/final_review/chsims_verified_relation_agreement.json",
    "outputs/final_review/chsims_faithfulness_by_type_per_seed.json",
    "outputs/final_review/chsims_eligibility_bias.json",
    "outputs/final_review/chsims_deletion_controls/controls_summary.json",
    "outputs/final_review/chsims_attribution_baseline/attribution_baseline_summary.json",
    "outputs/final_review/chsims_five_b0_attribution_robustness.json",
    "outputs/final_review/b0_mu_matrix.npy",
]


result = {
    "document": "SEAR paper numbers",
    "status": "CURRENT VERIFIED RESULTS SNAPSHOT",
    "rules": {
        "primary_predictive_reporting":
            "independent seeds mean ± sample SD",
        "uniform_ensemble":
            "post-hoc fixed uniform ensemble; supplementary only",
        "IG_scope":
            "current IG baseline explains B0, not the final residual predictor",
        "backbone_claim":
            "no backbone-invariant explanation claim",
        "reliability_claim":
            "r is reliability/confidence, not a claim of superior deletion ranking",
        "semantic_scope":
            "prediction: MOSI/MOSEI/CH-SIMS; explanation: MOSEI and CH-SIMS",
    },
    "predictive": build_predictive(),
    "explanation": {
        "chsims_raw_effect_stability": raw,
        "chsims_relation_agreement": relations,
        "chsims_subtype_faithfulness": types,
        "chsims_deletion_eligibility": eligibility,
        "chsims_deletion_controls": controls,
        "chsims_attribution_baseline_B0_IG": attrib,
        "chsims_reliability_r_analysis": r_analysis(),
        "chsims_five_B0_original": five_b0,
        "chsims_five_B0_groupwise": five_b0_groupwise(),
    },
    "diagnostics_not_primary": {
        "mosei_visual_residual_seed_level":
            mosei_vision,
        "mosei_crossfit":
            mosei_crossfit,
    },
    "pending_checks": [
        "Verify five-B0 training protocol metadata before deciding whether retraining is necessary.",
        "Current Integrated Gradients baseline is B0-only; do not describe it as final-predictor IG.",
        "Published baseline comparison table must be verified from original papers before manuscript insertion.",
    ],
    "source_hashes": {
        path: sha256(path)
        for path in source_paths
    },
}


OUT.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print("SAVED:", OUT)
print("SIZE:", OUT.stat().st_size, "bytes")

print()
print("PRIMARY PREDICTIVE NUMBERS")

for dataset, row in result["predictive"].items():
    print()
    print(dataset)

    if dataset == "CH_SIMS":
        x = row["primary_residual_mean_std"]

        print(
            "MAE",
            x["MAE"]["mean"],
            "+-",
            x["MAE"]["std"],
        )

        print(
            "Corr",
            x["Corr"]["mean"],
            "+-",
            x["Corr"]["std"],
        )

        print(
            "Acc2",
            x["Acc2"]["mean"],
            "+-",
            x["Acc2"]["std"],
        )

    else:
        x = row["primary_mean_std"]

        print(
            "MAE",
            x["MAE"]["mean"],
            "+-",
            x["MAE"]["std"],
        )

        print(
            "Corr",
            x["Corr"]["mean"],
            "+-",
            x["Corr"]["std"],
        )

        print(
            "Acc2_nonzero",
            x["Acc2_nonzero"]["mean"],
            "+-",
            x["Acc2_nonzero"]["std"],
        )

print()
print("PENDING:", len(result["pending_checks"]))
