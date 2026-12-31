# Final Research Review and Resolution Report

## Purpose
This report records the final methodological checks performed before manuscript revision. No additional architecture was selected using test-set performance.

## 1. Predictive Performance

| Dataset | Main single-model result | Fixed uniform ensemble | Decision |
|---|---:|---:|---|
| CMU-MOSI | MAE 0.7155 ± 0.0108 | MAE 0.6946 | Exploratory ensemble only |
| CMU-MOSEI | MAE 0.5327 ± 0.0039 | MAE 0.5146 | Report as fixed ensemble analysis |
| CH-SIMS | MAE 0.4087 ± 0.0026 | MAE 0.4058 | Do not promote ensemble |

For MOSI, validation selected seed 42. The ensemble MAE improvement was 0.0082, but its bootstrap interval included zero; therefore this result is treated as exploratory.

For MOSEI, validation selected seed 111. The fixed ensemble improved MAE by 0.0139; the paired bootstrap interval remained above zero. No ensemble weights were fitted.

## 2. Saturation and Raw-Effect Stability
Raw signed perturbation effects showed mean Pearson 0.9923, Spearman 0.9876, and ICC 0.9919 across the three frozen-final-predictor residual seeds.

Raw absolute effects showed mean Pearson 0.9891, Spearman 0.9625, and ICC 0.9885.

Among 643 non-zero evidence nodes, 99.84% had the same raw-effect direction across all three residual seeds.

Therefore, the previously observed q/v stability cannot be attributed only to bounded-transformation saturation.

## 3. Independent-Backbone Robustness
An auxiliary analysis used five independently trained CH-SIMS B0 checkpoints with the same frozen semantic candidates and perturbations.

Raw signed effects retained moderate cross-backbone reproducibility (Pearson=0.7693, Spearman=0.6852, ICC=0.7661).

Raw absolute effects had ICC=0.7358. Reliability was less stable (ICC=0.2612), as was reliability-weighted strength (ICC=0.4364). Signed contribution retained moderate agreement (ICC=0.6822).

All-five raw-effect sign agreement was 48.14%.

**Conclusion:** the manuscript must not claim backbone-invariant explanations. The primary stability claim is restricted to the frozen final predictor; the five-B0 analysis is reported as an auxiliary robustness limitation.

## 4. Categorical Relation Agreement
Across 727 CH-SIMS test evidence nodes, exact three-seed relation agreement was 88.86%, majority agreement was 99.59%, mean pairwise agreement was 92.43%, and Fleiss' kappa was 0.8873.

The NEUTRAL relation represented only 1.51% of nodes. No class-specific conclusion will be made for this rare category.

## 5. Deletion Faithfulness by Semantic Type
For content evidence, the mean top/bottom deletion ratio was 2.264 ± 0.243, with top-ranked evidence producing a larger prediction change in 75.46% of same-type eligible pairs.

For appraisal evidence, the corresponding ratio was 2.608 ± 0.281, with top > bottom in 89.32% of same-type eligible pairs.

The appraisal-only subset was small (12–13 same-type pairs per seed), so its apparently stronger effect is descriptive rather than a formal superiority claim.

## 6. Deletion Eligibility
CH-SIMS deletion faithfulness is evaluated only on samples containing at least two distinct evidence nodes with unequal strength (approximately 203–205 of 457 test samples per seed).

Eligible and non-eligible samples differed in label distribution, while their baseline absolute-error distributions did not show evidence of a systematic difference. Therefore deletion faithfulness is explicitly reported as an eligible-subset analysis, not a full-test-set estimate.

## 7. MOSEI Visual Residual
The exploratory MOSEI visual residual passed the initial seed-level validation rule (mean validation MAE gain approximately 0.0025; 4/5 seeds improved). However, the later cross-fitted ensemble diagnostic was unstable. Therefore B0 remains the confirmatory MOSEI architecture, while the visual-residual result is reported only as exploratory.

## 8. Manuscript Framing Changes

1. Remove any claim of backbone-invariant explanations.
2. Replace 'Reasoning Network' terminology with 'Semantic Evidence Attribution and Reliability (SEAR)'.
3. Describe q/v/r as model-conditioned evidence quantities, not human semantic ground truth.
4. Describe SUPPORT/CONTRADICT as operational relations relative to the frozen model prediction.
5. Prediction experiments cover MOSI, MOSEI, and CH-SIMS; semantic explanation experiments cover MOSEI and CH-SIMS.
6. Keep top-vs-bottom physical deletion as the primary faithfulness comparison; do not rely on the weak random comparator.
7. Add XAI faithfulness and feature-removal literature to Related Work.

## 9. Final Experimental Status

**Experiments are now frozen.** No further test-driven architecture, ensemble-weight, threshold, or hyperparameter search should be performed.

Remaining work consists of verifying published comparison baselines, updating manuscript wording, adding XAI literature, correcting references, and preparing the final Results and Discussion sections.