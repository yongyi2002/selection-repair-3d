# Fixed frozen-result tables

Mode: **test**. Tag: `freeze-2026-11-28`; commit `07b031e83a675adf337401a0747d82f27971b0bd`.

Text main: small + DINO, 4000 updates. Click main: PointNet++ + DINO, 8000 updates. Text targets all same-name instances; click targets the selected instance.

These tables extract completed frozen JSON only. They do not refit, rescore arrays, recompute bootstrap, select a tolerance or rank cases.

## E4: category-macro scores (%) and existing 95% object intervals

| Protocol | Group | Method | IoU | Precision | Recall |
|---|---|---|---|---|---|
| text | seen | main | 52.00 [47.06, 56.90] | 58.99 [53.69, 64.30] | 74.78 [70.46, 78.82] |
| text | seen | raw | 42.02 [37.54, 46.47] | 54.99 [49.01, 61.03] | 62.38 [58.32, 66.54] |
| text | seen | smooth16 | 45.54 [40.12, 50.92] | 52.56 [46.25, 58.88] | 74.34 [70.12, 78.40] |
| text | seen | pointsam_mask | 38.09 [32.14, 44.27] | 44.77 [38.35, 51.68] | 61.07 [55.23, 66.89] |
| text | unseen | main | 26.17 [24.22, 28.24] | 33.96 [31.33, 36.76] | 62.68 [59.83, 65.60] |
| text | unseen | raw | 25.78 [23.53, 28.27] | 34.88 [32.27, 37.62] | 56.83 [53.65, 60.10] |
| text | unseen | smooth16 | 28.68 [26.47, 31.13] | 34.18 [31.61, 36.89] | 71.63 [68.70, 74.58] |
| text | unseen | pointsam_mask | 25.82 [23.80, 27.96] | 28.07 [25.74, 30.64] | 71.46 [68.51, 74.34] |
| click | seen | main | 59.69 [54.51, 64.87] | 68.69 [64.22, 73.17] | 78.09 [72.83, 82.95] |
| click | seen | raw | 31.75 [29.10, 34.37] | 72.44 [67.90, 77.09] | 41.33 [39.01, 43.59] |
| click | seen | smooth16 | 51.63 [46.79, 56.54] | 64.21 [59.37, 69.16] | 81.16 [78.11, 84.18] |
| click | seen | pointsam_mask | 57.05 [51.18, 62.67] | 67.81 [62.05, 73.56] | 78.48 [73.35, 82.97] |
| click | unseen | main | 41.63 [38.89, 44.51] | 53.76 [50.45, 57.06] | 68.72 [66.22, 71.30] |
| click | unseen | raw | 29.59 [27.82, 31.44] | 63.78 [60.24, 67.28] | 42.18 [40.12, 44.36] |
| click | unseen | smooth16 | 39.21 [36.73, 41.73] | 51.59 [48.51, 54.80] | 76.17 [73.77, 78.50] |
| click | unseen | pointsam_mask | 40.12 [37.18, 43.31] | 48.68 [45.22, 52.38] | 82.45 [80.21, 84.54] |

## Point-SAM comparison: mean differences only

| Protocol | Group | Main minus Point-SAM IoU (pp) |
|---|---|---:|
| text | seen | 13.91 |
| text | unseen | 0.34 |
| click | seen | 2.64 |
| click | unseen | 1.51 |

This is a mean ordering, not a paired superiority claim. Point-SAM uses official pretrained weights and its pretraining-object overlap is unresolved.

## Native research contrasts: IoU differences (pp)

| Question | Protocol | Group | Contrast | Mean and frozen CI |
|---|---|---|---|---|
| Q2 | text | seen | B01 − B03 | 6.95 [4.20, 10.45] |
| Q2 | text | unseen | B01 − B03 | -0.97 [-1.61, -0.33] |
| Q2 | click | seen | B02 − B04 | 5.85 [3.59, 8.54] |
| Q2 | click | unseen | B02 − B04 | 0.91 [-0.43, 2.34] |
| Q2 text control | text | seen | B01 − B05 | 6.40 [3.54, 9.95] |
| Q2 text control | text | seen | B01 − B06 | 4.05 [1.14, 7.42] |
| Q2 text control | text | unseen | B01 − B05 | -1.26 [-1.93, -0.62] |
| Q2 text control | text | unseen | B01 − B06 | -0.50 [-1.28, 0.23] |
| Q3 real-minus-sim | text | seen | B03 − B07 | 1.63 [0.51, 2.64] |
| Q3 real-minus-sim | text | unseen | B03 − B07 | -0.67 [-1.32, -0.15] |
| Q3 real-minus-sim | click | seen | B04 − B08 | 0.46 [-0.87, 1.87] |
| Q3 real-minus-sim | click | unseen | B04 − B08 | -0.86 [-1.92, 0.22] |

## E7: data fraction; category-macro IoU (%)

| Protocol | Group | Level | Train objects | Updates | Mean and CI |
|---|---|---|---:|---:|---|
| text | seen | p025 | 74 | 4000 | 48.25 [43.69, 52.87] |
| text | seen | p050 | 145 | 4000 | 48.47 [43.45, 53.68] |
| text | seen | p100 | 290 | 4000 | 52.00 [47.06, 56.90] |
| text | unseen | p025 | 74 | 4000 | 26.69 [24.44, 29.18] |
| text | unseen | p050 | 145 | 4000 | 25.70 [23.44, 28.21] |
| text | unseen | p100 | 290 | 4000 | 26.17 [24.22, 28.24] |
| click | seen | p025 | 74 | 8000 | 53.97 [49.39, 58.48] |
| click | seen | p050 | 145 | 8000 | 56.51 [51.25, 61.85] |
| click | seen | p100 | 290 | 8000 | 59.69 [54.51, 64.87] |
| click | unseen | p025 | 74 | 8000 | 39.55 [36.85, 42.46] |
| click | unseen | p050 | 145 | 8000 | 40.59 [37.99, 43.42] |
| click | unseen | p100 | 290 | 8000 | 41.63 [38.89, 44.51] |

## Complete appendices

- `q1_all_conditions.csv` and `q1_same_condition_differences.csv`: all nine conditions and both protocols, with each raw-trained same-condition reference.
- `e5_continuous.csv`: completion, target NRMSE, background RMS/height for every method/operator/weight/group.
- `e5_strict.csv`: unchanged original strict success and failure criteria; valid-target population.
- `e5_sensitivity_all_taus.csv`: every tau 0.002/0.005/0.01/0.02/0.05, all-target and valid-only diagnostic populations, without choosing a tau.
- `e5_paired_descriptive.csv`: all source contrasts, clearly marked descriptive for Point-SAM.
- `e5_invalid_and_gt_counts.csv`: original invalid-by-seed and GT control counts; no pooling of seeds as independent examples.

## Scope notes

- Text Q3 B07-minus-B03 source comparison is inverted, including CI endpoint order, to report real-minus-sim.
- E7 uses B same-host text4000/click8000 runs; no AWS4000 supplementary curve is mixed in.
- Q1 uses raw-trained B03/B16 under the same one of all nine conditions, not main or untransformed raw prompt.
- Point-SAM segmentation comparison is a mean difference only; no paired superiority claim is generated.
- Text parameter/shuffled controls do not establish a click PointNet++ capacity control.
- Strict success and continuous E5 use valid targets; sensitivity all-target and valid-only diagnostic populations remain distinct.
- All five fixed tolerances and all four operator/weight cells are retained; original strict tau0.002 is unchanged.
- CIs condition on frozen models/seeds/categories; they do not include model-selection or training-seed uncertainty.
