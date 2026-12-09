# Independent E1 raw + matched-condition audit

All six original 79dfa29 raw-trained repair checkpoints were replayed without configuration changes, including all nine transforms. All raw original/replayed conditions were rescored at each checkpoint's original output threshold. No training or final-test arrays were used.

| Protocol | Condition | Raw IoU (%) | Binary minus raw (pp) | Rank minus raw (pp) | Augment minus raw (pp) |
|---|---|---:|---:|---:|---:|
| text | identity | 39.74 | -0.35 | -6.04 | 0.12 |
| text | center_0.8 | 39.17 | 0.22 | -5.01 | 0.23 |
| text | power_0.5 | 38.14 | -1.68 | -4.44 | 0.28 |
| text | power_2 | 38.84 | 0.05 | -5.14 | 0.37 |
| text | temperature_0.5 | 39.31 | 0.08 | -5.61 | 0.22 |
| text | temperature_2 | 39.64 | -0.25 | -5.94 | 0.13 |
| text | local_noise | 38.92 | -0.81 | -1.94 | 0.35 |
| text | missed_patch | 33.84 | 0.22 | -5.40 | 0.14 |
| text | extra_patch | 29.15 | 1.19 | -4.30 | 0.44 |
| click | identity | 47.99 | -0.76 | -11.30 | -0.13 |
| click | center_0.8 | 45.31 | 1.92 | -8.62 | 2.34 |
| click | power_0.5 | 47.15 | -0.06 | -10.46 | 0.36 |
| click | power_2 | 47.78 | -0.79 | -11.08 | -0.39 |
| click | temperature_0.5 | 47.97 | -0.74 | -11.28 | -0.27 |
| click | temperature_2 | 47.54 | -0.31 | -10.84 | 0.34 |
| click | local_noise | 45.62 | 1.39 | -8.99 | 1.68 |
| click | missed_patch | 40.14 | -0.29 | -10.34 | -0.34 |
| click | extra_patch | 28.42 | -0.68 | -10.70 | -0.26 |

Complete paired confidence intervals, seed scores and category breakdowns are retained in audit.json. No favorable condition or seed was selected for this table.

- All tables are on repeatedly used seen-val development objects; not final-test or selection-free generalization.
- All conditions keep identity-val selected thresholds. Seven-threshold selection is audited only on identity; other conditions never retune.
- Raw original per-point files cover all nine conditions; controls nonidentity files are fresh predictions from the previously audited frozen checkpoints.
- Matched comparisons use raw-trained repair under the same transform, not an unchanged raw prompt baseline.
- Object CIs average seeds first and stratify by category; they exclude seed/selection uncertainty and have no multiple-comparison correction.
