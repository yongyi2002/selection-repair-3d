# experiments/

One subdirectory per experiment holding its configs and run scripts. Results go to outputs/ and are not committed.

| ID | Question | Owner | Subdirectory |
|---|---|---|---|
| E1 | Prompt representation: raw / binarized / probability augmentation / rank normalization | B | e1_representation/ |
| E2 | DINOv2: none / with / parameter-matched control / shuffled features | B | e2_dino/ |
| E3 | Training source: protocol-matched simulator / real / mixed (fixed budget) | B | e3_source/ |
| Cross | {simulated, real} × {raw, rank} × {no DINO, DINO} | B | cross/ |
| E4 | Best config vs Point-SAM vs non-learned baselines | C | e4_positioning/ |
| E5 | Downstream controlled evaluation (LBS) | C | e5_downstream/ |
| E6 | PointNet++ backbone robustness | B adapts, C runs | e6_backbone/ |
| E7 | Data scale (stratified nested subsets, PCA fitted per subset) | A | e7_scale/ |
| E8 | Exploratory: repair on top of Point-SAM outputs (optional) | C | e8_exploratory/ |

Rules:
1. Report every experiment separately for both protocols; the soft probability uses the main definition (logit mean) by default.
2. Select configs on the seen-category val split only.
3. Call `srepair.eval.run_log.log_test_run` before running on the test split.
