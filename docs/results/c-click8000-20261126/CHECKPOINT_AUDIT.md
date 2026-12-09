# Independent click8000 handoff audit

All 15 delivered checkpoints were loaded and replayed through unchanged B inference on 55 seen-validation objects (825 arrays). Original saved probabilities define the statistics; replay differences never replace them. No final-test arrays were read and no training was run.

This is a team post-hoc change from 4000 to 8000 updates after validation observations, not a prespecified budget decision or proof of saturation. All 15 runs report fresh random initialization, supported by the absence of resume provenance and exact fresh-seed sampling schedules. Training itself was not repeated; train_state.pt was not supplied or unpickled.

| Group | Seed 0/1/2 IoU (%) | Mean IoU (%) | Object CI (%) |
|---|---|---|---|
| main_dino | 55.60 / 54.14 / 56.13 | 55.29 | 51.68, 59.10 |
| no_dino | 50.28 / 49.79 / 51.36 | 50.48 | 46.85, 54.09 |
| sim_no_dino | 47.83 / 50.17 / 47.66 | 48.55 | 44.75, 52.17 |
| e7_p025 | 51.91 / 52.92 / 52.01 | 52.28 | 48.94, 55.72 |
| e7_p050 | 53.99 / 54.03 / 52.75 | 53.59 | 49.99, 57.22 |

Targets are averaged within each object; seeds are averaged within each object before stratified object resampling; categories have equal weight. CIs condition on these six categories and three selected training seeds. They exclude model-selection and training-seed uncertainty. Repeated threshold and model selection on this same validation set makes these descriptive development estimates.

| Paired difference | IoU difference (percentage points) | 95% paired CI |
|---|---|---|
| main_dino__minus__no_dino | 4.82 | 3.12, 6.48 |
| no_dino__minus__sim_no_dino | 1.92 | 0.11, 3.66 |
| e7_p050__minus__e7_p025 | 1.31 | -0.05, 2.76 |
| main_dino__minus__e7_p050 | 1.70 | 0.39, 3.01 |
| main_dino__minus__e7_p025 | 3.01 | 1.24, 4.50 |

| DINO minus no-DINO | IoU difference (pp) | 95% paired CI |
|---|---|---|
| Bookcase | 6.14 | 2.16, 10.85 |
| Chair | 5.30 | 2.75, 8.11 |
| Lamp | 4.66 | 0.41, 9.34 |
| Mug | 2.44 | -4.53, 8.18 |
| Sofa | 5.39 | 2.28, 8.08 |
| Table | 4.95 | 2.52, 7.36 |
| All except Mug | 5.29 | 3.75, 6.84 |

Category and no-Mug analyses are post-hoc diagnostics without multiplicity correction. No-Mug removes Mug before aggregation and retains equal weights for the remaining categories.

| Run | Threshold | Max probability error | Changed frozen-mask bits | IoU replay delta |
|---|---|---|---|---|
| main_dino__seed0 | 0.4 | 0 | 0 | 0 |
| main_dino__seed1 | 0.3 | 0 | 0 | 0 |
| main_dino__seed2 | 0.2 | 0 | 0 | 0 |
| no_dino__seed0 | 0.2 | 0 | 0 | 0 |
| no_dino__seed1 | 0.5 | 0 | 0 | 0 |
| no_dino__seed2 | 0.2 | 0 | 0 | 0 |
| sim_no_dino__seed0 | 0.1 | 0 | 0 | 0 |
| sim_no_dino__seed1 | 0.1 | 0 | 0 | 0 |
| sim_no_dino__seed2 | 0.1 | 0 | 0 | 0 |
| e7_p025__seed0 | 0.3 | 0 | 0 | 0 |
| e7_p025__seed1 | 0.2 | 0 | 0 | 0 |
| e7_p025__seed2 | 0.3 | 0 | 0 | 0 |
| e7_p050__seed0 | 0.4 | 0 | 0 | 0 |
| e7_p050__seed1 | 0.3 | 0 | 0 | 0 |
| e7_p050__seed2 | 0.2 | 0 | 0 | 0 |

PCA hashes are bound to the prior independently checked train-only PCA artifacts: p025/p050 use A subset artifacts; p100 uses the historical B full-train PCA, not the alternate A p100 file. The exact fixed seven-threshold grid and original tie rule were independently rechecked against validation GT.

The 8000-vs-8000 real/DINO/sim comparisons have matched optimizer budgets. They do not replace the historical 4000-vs-4000 backbone comparison. Runtime and same-host claims in the supplied README are reported provenance, not an independent training reproduction.
