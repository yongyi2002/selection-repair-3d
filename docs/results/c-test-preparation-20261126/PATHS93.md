# Available-checkpoint path and interface readiness

Verified **93 original checkpoint paths**, with **285 executed checkpoint-condition cells** across retained synthetic batches.
No old inference was repeated. Every listed original checkpoint/audit, model source and retained batch artifact was rehashed. All model tensors and original conditions/thresholds remained unchanged in the prior synthetic executions.
**These are synthetic interface results, not formal test scores or an approved production test registry.**

## Resolved coverage
- All six text E7 p025/p050 original checkpoints were separately executed with the correct frozen implementation, without rerunning the original81.
- All six original E1 raw-trained checkpoints now supplied and separately executed under every one of their original nine transforms. E1 augment/binary/rank have genuine same-condition raw-trained paired comparisons; identity raw is never substituted.
- controls(3).zip is byte-identical to the already audited controls(1).zip; no duplicate checkpoint coverage is counted.

## Remaining coverage
- The team will decide its official test candidate registry separately on11/28. This93-entry inventory covers all checkpoints currently supplied, not an approved production freeze.
- All scores are synthetic interface smoke on two copied seen-val objects with artificial seen/unseen labels; they are not real-test performance.
- Point-SAM and C identity E4/E5 have their separate synthetic evidence. Native93 coverage does not claim every model has run all C E5 operations. The separate own-AWS supplementary nine4000-step E7 checkpoints remain excluded.

| ID | Updates | Original conditions | Status |
|---|---:|---:|---|
| text__e6_small_b_dino_4000__seed0 | 4000 | 1 | verified + forward complete |
| text__e6_pointnet2_b_dino_4000__seed0 | 4000 | 1 | verified + forward complete |
| text__e6_small_b_dino_4000__seed1 | 4000 | 1 | verified + forward complete |
| text__e6_pointnet2_b_dino_4000__seed1 | 4000 | 1 | verified + forward complete |
| text__e6_small_b_dino_4000__seed2 | 4000 | 1 | verified + forward complete |
| text__e6_pointnet2_b_dino_4000__seed2 | 4000 | 1 | verified + forward complete |
| text__e6_small_a_no_dino_4000__seed0 | 4000 | 1 | verified + forward complete |
| text__e6_pointnet2_a_no_dino_4000__seed0 | 4000 | 1 | verified + forward complete |
| text__e6_small_a_no_dino_4000__seed1 | 4000 | 1 | verified + forward complete |
| text__e6_pointnet2_a_no_dino_4000__seed1 | 4000 | 1 | verified + forward complete |
| text__e6_small_a_no_dino_4000__seed2 | 4000 | 1 | verified + forward complete |
| text__e6_pointnet2_a_no_dino_4000__seed2 | 4000 | 1 | verified + forward complete |
| text__e6_small_sim_4000__seed0 | 4000 | 1 | verified + forward complete |
| text__e6_pointnet2_sim_4000__seed0 | 4000 | 1 | verified + forward complete |
| text__e6_small_sim_4000__seed1 | 4000 | 1 | verified + forward complete |
| text__e6_pointnet2_sim_4000__seed1 | 4000 | 1 | verified + forward complete |
| text__e6_small_sim_4000__seed2 | 4000 | 1 | verified + forward complete |
| text__e6_pointnet2_sim_4000__seed2 | 4000 | 1 | verified + forward complete |
| click__e6_small_b_dino_4000__seed0 | 4000 | 1 | verified + forward complete |
| click__e6_pointnet2_b_dino_4000__seed0 | 4000 | 1 | verified + forward complete |
| click__e6_small_b_dino_4000__seed1 | 4000 | 1 | verified + forward complete |
| click__e6_pointnet2_b_dino_4000__seed1 | 4000 | 1 | verified + forward complete |
| click__e6_small_b_dino_4000__seed2 | 4000 | 1 | verified + forward complete |
| click__e6_pointnet2_b_dino_4000__seed2 | 4000 | 1 | verified + forward complete |
| click__e6_small_a_no_dino_4000__seed0 | 4000 | 1 | verified + forward complete |
| click__e6_pointnet2_a_no_dino_4000__seed0 | 4000 | 1 | verified + forward complete |
| click__e6_small_a_no_dino_4000__seed1 | 4000 | 1 | verified + forward complete |
| click__e6_pointnet2_a_no_dino_4000__seed1 | 4000 | 1 | verified + forward complete |
| click__e6_small_a_no_dino_4000__seed2 | 4000 | 1 | verified + forward complete |
| click__e6_pointnet2_a_no_dino_4000__seed2 | 4000 | 1 | verified + forward complete |
| click__e6_small_sim_4000__seed0 | 4000 | 1 | verified + forward complete |
| click__e6_pointnet2_sim_4000__seed0 | 4000 | 1 | verified + forward complete |
| click__e6_small_sim_4000__seed1 | 4000 | 1 | verified + forward complete |
| click__e6_pointnet2_sim_4000__seed1 | 4000 | 1 | verified + forward complete |
| click__e6_small_sim_4000__seed2 | 4000 | 1 | verified + forward complete |
| click__e6_pointnet2_sim_4000__seed2 | 4000 | 1 | verified + forward complete |
| click__e1_augment_4000__seed0 | 4000 | 9 | verified + forward complete |
| click__e1_augment_4000__seed1 | 4000 | 9 | verified + forward complete |
| click__e1_augment_4000__seed2 | 4000 | 9 | verified + forward complete |
| click__e1_binary_4000__seed0 | 4000 | 9 | verified + forward complete |
| click__e1_binary_4000__seed1 | 4000 | 9 | verified + forward complete |
| click__e1_binary_4000__seed2 | 4000 | 9 | verified + forward complete |
| click__e1_rank_4000__seed0 | 4000 | 9 | verified + forward complete |
| click__e1_rank_4000__seed1 | 4000 | 9 | verified + forward complete |
| click__e1_rank_4000__seed2 | 4000 | 9 | verified + forward complete |
| text__e1_augment_4000__seed0 | 4000 | 9 | verified + forward complete |
| text__e1_augment_4000__seed1 | 4000 | 9 | verified + forward complete |
| text__e1_augment_4000__seed2 | 4000 | 9 | verified + forward complete |
| text__e1_binary_4000__seed0 | 4000 | 9 | verified + forward complete |
| text__e1_binary_4000__seed1 | 4000 | 9 | verified + forward complete |
| text__e1_binary_4000__seed2 | 4000 | 9 | verified + forward complete |
| text__e1_rank_4000__seed0 | 4000 | 9 | verified + forward complete |
| text__e1_rank_4000__seed1 | 4000 | 9 | verified + forward complete |
| text__e1_rank_4000__seed2 | 4000 | 9 | verified + forward complete |
| click__e2_c_parameter_matched_4000__seed0 | 4000 | 1 | verified + forward complete |
| click__e2_c_parameter_matched_4000__seed1 | 4000 | 1 | verified + forward complete |
| click__e2_c_parameter_matched_4000__seed2 | 4000 | 1 | verified + forward complete |
| click__e2_d_shuffled_4000__seed0 | 4000 | 1 | verified + forward complete |
| click__e2_d_shuffled_4000__seed1 | 4000 | 1 | verified + forward complete |
| click__e2_d_shuffled_4000__seed2 | 4000 | 1 | verified + forward complete |
| text__e2_c_parameter_matched_4000__seed0 | 4000 | 1 | verified + forward complete |
| text__e2_c_parameter_matched_4000__seed1 | 4000 | 1 | verified + forward complete |
| text__e2_c_parameter_matched_4000__seed2 | 4000 | 1 | verified + forward complete |
| text__e2_d_shuffled_4000__seed0 | 4000 | 1 | verified + forward complete |
| text__e2_d_shuffled_4000__seed1 | 4000 | 1 | verified + forward complete |
| text__e2_d_shuffled_4000__seed2 | 4000 | 1 | verified + forward complete |
| click__pn8000_e7_p025__seed0 | 8000 | 1 | verified + forward complete |
| click__pn8000_e7_p025__seed1 | 8000 | 1 | verified + forward complete |
| click__pn8000_e7_p025__seed2 | 8000 | 1 | verified + forward complete |
| click__pn8000_e7_p050__seed0 | 8000 | 1 | verified + forward complete |
| click__pn8000_e7_p050__seed1 | 8000 | 1 | verified + forward complete |
| click__pn8000_e7_p050__seed2 | 8000 | 1 | verified + forward complete |
| click__pn8000_main_dino__seed0 | 8000 | 1 | verified + forward complete |
| click__pn8000_main_dino__seed1 | 8000 | 1 | verified + forward complete |
| click__pn8000_main_dino__seed2 | 8000 | 1 | verified + forward complete |
| click__pn8000_no_dino__seed0 | 8000 | 1 | verified + forward complete |
| click__pn8000_no_dino__seed1 | 8000 | 1 | verified + forward complete |
| click__pn8000_no_dino__seed2 | 8000 | 1 | verified + forward complete |
| click__pn8000_sim_no_dino__seed0 | 8000 | 1 | verified + forward complete |
| click__pn8000_sim_no_dino__seed1 | 8000 | 1 | verified + forward complete |
| click__pn8000_sim_no_dino__seed2 | 8000 | 1 | verified + forward complete |
| text__text_e7_p025_4000__seed0 | 4000 | 1 | verified + forward complete |
| text__text_e7_p025_4000__seed1 | 4000 | 1 | verified + forward complete |
| text__text_e7_p025_4000__seed2 | 4000 | 1 | verified + forward complete |
| text__text_e7_p050_4000__seed0 | 4000 | 1 | verified + forward complete |
| text__text_e7_p050_4000__seed1 | 4000 | 1 | verified + forward complete |
| text__text_e7_p050_4000__seed2 | 4000 | 1 | verified + forward complete |
| click__e1_raw_4000__seed0 | 4000 | 9 | verified + forward complete |
| click__e1_raw_4000__seed1 | 4000 | 9 | verified + forward complete |
| click__e1_raw_4000__seed2 | 4000 | 9 | verified + forward complete |
| text__e1_raw_4000__seed0 | 4000 | 9 | verified + forward complete |
| text__e1_raw_4000__seed1 | 4000 | 9 | verified + forward complete |
| text__e1_raw_4000__seed2 | 4000 | 9 | verified + forward complete |

Full original paths, SHA-256, thresholds, implementation roots and source batches are in `all_paths.csv` and `readiness.json`. Each source batch retains its original historical pending notes; this merge records later resolutions without rewriting those notes.
