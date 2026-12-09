# Independent text E7 subset audit

All six 4000-update small + real + DINO subset checkpoints were actually replayed using their original 9cba6b6 model-source hashes. Original saved probabilities determine the independently recomputed statistics. No final-test arrays or training were used.

| Subset | Seeds 0 / 1 / 2 IoU (%) | Mean (%) | 95% object CI (%) |
|---|---|---:|---|
| p025 | 39.10 / 42.36 / 39.90 | 40.46 | 36.00, 44.76 |
| p050 | 41.39 / 40.70 / 40.49 | 40.86 | 36.56, 45.08 |

p050 minus p025: 0.41 percentage points; paired object 95% CI [-1.29, 2.05].

| Run | Threshold | Max probability error | Changed frozen-mask bits | IoU replay delta |
|---|---|---:|---:|---:|
| text__p025__seed0 | 0.3 | 0 | 0 | 0 |
| text__p025__seed1 | 0.1 | 0 | 0 | 0 |
| text__p025__seed2 | 0.2 | 0 | 0 | 0 |
| text__p050__seed0 | 0.3 | 0 | 0 | 0 |
| text__p050__seed1 | 0.3 | 0 | 0 | 0 |
| text__p050__seed2 | 0.3 | 0 | 0 | 0 |

- Six new subset runs only; p100 remains the previously audited 79dfa29 text-main reference.
- The README reports same-host training and fresh-run equivalence across the resume-support code change; this audit does not independently rerun training to establish those claims.
- Val-selected thresholds and repeated development analysis are not final-test generalization. Fixed-seed object CIs exclude selection and seed uncertainty.
- No train_state.pt supplied or loaded; no model was resumed or trained. No E1 raw-nine-transform checkpoint or equivalence declaration is included.
- Targets are averaged within objects; seeds are averaged within objects before 5000 category-stratified object resamples. All categories receive equal weight.
