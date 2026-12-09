# Independent E1/E2 controls audit

All 30 delivered checkpoints and all original checkpoint-registered transformations were replayed using unchanged B 79dfa29 code. No training or final-test data access occurred. Identity statistics below come from original supplied probabilities and independent GT rescoring.

| Protocol | Control | Three-seed mean IoU (%) | Object 95% CI (%) |
|---|---|---:|---|
| text | binary | 39.39 | 34.87, 44.09 |
| text | rank | 33.70 | 30.80, 36.70 |
| text | augment | 39.86 | 35.59, 44.38 |
| text | c_parameter_matched | 39.71 | 35.35, 44.47 |
| text | d_shuffled | 39.33 | 35.08, 43.71 |
| click | binary | 47.23 | 43.30, 51.09 |
| click | rank | 36.69 | 33.06, 40.50 |
| click | augment | 47.86 | 44.16, 51.59 |
| click | c_parameter_matched | 48.21 | 44.41, 51.94 |
| click | d_shuffled | 48.26 | 44.48, 51.96 |

Compared 1650 identity arrays against originals; produced 9570 arrays across every registered condition.

| Run | Threshold | Max probability error | Frozen-mask differences | IoU replay delta |
|---|---|---:|---:|---:|
| E1__text__binary__seed0 | 0.2 | 0 | 0 | 0 |
| E1__text__binary__seed1 | 0.3 | 0 | 0 | 0 |
| E1__text__binary__seed2 | 0.3 | 0 | 0 | 0 |
| E1__text__rank__seed0 | 0.4 | 0 | 0 | 0 |
| E1__text__rank__seed1 | 0.3 | 0 | 0 | 0 |
| E1__text__rank__seed2 | 0.2 | 0 | 0 | 0 |
| E1__text__augment__seed0 | 0.3 | 0 | 0 | 0 |
| E1__text__augment__seed1 | 0.3 | 0 | 0 | 0 |
| E1__text__augment__seed2 | 0.3 | 0 | 0 | 0 |
| E2__text__c_parameter_matched__seed0 | 0.3 | 0 | 0 | 0 |
| E2__text__c_parameter_matched__seed1 | 0.3 | 0 | 0 | 0 |
| E2__text__c_parameter_matched__seed2 | 0.4 | 0 | 0 | 0 |
| E2__text__d_shuffled__seed0 | 0.3 | 0 | 0 | 0 |
| E2__text__d_shuffled__seed1 | 0.3 | 0 | 0 | 0 |
| E2__text__d_shuffled__seed2 | 0.3 | 0 | 0 | 0 |
| E1__click__binary__seed0 | 0.2 | 0 | 0 | 0 |
| E1__click__binary__seed1 | 0.2 | 0 | 0 | 0 |
| E1__click__binary__seed2 | 0.2 | 0 | 0 | 0 |
| E1__click__rank__seed0 | 0.5 | 0 | 0 | 0 |
| E1__click__rank__seed1 | 0.3 | 0 | 0 | 0 |
| E1__click__rank__seed2 | 0.6 | 0 | 0 | 0 |
| E1__click__augment__seed0 | 0.3 | 0 | 0 | 0 |
| E1__click__augment__seed1 | 0.2 | 0 | 0 | 0 |
| E1__click__augment__seed2 | 0.2 | 0 | 0 | 0 |
| E2__click__c_parameter_matched__seed0 | 0.2 | 0 | 0 | 0 |
| E2__click__c_parameter_matched__seed1 | 0.1 | 0 | 0 | 0 |
| E2__click__c_parameter_matched__seed2 | 0.3 | 0 | 0 | 0 |
| E2__click__d_shuffled__seed0 | 0.2 | 0 | 0 | 0 |
| E2__click__d_shuffled__seed1 | 0.2 | 0 | 0 | 0 |
| E2__click__d_shuffled__seed2 | 0.2 | 0 | 0 | 0 |

- Validation-selected thresholds and repeatedly observed development population; not final-test generalization.
- E1 all nine original checkpoint transforms replayed, but only identity per-point original arrays are supplied for old/new comparison.
- Matched raw-trained transformed baselines are not invented; these controls alone do not establish paired E1 robustness gains.
- Parameter-matched no-DINO has 15045 parameters versus DINO 15009 (36 more), a near match rather than exact equality.
- Shuffled DINO preserves trained shuffle mechanism and train-only PCA; no checkpoint configuration is changed.
- Bootstrap averages targets within objects and fixed seeds within objects first; resamples objects within categories, retaining equal category weights. Intervals exclude model-selection and seed-sampling uncertainty.
