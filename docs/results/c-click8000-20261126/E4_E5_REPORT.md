# Click 8000-update E4/E5 follow-up

**Seen-validation development only; no new training, inference, threshold search or final-test access.**

The team adopted 8000 updates after inspecting additional validation evidence. This is a post-hoc team decision, not the result of the earlier stopping rule. Text and the historical 4000-versus-4000 backbone study are unchanged. A owns E7; this report evaluates the adopted click main models and does not choose an E7 configuration.

Raw, smoothing and Point-SAM retain thresholds 0.1, 0.3 and 0.7. Each learned model retains its recorded validation-IoU threshold. No threshold or tolerance is selected from the edit results. Stretch 1.2 and bend 20 degrees, Y-up bbox-bottom pivot, object-height span, completion [0.8,1.2], target NRMSE ≤0.5 and background RMS ≤0.002×height are unchanged.

## E4: segmentation

| Method | IoU (%) | 95% object CI | Seed SD (pp) | Precision (%) | Recall (%) |
|---|---:|---|---:|---:|---:|
| Raw | 31.154 | [29.025, 33.370] | n/a | 68.338 | 42.310 |
| Smooth-16 | 46.248 | [42.756, 49.717] | n/a | 59.302 | 78.036 |
| Point-SAM | 52.244 | [47.707, 56.929] | n/a | 62.465 | 80.889 |
| Small / 4000 | 50.259 | [46.432, 53.944] | 0.733 | 61.010 | 71.758 |
| PointNet++ / 4000 | 54.661 | [50.868, 58.216] | 1.664 | 64.264 | 76.253 |
| PointNet++ / 8000 | 55.292 | [51.534, 59.002] | 1.032 | 63.316 | 78.538 |

| 8000 minus comparison | IoU difference (pp) | Paired 95% object CI |
|---|---:|---|
| Raw | +24.138 | [21.494, 26.740] |
| Smooth-16 | +9.044 | [6.464, 11.381] |
| Point-SAM | +3.048 | [-2.184, 7.687] |
| Small / 4000 | +5.033 | [3.299, 6.703] |
| PointNet++ / 4000 | +0.631 | [-0.882, 1.953] |

| Model | Seed | Frozen output threshold |
|---|---:|---:|
| PointNet++ / 4000 | 0 | 0.5 |
| PointNet++ / 8000 | 0 | 0.4 |
| PointNet++ / 4000 | 1 | 0.4 |
| PointNet++ / 8000 | 1 | 0.3 |
| PointNet++ / 4000 | 2 | 0.4 |
| PointNet++ / 8000 | 2 | 0.2 |

| Category | Objects | Raw IoU | Smooth IoU | Point-SAM IoU | Small 4000 IoU | PN++ 4000 IoU | PN++ 8000 IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bookcase | 5 | 25.842 | 30.816 | 44.117 | 33.345 | 31.864 | 34.144 |
| Chair | 14 | 31.417 | 43.757 | 51.981 | 45.910 | 50.323 | 51.518 |
| Lamp | 10 | 31.150 | 52.320 | 60.835 | 48.825 | 63.246 | 64.463 |
| Mug | 5 | 31.139 | 58.317 | 56.628 | 80.784 | 81.593 | 78.393 |
| Sofa | 7 | 37.383 | 40.324 | 44.985 | 40.715 | 46.671 | 48.257 |
| Table | 14 | 29.992 | 51.954 | 54.917 | 51.976 | 54.267 | 54.977 |

## E5: unchanged strict success criterion

| Operator / weights | Method | Success (%) | 95% object CI | Completion | Target NRMSE | BG RMS / height (%) |
|---|---|---:|---|---:|---:|---:|
| stretch/hard | Raw | 0.000 | [0.000, 0.000] | 0.4260 | 0.7463 | 2.0552 |
| stretch/hard | Smooth-16 | 2.493 | [1.035, 4.155] | 0.7854 | 0.3755 | 3.9127 |
| stretch/hard | Point-SAM | 4.938 | [2.020, 8.716] | 0.8084 | 0.3351 | 2.9376 |
| stretch/hard | Small / 4000 | 6.675 | [3.136, 10.244] | 0.7211 | 0.4340 | 3.2497 |
| stretch/hard | PointNet++ / 4000 | 5.815 | [2.493, 9.420] | 0.7701 | 0.3664 | 2.5651 |
| stretch/hard | PointNet++ / 8000 | 6.340 | [4.171, 8.573] | 0.7954 | 0.3396 | 2.7060 |
| stretch/soft | Raw | 0.387 | [0.000, 0.923] | 0.4032 | 0.7545 | 1.8444 |
| stretch/soft | Smooth-16 | 2.892 | [1.440, 4.563] | 0.7021 | 0.4188 | 3.5267 |
| stretch/soft | Point-SAM | 1.389 | [0.519, 2.442] | 0.8333 | 0.2243 | 3.3229 |
| stretch/soft | Small / 4000 | 6.123 | [2.755, 9.538] | 0.6362 | 0.4571 | 2.3189 |
| stretch/soft | PointNet++ / 4000 | 5.827 | [2.594, 9.343] | 0.7225 | 0.3615 | 2.1159 |
| stretch/soft | PointNet++ / 8000 | 7.018 | [4.602, 9.491] | 0.7222 | 0.3700 | 1.9915 |
| bend/hard | Raw | 0.571 | [0.000, 1.381] | 0.4347 | 0.7393 | 3.3347 |
| bend/hard | Smooth-16 | 4.442 | [2.527, 6.657] | 0.7927 | 0.3659 | 6.4837 |
| bend/hard | Point-SAM | 5.300 | [2.276, 9.097] | 0.8021 | 0.3389 | 4.4181 |
| bend/hard | Small / 4000 | 8.165 | [4.493, 11.895] | 0.7244 | 0.4284 | 5.0367 |
| bend/hard | PointNet++ / 4000 | 7.734 | [4.406, 11.377] | 0.7689 | 0.3652 | 3.8904 |
| bend/hard | PointNet++ / 8000 | 8.415 | [5.955, 10.907] | 0.7943 | 0.3375 | 4.1503 |
| bend/soft | Raw | 0.720 | [0.000, 1.589] | 0.4104 | 0.7483 | 2.9990 |
| bend/soft | Smooth-16 | 2.425 | [0.880, 4.135] | 0.7047 | 0.4125 | 5.8508 |
| bend/soft | Point-SAM | 1.896 | [0.848, 3.012] | 0.8299 | 0.2257 | 5.1337 |
| bend/soft | Small / 4000 | 5.525 | [2.529, 8.625] | 0.6377 | 0.4531 | 3.6150 |
| bend/soft | PointNet++ / 4000 | 4.682 | [2.801, 6.781] | 0.7219 | 0.3601 | 3.2122 |
| bend/soft | PointNet++ / 8000 | 7.022 | [4.781, 9.405] | 0.7211 | 0.3683 | 3.0304 |

All hard/soft paired differences for success, continuous metrics and the five fixed tolerances are in paired.csv and summary.json. Complete tolerance curves are exploratory: τ ∈ {0.002, 0.005, 0.01, 0.02, 0.05}; the original τ=0.002 results remain the strict primary edit score. Empty predictions remain failures; invalid GT/operator cases are counted separately.

## Boundaries

- All methods share 55 validation objects and 460 click targets. Targets are averaged within objects, learned seeds within objects, objects within categories, then categories equally. Deterministic baselines are counted once.
- Intervals use 5000 category-stratified paired-object/bootstrap draws. They condition on the frozen seeds, model and thresholds; they do not include seed uncertainty or remove validation-selection optimism. All requested comparisons/tolerances are retained without multiple-comparison correction.
- The 8000 models and historical 4000 models were trained on different hosts. Their difference is descriptive and does not isolate update count from execution environment. Small-versus-PointNet++ comparisons also differ in capacity and update budget.
- Point-SAM preprocessing and potential pretraining overlap remain limitations. No pretrained checkpoint deduplication claim is made.
- These are point-displacement proxies, not evidence of mesh connectivity, collision freedom, topology preservation or natural deformation.
- Historical records and source predictions were rehashed and left unchanged. Only new main-model edit outcomes were generated; no model inference was repeated by this script.

GT controls: 920/920 matching historical checks.

Artifacts: summary.json, records.json, segmentation.csv, continuous.csv, sensitivity.csv, paired.csv, three PNG figures, and source provenance.
