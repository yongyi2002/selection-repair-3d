# PointNet++ real+DINO: fixed-protocol E5 follow-up

**The current E5 interpretation leads with the [continuous-metric and tolerance-sensitivity report](../e5-sensitivity/README.md). The original strict-success table below remains unchanged evidence.**

The small-network and raw/smoothing/Point-SAM E5 evaluations were already complete. This follow-up adds only the six PointNet++ real+DINO runs (text/click, seeds 0/1/2). It does not designate PointNet++ as the main model. No training, AWS execution or final-test evaluation occurred here.

Operators and success criteria are unchanged: stretch 1.2; bend 20 degrees; the original Y-up bbox-bottom pivot and object-height span; completion [0.8,1.2], target NRMSE <=0.5, background RMS <=0.002 times height. The same stored 2,048-point order and GT targets are verified against the previous E5 inputs.

Hard weights use each run's already frozen validation-IoU threshold; soft weights use unchanged probabilities. No threshold is selected from these edit results. Baseline numbers and records are reused without recomputing baseline geometry.

| Protocol | Seed | Frozen PointNet++ threshold |
|---|---:|---:|
| text | 0 | 0.3 |
| text | 1 | 0.3 |
| text | 2 | 0.3 |
| click | 0 | 0.5 |
| click | 1 | 0.4 |
| click | 2 | 0.4 |

## text

### stretch/soft

| Method | Success (%) | Object CI (%) | Seed SD (pp) | Completion | Target NRMSE | Background RMS/height (%) | Empty (%) | Failed background (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| raw | 0.667 | [0.000,1.667] | n/a | 0.582 | 0.540 | 4.976 | 0.000 | 93.948 |
| smooth16 | 0.667 | [0.000,1.667] | n/a | 0.663 | 0.392 | 5.320 | 0.000 | 98.679 |
| pointsam_mask | 0.000 | [0.000,0.000] | n/a | 0.560 | 0.461 | 4.809 | 0.000 | 100.000 |
| repair_main | 2.532 | [0.198,5.754] | 0.835 | 0.535 | 0.516 | 3.302 | 0.000 | 94.690 |
| repair_pointnet2 | 1.433 | [0.198,2.766] | 1.935 | 0.550 | 0.493 | 3.312 | 0.000 | 98.012 |

| PointNet++ minus comparison | Success delta (pp) | Paired object CI (pp) |
|---|---:|---|
| raw | 0.766 | [-0.567,2.198] |
| smooth16 | 0.766 | [-0.567,2.198] |
| pointsam_mask | 1.433 | [0.198,2.766] |
| repair_main | -1.099 | [-3.409,0.222] |

| Category | PointNet++ success (%) | Small success (%) | Point-SAM success (%) | Objects |
|---|---:|---:|---:|---:|
| Bookcase | 0.000 | 0.000 | 0.000 | 5 |
| Chair | 0.000 | 0.000 | 0.000 | 14 |
| Lamp | 1.333 | 0.667 | 0.000 | 10 |
| Mug | 6.667 | 13.333 | 0.000 | 5 |
| Sofa | 0.000 | 0.000 | 0.000 | 7 |
| Table | 0.595 | 1.190 | 0.000 | 14 |
### stretch/hard

| Method | Success (%) | Object CI (%) | Seed SD (pp) | Completion | Target NRMSE | Background RMS/height (%) | Empty (%) | Failed background (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| raw | 2.280 | [0.631,4.298] | n/a | 0.590 | 0.571 | 5.227 | 0.000 | 92.633 |
| smooth16 | 3.579 | [1.000,7.258] | n/a | 0.701 | 0.425 | 6.011 | 0.000 | 92.131 |
| pointsam_mask | 0.750 | [0.000,1.752] | n/a | 0.617 | 0.492 | 5.850 | 1.098 | 96.843 |
| repair_main | 4.274 | [1.052,7.881] | 1.149 | 0.700 | 0.442 | 5.407 | 0.000 | 93.429 |
| repair_pointnet2 | 1.798 | [0.413,3.584] | 1.195 | 0.701 | 0.423 | 5.140 | 0.111 | 95.399 |

| PointNet++ minus comparison | Success delta (pp) | Paired object CI (pp) |
|---|---:|---|
| raw | -0.482 | [-2.238,1.190] |
| smooth16 | -1.782 | [-4.282,0.063] |
| pointsam_mask | 1.048 | [-0.477,2.869] |
| repair_main | -2.476 | [-5.175,0.128] |

| Category | PointNet++ success (%) | Small success (%) | Point-SAM success (%) | Objects |
|---|---:|---:|---:|---:|
| Bookcase | 0.000 | 0.000 | 0.000 | 5 |
| Chair | 0.476 | 0.000 | 0.000 | 14 |
| Lamp | 4.000 | 6.000 | 4.500 | 10 |
| Mug | 3.333 | 16.667 | 0.000 | 5 |
| Sofa | 0.000 | 0.000 | 0.000 | 7 |
| Table | 2.976 | 2.976 | 0.000 | 14 |
### bend/soft

| Method | Success (%) | Object CI (%) | Seed SD (pp) | Completion | Target NRMSE | Background RMS/height (%) | Empty (%) | Failed background (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| raw | 0.667 | [0.000,1.667] | n/a | 0.592 | 0.526 | 8.289 | 0.000 | 93.948 |
| smooth16 | 0.667 | [0.000,1.667] | n/a | 0.666 | 0.385 | 8.821 | 0.000 | 98.282 |
| pointsam_mask | 0.000 | [0.000,0.000] | n/a | 0.559 | 0.461 | 7.709 | 0.000 | 99.868 |
| repair_main | 2.390 | [0.111,5.667] | 0.855 | 0.538 | 0.512 | 5.433 | 0.000 | 95.331 |
| repair_pointnet2 | 1.390 | [0.113,2.723] | 1.973 | 0.553 | 0.489 | 5.428 | 0.000 | 97.998 |

| PointNet++ minus comparison | Success delta (pp) | Paired object CI (pp) |
|---|---:|---|
| raw | 0.723 | [-0.610,2.111] |
| smooth16 | 0.723 | [-0.610,2.111] |
| pointsam_mask | 1.390 | [0.113,2.723] |
| repair_main | -1.000 | [-3.333,0.222] |

| Category | PointNet++ success (%) | Small success (%) | Point-SAM success (%) | Objects |
|---|---:|---:|---:|---:|
| Bookcase | 0.000 | 0.000 | 0.000 | 5 |
| Chair | 0.340 | 0.340 | 0.000 | 14 |
| Lamp | 1.333 | 0.667 | 0.000 | 10 |
| Mug | 6.667 | 13.333 | 0.000 | 5 |
| Sofa | 0.000 | 0.000 | 0.000 | 7 |
| Table | 0.000 | 0.000 | 0.000 | 14 |
### bend/hard

| Method | Success (%) | Object CI (%) | Seed SD (pp) | Completion | Target NRMSE | Background RMS/height (%) | Empty (%) | Failed background (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| raw | 1.446 | [0.149,3.006] | n/a | 0.601 | 0.558 | 8.683 | 0.000 | 92.236 |
| smooth16 | 3.579 | [1.000,7.258] | n/a | 0.707 | 0.415 | 9.976 | 0.000 | 92.131 |
| pointsam_mask | 0.750 | [0.000,1.752] | n/a | 0.615 | 0.492 | 9.369 | 1.098 | 96.843 |
| repair_main | 4.274 | [1.052,7.881] | 1.149 | 0.705 | 0.437 | 8.902 | 0.000 | 93.429 |
| repair_pointnet2 | 1.854 | [0.413,3.627] | 1.138 | 0.704 | 0.417 | 8.398 | 0.111 | 95.342 |

| PointNet++ minus comparison | Success delta (pp) | Paired object CI (pp) |
|---|---:|---|
| raw | 0.408 | [-0.736,1.767] |
| smooth16 | -1.725 | [-4.254,0.113] |
| pointsam_mask | 1.104 | [-0.421,2.909] |
| repair_main | -2.420 | [-5.096,0.184] |

| Category | PointNet++ success (%) | Small success (%) | Point-SAM success (%) | Objects |
|---|---:|---:|---:|---:|
| Bookcase | 0.000 | 0.000 | 0.000 | 5 |
| Chair | 0.816 | 0.000 | 0.000 | 14 |
| Lamp | 4.000 | 6.000 | 4.500 | 10 |
| Mug | 3.333 | 16.667 | 0.000 | 5 |
| Sofa | 0.000 | 0.000 | 0.000 | 7 |
| Table | 2.976 | 2.976 | 0.000 | 14 |

### Descriptive findings

- soft: PointNet++ success is 1.433% for stretch and 1.390% for bend; differences from the existing small network are -1.099 and -1.000 percentage points.
- hard: PointNet++ success is 1.798% for stretch and 1.854% for bend; differences from the existing small network are -2.476 and -2.420 percentage points.

## click

### stretch/soft

| Method | Success (%) | Object CI (%) | Seed SD (pp) | Completion | Target NRMSE | Background RMS/height (%) | Empty (%) | Failed background (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| raw | 0.387 | [0.000,0.923] | n/a | 0.403 | 0.755 | 1.844 | 0.000 | 51.786 |
| smooth16 | 2.892 | [1.440,4.563] | n/a | 0.702 | 0.419 | 3.527 | 0.000 | 82.099 |
| pointsam_mask | 1.389 | [0.519,2.442] | n/a | 0.833 | 0.224 | 3.323 | 0.000 | 93.336 |
| repair_main | 6.123 | [2.755,9.538] | 1.547 | 0.636 | 0.457 | 2.319 | 0.000 | 89.715 |
| repair_pointnet2 | 5.827 | [2.594,9.343] | 0.988 | 0.723 | 0.361 | 2.116 | 0.000 | 92.020 |

| PointNet++ minus comparison | Success delta (pp) | Paired object CI (pp) |
|---|---:|---|
| raw | 5.440 | [2.151,8.969] |
| smooth16 | 2.934 | [-0.364,6.319] |
| pointsam_mask | 4.438 | [1.082,8.060] |
| repair_main | -0.297 | [-4.450,3.623] |

| Category | PointNet++ success (%) | Small success (%) | Point-SAM success (%) | Objects |
|---|---:|---:|---:|---:|
| Bookcase | 0.635 | 2.804 | 0.000 | 5 |
| Chair | 7.676 | 5.926 | 3.475 | 14 |
| Lamp | 7.416 | 2.645 | 3.667 | 10 |
| Mug | 16.667 | 23.333 | 0.000 | 5 |
| Sofa | 0.000 | 0.000 | 0.000 | 7 |
| Table | 2.566 | 2.029 | 1.190 | 14 |
### stretch/hard

| Method | Success (%) | Object CI (%) | Seed SD (pp) | Completion | Target NRMSE | Background RMS/height (%) | Empty (%) | Failed background (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| raw | 0.000 | [0.000,0.000] | n/a | 0.426 | 0.746 | 2.055 | 0.000 | 64.287 |
| smooth16 | 2.493 | [1.035,4.155] | n/a | 0.785 | 0.376 | 3.913 | 0.153 | 85.677 |
| pointsam_mask | 4.938 | [2.020,8.716] | n/a | 0.808 | 0.335 | 2.938 | 0.000 | 85.105 |
| repair_main | 6.675 | [3.136,10.244] | 0.664 | 0.721 | 0.434 | 3.250 | 0.496 | 89.768 |
| repair_pointnet2 | 5.815 | [2.493,9.420] | 0.906 | 0.770 | 0.366 | 2.565 | 0.909 | 90.058 |

| PointNet++ minus comparison | Success delta (pp) | Paired object CI (pp) |
|---|---:|---|
| raw | 5.815 | [2.493,9.420] |
| smooth16 | 3.322 | [0.130,6.750] |
| pointsam_mask | 0.877 | [-4.709,5.913] |
| repair_main | -0.860 | [-5.113,3.170] |

| Category | PointNet++ success (%) | Small success (%) | Point-SAM success (%) | Objects |
|---|---:|---:|---:|---:|
| Bookcase | 0.317 | 2.222 | 0.000 | 5 |
| Chair | 6.409 | 7.388 | 5.800 | 14 |
| Lamp | 9.194 | 4.204 | 6.667 | 10 |
| Mug | 16.667 | 23.333 | 10.000 | 5 |
| Sofa | 0.000 | 0.000 | 2.857 | 7 |
| Table | 2.302 | 2.902 | 4.306 | 14 |
### bend/soft

| Method | Success (%) | Object CI (%) | Seed SD (pp) | Completion | Target NRMSE | Background RMS/height (%) | Empty (%) | Failed background (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| raw | 0.720 | [0.000,1.589] | n/a | 0.410 | 0.748 | 2.999 | 0.000 | 53.098 |
| smooth16 | 2.425 | [0.880,4.135] | n/a | 0.705 | 0.413 | 5.851 | 0.000 | 82.812 |
| pointsam_mask | 1.896 | [0.848,3.012] | n/a | 0.830 | 0.226 | 5.134 | 0.000 | 92.730 |
| repair_main | 5.525 | [2.529,8.625] | 1.756 | 0.638 | 0.453 | 3.615 | 0.000 | 90.418 |
| repair_pointnet2 | 4.682 | [2.801,6.781] | 1.815 | 0.722 | 0.360 | 3.212 | 0.000 | 92.604 |

| PointNet++ minus comparison | Success delta (pp) | Paired object CI (pp) |
|---|---:|---|
| raw | 3.961 | [2.072,6.035] |
| smooth16 | 2.257 | [0.407,4.077] |
| pointsam_mask | 2.786 | [0.860,4.817] |
| repair_main | -0.844 | [-3.698,2.197] |

| Category | PointNet++ success (%) | Small success (%) | Point-SAM success (%) | Objects |
|---|---:|---:|---:|---:|
| Bookcase | 2.328 | 3.386 | 0.000 | 5 |
| Chair | 8.720 | 7.207 | 5.386 | 14 |
| Lamp | 8.946 | 1.742 | 5.989 | 10 |
| Mug | 6.667 | 20.000 | 0.000 | 5 |
| Sofa | 0.000 | 0.000 | 0.000 | 7 |
| Table | 1.429 | 0.816 | 0.000 | 14 |
### bend/hard

| Method | Success (%) | Object CI (%) | Seed SD (pp) | Completion | Target NRMSE | Background RMS/height (%) | Empty (%) | Failed background (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| raw | 0.571 | [0.000,1.381] | n/a | 0.435 | 0.739 | 3.335 | 0.000 | 62.191 |
| smooth16 | 4.442 | [2.527,6.657] | n/a | 0.793 | 0.366 | 6.484 | 0.153 | 83.569 |
| pointsam_mask | 5.300 | [2.276,9.097] | n/a | 0.802 | 0.339 | 4.418 | 0.000 | 83.498 |
| repair_main | 8.165 | [4.493,11.895] | 0.651 | 0.724 | 0.428 | 5.037 | 0.496 | 87.219 |
| repair_pointnet2 | 7.734 | [4.406,11.377] | 0.811 | 0.769 | 0.365 | 3.890 | 0.909 | 87.865 |

| PointNet++ minus comparison | Success delta (pp) | Paired object CI (pp) |
|---|---:|---|
| raw | 7.162 | [3.862,10.795] |
| smooth16 | 3.291 | [0.115,6.655] |
| pointsam_mask | 2.434 | [-3.226,7.476] |
| repair_main | -0.432 | [-4.715,3.534] |

| Category | PointNet++ success (%) | Small success (%) | Point-SAM success (%) | Objects |
|---|---:|---:|---:|---:|
| Bookcase | 4.101 | 6.085 | 1.905 | 5 |
| Chair | 9.303 | 9.409 | 6.905 | 14 |
| Lamp | 14.505 | 7.624 | 6.323 | 10 |
| Mug | 16.667 | 23.333 | 10.000 | 5 |
| Sofa | 0.000 | 0.433 | 2.857 | 7 |
| Table | 1.825 | 2.109 | 3.810 | 14 |

### Descriptive findings

- soft: PointNet++ success is 5.827% for stretch and 4.682% for bend; differences from the existing small network are -0.297 and -0.844 percentage points.
- hard: PointNet++ success is 5.815% for stretch and 7.734% for bend; differences from the existing small network are -0.860 and -0.432 percentage points.

## Boundaries

- This is a new descriptive validation observation using already tuned models and thresholds, not a final-test result or evidence that the main model has been adopted.
- Targets are averaged within objects, three seeds are averaged per object, then objects within categories and categories equally. Bootstrap resamples paired objects within categories; 3 seeds do not become 165 independent objects.
- Empty predictions remain valid failures. Invalid GT/operator cases are separately counted, not silently relabeled successful.
- Imported PointNet++ weights and PCA are checked for artifact consistency, but this script does not run model inference or reproduce training.
- The previous Point-SAM input/CPU portability and possible pretraining-overlap limitations still apply. Baseline threshold selection and all model development reused this validation set.
- These displacement proxies do not establish mesh connectivity, topology, collision freedom or natural editing. GT success only checks operator/metric correctness.

GT controls: 1398/1398 unique protocol/target/operator checks, exactly matching the existing E5 controls; 55 independent objects.

Per-target records, per-seed scores, per-category results, full mean/CI tables, input hashes and paired differences are retained in JSON.
