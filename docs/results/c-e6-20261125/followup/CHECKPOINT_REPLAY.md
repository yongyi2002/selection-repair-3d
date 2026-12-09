# Follow-up: strict replay of all 36 checkpoints

All 18 PointNet++ and 18 B small-network checkpoints were loaded with `torch.load(weights_only=True)`, strictly applied to their frozen model architectures, and evaluated on the same 55 seen-validation objects. Original PCA, feature scale, target/point order, and output thresholds were retained. No training, threshold selection, PCA fitting, or final-test array access occurred.

Replay environment: `{'python': '3.12.14', 'platform': 'macOS-26.5.1-arm64-arm-64bit', 'machine': 'arm64', 'torch': '2.15.0', 'numpy': '2.3.5', 'scipy': '1.18.1', 'device': 'cpu', 'threads': 4}`. Source training environment is recorded for each run in `preflight.json`.

Arrays replayed: **1980**. File-byte-identical arrays: **990**. Maximum absolute probability difference: **1.90734863281e-06**. Frozen-threshold point classifications changed: **1**.

Numerical differences are retained as cross-environment observations; this audit does not silently overwrite original predictions or reinterpret small probability differences as guaranteed identical masks. Seen-validation scores remain development results. Training execution is not independently repeated.

| Protocol | Backbone | Arm | Seed | Threshold | Original IoU | Replay IoU | Max probability error | Changed mask bits | Seconds |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| text | pointnet2 | b_dino | 0 | 0.3 | 0.412610368 | 0.412610368 | 9.54e-07 | 0 | 2.22 |
| text | small | b_dino | 0 | 0.2 | 0.416540832 | 0.416540832 | 0 | 0 | 0.48 |
| text | pointnet2 | b_dino | 1 | 0.3 | 0.430754188 | 0.430754188 | 7.75e-07 | 0 | 2.13 |
| text | small | b_dino | 1 | 0.3 | 0.421828827 | 0.421828827 | 0 | 0 | 0.51 |
| text | pointnet2 | b_dino | 2 | 0.3 | 0.424704343 | 0.424704343 | 8.94e-07 | 0 | 2.12 |
| text | small | b_dino | 2 | 0.3 | 0.436810807 | 0.436810807 | 0 | 0 | 0.49 |
| text | pointnet2 | a_no_dino | 0 | 0.4 | 0.424676455 | 0.424676455 | 7.45e-07 | 0 | 1.91 |
| text | small | a_no_dino | 0 | 0.4 | 0.400359313 | 0.400359313 | 0 | 0 | 0.33 |
| text | pointnet2 | a_no_dino | 1 | 0.3 | 0.425167323 | 0.425167323 | 3.87e-07 | 0 | 1.92 |
| text | small | a_no_dino | 1 | 0.3 | 0.404246267 | 0.404246267 | 0 | 0 | 0.33 |
| text | pointnet2 | a_no_dino | 2 | 0.3 | 0.413162177 | 0.413161246 | 3.28e-07 | 1 | 1.91 |
| text | small | a_no_dino | 2 | 0.4 | 0.387727954 | 0.387727954 | 0 | 0 | 0.33 |
| text | pointnet2 | sim | 0 | 0.2 | 0.375403138 | 0.375403138 | 5.66e-07 | 0 | 1.93 |
| text | small | sim | 0 | 0.3 | 0.385389275 | 0.385389275 | 0 | 0 | 0.33 |
| text | pointnet2 | sim | 1 | 0.4 | 0.379656462 | 0.379656462 | 6.56e-07 | 0 | 1.93 |
| text | small | sim | 1 | 0.3 | 0.388100624 | 0.388100624 | 0 | 0 | 0.33 |
| text | pointnet2 | sim | 2 | 0.3 | 0.375099929 | 0.375099929 | 6.56e-07 | 0 | 1.91 |
| text | small | sim | 2 | 0.4 | 0.374230280 | 0.374230280 | 0 | 0 | 0.34 |
| click | pointnet2 | b_dino | 0 | 0.5 | 0.557270033 | 0.557270033 | 1.91e-06 | 0 | 3.85 |
| click | small | b_dino | 0 | 0.4 | 0.497196705 | 0.497196705 | 0 | 0 | 0.64 |
| click | pointnet2 | b_dino | 1 | 0.4 | 0.527432084 | 0.527432084 | 1.1e-06 | 0 | 3.73 |
| click | small | b_dino | 1 | 0.2 | 0.499633993 | 0.499633993 | 0 | 0 | 0.65 |
| click | pointnet2 | b_dino | 2 | 0.4 | 0.555116779 | 0.555116779 | 1.79e-06 | 0 | 3.75 |
| click | small | b_dino | 2 | 0.4 | 0.510937356 | 0.510937356 | 0 | 0 | 0.66 |
| click | pointnet2 | a_no_dino | 0 | 0.2 | 0.481333858 | 0.481333858 | 4.17e-07 | 0 | 3.45 |
| click | small | a_no_dino | 0 | 0.2 | 0.480434184 | 0.480434184 | 0 | 0 | 0.47 |
| click | pointnet2 | a_no_dino | 1 | 0.1 | 0.492137956 | 0.492137956 | 4.77e-07 | 0 | 3.50 |
| click | small | a_no_dino | 1 | 0.2 | 0.480177969 | 0.480177969 | 0 | 0 | 0.48 |
| click | pointnet2 | a_no_dino | 2 | 0.2 | 0.491457825 | 0.491457825 | 4.77e-07 | 0 | 3.44 |
| click | small | a_no_dino | 2 | 0.2 | 0.479161325 | 0.479161325 | 0 | 0 | 0.47 |
| click | pointnet2 | sim | 0 | 0.1 | 0.475802679 | 0.475802679 | 5.66e-07 | 0 | 3.43 |
| click | small | sim | 0 | 0.2 | 0.474232457 | 0.474232457 | 0 | 0 | 0.47 |
| click | pointnet2 | sim | 1 | 0.1 | 0.494742225 | 0.494742225 | 8.64e-07 | 0 | 3.43 |
| click | small | sim | 1 | 0.2 | 0.484395208 | 0.484395208 | 0 | 0 | 0.48 |
| click | pointnet2 | sim | 2 | 0.2 | 0.488106208 | 0.488106208 | 6.26e-07 | 0 | 3.46 |
| click | small | sim | 2 | 0.3 | 0.478664630 | 0.478664630 | 0 | 0 | 0.47 |

Evidence: `audit.json`, `preflight.json`, `run_summary.json`, `array_comparisons.json`, `execution.jsonl`, and each `runs/<run_id>/{checkpoint_load,comparison,target_comparisons,input_hashes}.json`. Each run also preserves newly generated `val/identity/` probability arrays, export metadata, and metrics.
