# Independent saved-output audit

**PASS.** Verified the downloaded AWS archive, all 1,244 output-file hashes, all eight source bindings, all 1,240 frozen input-file hashes, and the unique `started → finished` log.

All 620 prediction arrays are float32, finite and in [0,1], with the complete 155-object coverage in each method/protocol arm. All point, target-order, raw-prompt and visibility sidecar bindings match the original frozen inputs. The saved 3,644 target records exactly match independently rescored saved probabilities (IoU, precision, recall; maximum absolute difference 0). No segmentation, inference or new test was run.

Per-object, per-category and category-macro means were independently reaggregated from saved records for both new baselines and all frozen comparison arms. Maximum differences are recorded in `AUDIT.json`; all are below 1e-14. Paired mean differences agree with the reported arm means. Bootstrap intervals were not independently resampled.

This audit verifies delivered evidence rather than separately inspecting the AWS host.
