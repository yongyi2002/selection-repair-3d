# Synthetic test-interface rehearsal

This is not final-test evaluation. Two seen-validation object copies were relabeled as test; one category was artificially marked unseen. Seed-0 real+DINO text/small and click/PointNet++ checkpoints were copied with only the top-level manifest binding changed. Model tensors, original config, thresholds and PCA files remain identical. Original checkpoints and B source files were not changed.

The original B CLI ran through argparse/runpy in separate processes. A temporary logger wrapper adds synthetic provenance and directs entries to the dedicated shared synthetic log. C used its explicit synthetic test CLI, evaluated raw/smoothing/model predictions and reported segmentation and E5 edits separately for synthetic seen/unseen groups. Four B/C log entries completed; the production log was unchanged.

The 20 bootstrap draws are an interface smoke check, not a statistical experiment. Inspect SUMMARY.json, synthetic_test_run_log.jsonl, per-command logs, synthetic checkpoint provenance and B/C outputs. Do not merge these scores into project test results.
