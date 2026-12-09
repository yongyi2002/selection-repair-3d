# Supplementary test: segment-then-vote baselines

Post-freeze supplementary evaluation requested after the original test results were known. This batch computes two new segment-vote methods on the original held-out objects. Previously frozen Raw, Smooth16, Point-SAM and repair-network scores are reused only for comparisons.

The repair model exceeds geometric voting on seen text (+6.45 pp, 95% CI [2.30, 10.82]) and on seen/unseen click (+11.34 [8.97, 13.69] / +7.50 [5.77, 9.31] pp). On unseen text its mean is lower (−1.14 pp, [−2.47, 0.09]); this interval crosses zero. Geometric voting improves on Raw in all four groups but shows no clear improvement over Smooth16: text-seen means are almost identical, while the other three intervals favor Smooth16. GT-instance voting is a separate oracle diagnostic.

## Execution and fixed settings

- Execution commit: `14802663ed9a1e37dde2a9388ebfc690a598eb93`; source checkout clean.
- AWS runtime: Linux-6.1.190-237.442.amzn2023.x86_64-x86_64-with-glibc2.34; Python `3.12.16`, NumPy `1.26.4`, SciPy `1.15.3`.
- Duration: 46.56 seconds (0.78 minutes). One `started → finished` batch, exit code 0, at 2026-12-09 00:33:26–00:34:13 UTC (2026-12-08, America/New_York).
- Execution tag: [`supplement-segvote-user-direct-2026-12-08-v1`](https://github.com/yongyi2002/selection-repair/tree/supplement-segvote-user-direct-2026-12-08-v1). Original `freeze-2026-11-28` and its outputs are unchanged.
- The registered logical job path resolves into temporary CloudShell storage because home storage was low. Results were downloaded and their hashes checked locally. The public preflight omits AWS account identifiers; its original hash is retained.
- Authorization: direct user instruction "别演练了直接跑啊！"; the additional AWS seen-val rehearsal was explicitly skipped. Existing complete local seen-val evidence was retained. No A/B confirmation is inferred.
- Coverage: 155 objects (55 seen, 100 unseen), 674 text targets and 1,148 click targets; 620 newly generated probability arrays and 3,644 newly scored method-target records.
- Geometric partition: k=16 including self, minimum component size 8, normal angle 10°, curvature cutoff 0.1; the preselected geometry parameters are unchanged.
- Fixed output thresholds (text / click): geometry 0.5 / 0.3; oracle 0.6 / 0.4. No test threshold calibration or model training.
- Segment score: mean raw prompt probability over visible points; segments with no visible points receive zero.

## Category-macro IoU (%)

| Method | Text seen | Text unseen | Click seen | Click unseen |
|---|---:|---:|---:|---:|
| Raw prompt | 42.02 | 25.78 | 31.75 | 29.59 |
| Smooth16 | 45.54 | 28.68 | 51.63 | 39.21 |
| Geometric segment voting | 45.55 | 27.31 | 48.34 | 34.13 |
| Point-SAM | 38.09 | 25.82 | 57.05 | 40.12 |
| Repair network | 52.00 | 26.17 | 59.69 | 41.63 |
| GT-instance voting (oracle diagnostic) | 58.77 | 36.13 | 69.28 | 61.41 |

Means use target → object → category aggregation, with equal category weights. Repair seeds 0/1/2 are averaged within each object before bootstrap; deterministic baselines have one run. Point-SAM ordering is descriptive mean ordering only, not a paired advantage.

GT-instance voting uses annotated instance partitions and is reported separately as an oracle diagnostic. It is not a deployable baseline or a strict performance upper bound.

## Paired IoU contrasts (percentage points)

Positive values favor the first named method. Intervals are the saved 95% paired, within-category object-bootstrap intervals (5,000 draws; seed 20261125). They condition on the fixed settings and selected checkpoints; they do not account for the earlier method-selection process.

| Contrast | Text seen | Text unseen | Click seen | Click unseen |
|---|---:|---:|---:|---:|
| segvote-raw | +3.53 [+1.18, +6.07] | +1.53 [+0.53, +2.52] | +16.59 [+12.96, +20.19] | +4.53 [+1.75, +7.44] |
| segvote-smooth16 | +0.02 [-1.11, +1.24] | -1.38 [-2.06, -0.71] | -3.28 [-5.44, -1.07] | -5.08 [-6.86, -3.25] |
| main-segvote | +6.45 [+2.30, +10.82] | -1.14 [-2.47, +0.09] | +11.34 [+8.97, +13.69] | +7.50 [+5.77, +9.31] |
| segvote_oracle-segvote | +13.22 [+9.65, +17.36] | +8.82 [+6.66, +10.92] | +20.93 [+17.51, +24.05] | +27.28 [+23.25, +31.34] |
| segvote_oracle-main | +6.77 [+4.02, +9.74] | +9.97 [+7.81, +12.09] | +9.59 [+5.97, +12.91] | +19.78 [+16.48, +23.14] |

## Eight-category results

Each category cell averages target means within objects, then objects within the category. The repair-network cell additionally averages the three registered training seeds per object.

### Text protocol — IoU (%)

| Category | Group | Objects | Raw prompt | Smooth16 | Geometric segment voting | Point-SAM | Repair network | GT-instance voting (oracle diagnostic) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Bookcase | seen | 5 | 49.50 | 52.46 | 56.80 | 29.10 | 52.29 | 60.90 |
| Chair | seen | 14 | 38.56 | 40.54 | 38.44 | 38.34 | 41.96 | 48.40 |
| Lamp | seen | 10 | 38.70 | 47.27 | 50.85 | 43.61 | 48.87 | 54.89 |
| Mug | seen | 5 | 49.77 | 55.79 | 53.63 | 43.94 | 87.88 | 96.37 |
| Sofa | seen | 7 | 20.97 | 20.94 | 19.53 | 22.68 | 22.91 | 28.59 |
| Table | seen | 14 | 54.61 | 56.22 | 54.07 | 50.87 | 58.07 | 63.49 |
| Bed | unseen | 50 | 27.22 | 29.10 | 25.19 | 24.57 | 26.72 | 36.79 |
| Guitar | unseen | 50 | 24.34 | 28.27 | 29.42 | 27.08 | 25.62 | 35.47 |

### Click protocol — IoU (%)

| Category | Group | Objects | Raw prompt | Smooth16 | Geometric segment voting | Point-SAM | Repair network | GT-instance voting (oracle diagnostic) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Bookcase | seen | 5 | 26.77 | 51.24 | 51.26 | 65.51 | 52.60 | 62.96 |
| Chair | seen | 14 | 29.05 | 46.96 | 38.59 | 55.04 | 54.23 | 57.82 |
| Lamp | seen | 10 | 30.64 | 53.50 | 59.83 | 66.69 | 61.68 | 76.36 |
| Mug | seen | 5 | 36.71 | 66.83 | 64.18 | 46.24 | 86.07 | 98.53 |
| Sofa | seen | 7 | 38.14 | 43.66 | 34.34 | 50.77 | 52.60 | 64.41 |
| Table | seen | 14 | 29.20 | 47.57 | 41.86 | 58.05 | 50.93 | 55.59 |
| Bed | unseen | 50 | 30.72 | 36.53 | 26.34 | 36.24 | 42.41 | 58.56 |
| Guitar | unseen | 50 | 28.46 | 41.89 | 41.91 | 43.99 | 40.85 | 64.26 |

## Interpretation

- **Text seen:** geometric voting − Smooth16 = +0.02 pp [-1.11, +1.24]; repair − geometric voting = +6.45 pp [+2.30, +10.82].
- **Text unseen:** geometric voting − Smooth16 = -1.38 pp [-2.06, -0.71]; repair − geometric voting = -1.14 pp [-2.47, +0.09].
- **Click seen:** geometric voting − Smooth16 = -3.28 pp [-5.44, -1.07]; repair − geometric voting = +11.34 pp [+8.97, +13.69].
- **Click unseen:** geometric voting − Smooth16 = -5.08 pp [-6.86, -3.25]; repair − geometric voting = +7.50 pp [+5.77, +9.31].

These contrasts address this particular frozen geometric partition and voting rule. They do not compare every possible pretrained or learned 3D segmentation method. The oracle diagnostic jointly changes access to instance boundaries and granularity; it does not isolate the cause of residual repair errors.

## Saved output identities

- `receipt.json`: `82caf6c8fcd1ddf3bbfded9415cc704e5d5e64c222559c355d23af5343f5cf4d`
- `summary.json`: `bf19bf43508cdb7bb0578e81648028abc5097484bc6edeb36d6c97b13377dd37`
- `records.json`: `5198ac1b05ec0d3fc18a51fe21f56d3ead56b6b0489f68968274ac91e1d8d0da`
- `FILES_SHA256.json`: `087d30add600b564146184f851155886b7379687e77a750f5f5958933c4387e9`
- Registered plan: `658d223982e107199502b8cd47fed047f9bb6a09c674b037540bb505fc3856b8`
- Frozen comparison records: `db97183a5cf879cbe3a0d97a57e956313b561a1b5a6554a7248ee6ac7a8c9f40`

This report was generated from saved outputs only. It does not perform inference, segmentation, scoring, bootstrap resampling, or any new test execution.

## Reusable artifacts

- Full new probability arrays and execution evidence: [supplementary AWS result release](https://github.com/yongyi2002/selection-repair/releases/tag/supplement-segvote-user-direct-2026-12-08-v1).
- `method_metrics.csv`: means and intervals for IoU, precision and recall.
- `category_metrics.csv`: all eight categories for both protocols.
- `paired_contrasts.csv`: the five registered paired contrasts.
- `summary.json.gz` / `records.json.gz`: exact saved AWS summaries and new target records, compressed for repository storage.
- `C_SAVED_OUTPUT_AUDIT.json`: independent saved-output verification; it does not run the new method again.

Saved-output audit: all 1,244 output hashes, 1,240 input hashes and 620 probability/order bindings passed. Independent rescoring of the 3,644 target records and reaggregation of all means matched exactly (maximum difference 0); paired mean identities differed by at most 3.06e-16. The audit retained the saved bootstrap intervals without independently resampling them.
