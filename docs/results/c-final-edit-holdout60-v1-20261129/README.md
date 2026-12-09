# Final revision-4 editing evaluation

Completed once-only evaluation on the new held-out population. This report renders registered saved results; it performs no model forward, geometric solve, new comparison, resampling or method selection.

Population: **60 objects, 496 common-valid targets, 222,208 method × condition records**. Target totals already include every object; do not multiply by 60 again.

This is the separate edit-extension holdout of new objects from seen categories. The original selection-repair test was not rerun; this batch is not an unseen-category Q2 experiment.

## Registered decision

- **B-C4, primary: registered_success = false** (copied unchanged from RESULT.json).
  Balanced-error interval wholly below zero: true. Guard worsening detected: target_error, completion_deviation, local_distortion.
- **A-C4, secondary: registered_success = false** (copied unchanged from RESULT.json).
  Balanced-error interval wholly below zero: true. Guard worsening detected: target_error, completion_deviation, local_distortion.

The primary decision remains B−C4. A−C4 is secondary; A−B and C1–C3 are descriptive and cannot replace the registered primary comparison. A lower balanced-error mean alone is not evidence of overall superiority when the registered multi-metric success criterion fails.

## All six methods: category-macro means

Error, deviation and distortion metrics are lower-is-better. Completion has target 1; a signed change in completion is not itself a quality ranking. Values below are display-rounded; CSV files preserve the stored numerical values.

Target/background error are regional RMS position errors relative to the teacher, normalized by drag length; balanced error is their equally weighted average. Far-background displacement measures movement relative to the input beyond the frozen target-distance boundary. Completion deviation is |completion−1|. Local distortion is the frozen relative background-graph-edge length-change proxy; it is not a mesh-connectivity or visual-quality guarantee.

| Method | Role | balanced_error | target_error | far_background_displacement | completion_deviation | local_distortion | completion | background_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C1 | descriptive control | 0.326462 | 0.402108 | 0.105553 | 0.254174 | 0.046089 | 0.745826 | 0.250815 |
| C2 | descriptive control | 0.298817 | 0.267221 | 0.277299 | 0.177595 | 0.013896 | 0.822624 | 0.330414 |
| C3 | descriptive control | 0.216367 | 0.219363 | 0.162053 | 0.149101 | 0.015378 | 0.850927 | 0.213371 |
| C4 | fixed geometric reference | 0.219612 | 0.128101 | 0.292384 | 0.083925 | 0.029805 | 0.916075 | 0.311123 |
| A | secondary network | 0.188699 | 0.166177 | 0.156710 | 0.104138 | 0.045084 | 0.899420 | 0.211221 |
| B | primary network | 0.187523 | 0.162391 | 0.163709 | 0.104675 | 0.046671 | 0.896986 | 0.212654 |

## B-C4: primary registered contrast

Differences are left minus right. These are the intervals already stored in RESULT.json; no new intervals are calculated here.

| Metric | Guard | Difference | 95% paired CI | Stored guard worsening |
| --- | --- | --- | --- | --- |
| balanced_error | no | -0.032089 | [-0.043242, -0.021347] | not a guard |
| target_error | yes | 0.034290 | [0.017168, 0.051904] | yes |
| far_background_displacement | yes | -0.128675 | [-0.153241, -0.105875] | no |
| completion_deviation | yes | 0.020750 | [0.005903, 0.035699] | yes |
| local_distortion | yes | 0.016865 | [0.013831, 0.019807] | yes |
| completion | no | -0.019089 | [-0.034266, -0.004102] | not a guard |
| background_error | no | -0.098469 | [-0.119253, -0.079090] | not a guard |

## A-C4: secondary registered contrast

Differences are left minus right. These are the intervals already stored in RESULT.json; no new intervals are calculated here.

| Metric | Guard | Difference | 95% paired CI | Stored guard worsening |
| --- | --- | --- | --- | --- |
| balanced_error | no | -0.030913 | [-0.042893, -0.018880] | not a guard |
| target_error | yes | 0.038075 | [0.020870, 0.055537] | yes |
| far_background_displacement | yes | -0.135674 | [-0.160499, -0.111885] | no |
| completion_deviation | yes | 0.020213 | [0.005631, 0.034287] | yes |
| local_distortion | yes | 0.015279 | [0.012238, 0.018554] | yes |
| completion | no | -0.016655 | [-0.030898, -0.001963] | not a guard |
| background_error | no | -0.099902 | [-0.121202, -0.079734] | not a guard |

## A-B: descriptive registered contrast

Differences are left minus right. These are the intervals already stored in RESULT.json; no new intervals are calculated here.

| Metric | Guard | Difference | 95% paired CI | Stored guard worsening |
| --- | --- | --- | --- | --- |
| balanced_error | no | 0.001176 | [-0.002683, 0.005061] | not a guard |
| target_error | yes | 0.003785 | [-0.002011, 0.009401] | no |
| far_background_displacement | yes | -0.006998 | [-0.013431, -0.000255] | no |
| completion_deviation | yes | -0.000537 | [-0.005395, 0.003999] | no |
| local_distortion | yes | -0.001586 | [-0.003034, -0.000061] | no |
| completion | no | 0.002434 | [-0.002069, 0.007171] | not a guard |
| background_error | no | -0.001433 | [-0.007078, 0.004206] | not a guard |

## Run identity and audit

- Registration SHA-256: `555e4b946b2f0556ee6492f87be447bfc51cf9752a199f44690db1a717a73ea8`.
- Execution commit: `b53f64680eb9c844545d6a853d216c5099d59274`; preflight working tree was clean.
- Batch: `2026-11-29T07:50:56.128134+00:00` → `2026-11-29T08:18:13.014031+00:00` (UTC).
- Integrity audit: passed; 1081 output hashes verified; clamped control maximum error 0.0.
- C4 bodies were reused without a new solve. A/B raw and clamped float64 coordinates were saved during the original forward, retaining delivered point order.
- C1–C3 public geometric APIs expose clamped coordinates only; unavailable raw outputs are not fabricated. C4 retains its accepted cached coordinates.
- Runtime is diagnostic only. Whole-batch duration is not per-method latency or network B end-to-end time. B depends on C4 precomputation; that cost cannot be omitted from end-to-end accounting. No speedup claim is made.
- C2 is evaluated once per target/drag. Repair seeds are averaged inside each object, as are editing seeds for networks; objects are averaged within categories, then categories equally.
- Paired category-stratified object bootstrap: {"confidence": 0.95, "draws": 5000, "generator": "PCG64", "quantile_method": "linear", "seed": 0, "unit": "objects_within_category"}.
- Shared bootstrap index digest: `2c4cd2f9b507acb30f762026515772765e43be96c31e86407dca12da54dafbbf`.
- Editing controls and drags are supplied by the frozen reference protocol and held fixed across methods; this evaluation does not establish automatic handle selection or unrestricted real-user interaction reliability.
- No noninferiority claim, post-result tuning, new arm or model selection is introduced.

Authorization/provenance is reproduced in `REPORT_PROVENANCE.json`, with input document hashes. A’s C4 acceptance was of metadata/evidence; it did not claim an independent download or pointwise audit of cache bodies.

## Download the complete saved outputs

[Verified delivery Release](https://github.com/yongyi2002/selection-repair/releases/tag/c-final-edit-holdout-v1-20261129). All 20 remote asset digests and sizes passed verification before publication. The new delivery tag points to execution commit `b53f646`; existing experiment freeze tags were not moved.

- `results_evidence_v2.tar.gz`: report, tables and scientific audit evidence from commit `162e1cd`.
- `final_metadata.tar.gz`: every original saved metric row, constraints, per-object receipts, C4 indexes and the original output manifest.
- `final_coordinates_part001.tar.gz` through `part013`: all 540 original coordinate NPZ files, retaining raw/clamped network positions and public geometric outputs. Extract into the same directory; source filenames and hashes are preserved.
- `FILES_BY_ARCHIVE.json`, `ARCHIVES_SHA256.json`, `SHA256SUMS`, and `MASTER_SHA256SUMS`: complete source/archive/asset mapping and checksums. C4 bodies are reused from the accepted C4 Release rather than duplicated.

The 1,082 packaged files (1,081 outputs plus their manifest) are covered exactly once. Packaging and upload never decoded or changed coordinate arrays or reran a model or solver. A delivery-only master-checksum write-timing issue was corrected before publication; the correction and full remote verification are preserved in `evidence/DELIVERY_METADATA_CORRECTION.json` and `evidence/UPLOAD_VERIFICATION.json`. Scientific outputs, archives, statistics and the original batch were unchanged.
