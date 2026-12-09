# Post-publication review clarifications — 2026-11-26

This is a documentation-only clarification after the completed production test
and original results publication (`3a40af9`). It does not change the immutable
`freeze-2026-11-28` tag, original logs, probabilities, tables, intervals, models,
thresholds, PCA, or test inventory. No additional test execution is authorized.

## Generated log and the dirty-tree flag

The 75-line production log has one `git_dirty: false` entry followed by 74
`true` entries. Its SHA-256 is
`3e2ae7001f80af8bffff820afa01372e29fd7b238f832c503064fb396e79efae`.
All entries identify execution commit
`07b031e83a675adf337401a0747d82f27971b0bd`.

The frozen logger calls `git status --porcelain` before appending to
`docs/test_run_log.jsonl`; that command includes untracked, nonignored files.
The log path was absent from the freeze tag and was not ignored. Appending the
first clean identity binding therefore creates an untracked file, sufficient
to explain every subsequent dirty flag. The execution controllers' only
nonignored output was this log; their remaining generated outputs are under
ignored `outputs/`.

The dirty Boolean is not a source-diff inventory. Full per-entry status path
snapshots were not retained, so we do not elevate this explanation into proof
that no other uncommitted path could have existed at any logged instant.
Reproducibility instead rests on the explicit frozen bindings: 81 runtime
source hashes, original checkpoint/PCA identities, configuration hashes,
thresholds and manifest. Those checks passed and remain unchanged; see the
[native audit](evidence/independent_native_test_review.json),
[downstream audit](evidence/independent_downstream_test_review.json) and
[clarification facts](evidence/REVIEW_CLARIFICATION_FACTS.json).
The original dirty flags and append-only log are preserved without rewriting.

## When supplementary analyses were chosen

The object-macro views and the test subgroup excluding Mug were chosen after
inspecting the completed test results on 2026-11-26. They were not registered
as confirmatory test analyses. Mug's small validation sample was already a
known concern, but that does not make this test subgroup analysis preregistered.

The supplements are descriptive: no new confidence intervals, bootstrap,
inference, threshold/model selection or changes to the primary category-macro
results. In particular, object weighting reverses the seen-click main versus
Point-SAM mean ordering. We report that sensitivity rather than selecting the
weighting that makes a method look best. See the
[supplement timing note](tables/supplementary/POST_HOC_NOTE.md).

The original supplementary `RECEIPT.json` binds the as-generated files,
including its original `README.md`; those files remain byte-for-byte intact.
This clarification and the new timing note are separately added documentation.
The original Release ZIPs and their published checksums are not replaced.

## Interpretation of unseen-category DINO results

The existing Q2 table compares text B01−B03 and click B02−B04. At their fixed
validation-selected operating points, text precision falls 1.08 pp while
recall rises 4.80 pp, with IoU falling 0.97 pp. Click precision rises 2.28 pp
while recall falls 5.99 pp; its IoU difference is +0.91 pp with an interval
crossing zero. These contrasting coverage/precision trade-offs support a
limited conclusion, not a universal unseen-category DINO benefit. They do not
isolate representation effects from threshold operating points or calibration.
The discussion itself is a post-test interpretation of previously saved rows.

## Remaining team decisions

Merging into `main`, accepting the demo branch and cleaning retained EBS/S3
remain separate team decisions. Demo click-raw comparisons must use the frozen
0.1 threshold, or clearly label a different visualization threshold. This
clarification does not merge branches, modify demo code, or delete resources.
