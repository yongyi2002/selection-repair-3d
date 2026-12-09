# C: fixed-checkpoint coordinate-reference comparison

**Status: prepared, awaiting A's complete reference Release. No real coordinate comparison has been performed.** The team has confirmed that the export is in progress. Synthetic test success is not a claim of agreement on real arrays; [STATUS.json](STATUS.json) makes that distinction explicit.

B's export at `6f49c94` adds only the export script and runbook to `1a64545`. Its numerical forward, drag normalization, control clamping and score loop match the trainer. It requires the retained original comparator-4 cache, not another reconstructed cache. The result must be named **coordinates re-exported from fixed checkpoints**, never coordinates saved at training time. See [the source review](preparation/source_review/README.md).

## Registered comparison

- Six selected checkpoints; exactly 55 original seen-val objects and 459 common-valid targets, fully crossed with three repair inputs and 16 drags: 22,032 cases per checkpoint, 132,192 cases total, 2,048 point correspondences each.
- Match checkpoint, object, target, repair seed and drag keys. Point order is fixed by the canonical `points.npy` byte identity; no spatial point matching, point permutation or alignment is allowed.
- Validate incoming archive/file SHA-256, code/checkpoint/config/PCA/manifest/cache identities, all unique keys, original archived per-drag metric rows, and the actual controls/drag vectors. Require complete coverage separately from the exporter metric-equality flag.
- Compare raw and clamped float64 coordinates independently. Report Euclidean vector maximum/RMS, maximum component error, per-case/per-object/per-checkpoint summaries and worst-point identities. Pool squared vector errors by point count; never average case RMS values.
- Normalize pointwise differences by each case's drag length; the predeclared maximum normalized L2 and normalized RMS threshold is `1e-5`. Report original coordinate units and object-height normalization too. Preserve every exceedance rather than choosing a new tolerance.
- Keep file-byte equality, array-bit equality and numerical equality distinct. The exporter's scalar "bitwise" flags mean exact Python numeric equality, not a proof of IEEE-byte equality or historical-coordinate recovery.

The [design registration](preparation/DESIGN_REGISTRATION.json) was saved before the incoming reference arrays were available. Thirty-six synthetic tests pass, including full metadata/preflight fixtures with 55 objects, 459 targets and six checkpoint identities; see the [test log](preparation/combined_synthetic_tests.log). Independent review caught and verified the fix for the actual `constraints.json` label/objects wrapper.

## Execution once A publishes the complete package

Use the completed incoming export root after independently checking the release assets, safe archive extraction and `SHA256SUMS`. Do not start on an incomplete multi-part upload.

```bash
PYTHONPATH=src python -m srepair.edit.c_reexport_intake \
  --aws-root PATH/TO/COMPLETE_EXPORT \
  --c-replay-root PATH/TO/C_SAVED_REPLAY \
  --plan PATH/TO/ACCEPTED_SELECTION_PLAN.json \
  --output PATH/TO/NEW_INTAKE.json

PYTHONPATH=src python -m srepair.edit.c_coordinate_compare \
  --aws-root PATH/TO/COMPLETE_EXPORT \
  --c-replay-root PATH/TO/C_SAVED_REPLAY \
  --intake PATH/TO/NEW_INTAKE.json \
  --intake-sha256 RECORDED_INTAKE_FILE_SHA256 \
  --plan PATH/TO/ACCEPTED_SELECTION_PLAN.json \
  --output PATH/TO/NEW_COMPARISON_DIRECTORY
```

The scripts read arrays/metadata only and have no model/solver/training entry point. C's retained coordinates are the outputs from the [previous actual checkpoint replay](https://github.com/yongyi2002/selection-repair/releases/tag/c-editor-val-audit-v1-20261128). Nonzero exporter metric differences are retained separately and do not trigger a model rerun. Identity/coverage/hash failures cannot be reported as matched references. Both new output paths refuse overwriting.

This work does not open the new held-out set, alter the original freeze/results, or change models, thresholds, lambda, quality criteria or the previously reported development tradeoff.
