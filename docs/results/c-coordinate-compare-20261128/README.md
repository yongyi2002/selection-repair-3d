# C: fixed-checkpoint coordinate-reference comparison

**Status: the real coordinate comparison and independent final arithmetic/file-binding audit are complete.** The recorded numerical-agreement flag is **true**; no pass is inferred merely from completion. Machine-readable results are in [STATUS.json](STATUS.json) and [COMPACT_RESULTS.json](COMPACT_RESULTS.json).

This supplement compares the existing C replay coordinates with **coordinates re-exported from fixed checkpoints** on the original 55 seen-val objects. The re-export is not a recovery of coordinate outputs saved during training. The training evaluator saved scalar metrics only; that historical limitation remains unchanged.

## Numerical results

Maximum and RMS below use Euclidean 3D vector differences, normalized by each case's registered drag length. The registered inclusive threshold is `1e-5` for pointwise maximum L2 and pooled vector RMS. Point positions are compared by canonical point index: no alignment, point matching, filtering or tolerance adjustment is performed.

| Checkpoint | Stage | Cases | Point comparisons | Max / drag length | RMS / drag length | Numeric equal | Bitwise equal | Over-tolerance cases |
|---|---|---:|---:|---:|---:|---|---|---:|
| A_seed0 | raw | 22,032 | 45,121,536 | 2.683145995e-06 | 1.048550672e-07 | false | false | 0 |
| A_seed0 | clamped | 22,032 | 45,121,536 | 2.683145995e-06 | 1.046912487e-07 | false | false | 0 |
| A_seed1 | raw | 22,032 | 45,121,536 | 2.689266877e-06 | 9.640277016e-08 | false | false | 0 |
| A_seed1 | clamped | 22,032 | 45,121,536 | 2.689266877e-06 | 9.624239517e-08 | false | false | 0 |
| A_seed2 | raw | 22,032 | 45,121,536 | 2.593830848e-06 | 1.010171204e-07 | false | false | 0 |
| A_seed2 | clamped | 22,032 | 45,121,536 | 2.593830848e-06 | 1.008488010e-07 | false | false | 0 |
| B_seed0 | raw | 22,032 | 45,121,536 | 1.923374136e-06 | 1.104789158e-07 | false | false | 0 |
| B_seed0 | clamped | 22,032 | 45,121,536 | 1.923374136e-06 | 1.104640377e-07 | false | false | 0 |
| B_seed1 | raw | 22,032 | 45,121,536 | 1.342681654e-06 | 8.679165484e-08 | false | false | 0 |
| B_seed1 | clamped | 22,032 | 45,121,536 | 1.342681654e-06 | 8.677612535e-08 | false | false | 0 |
| B_seed2 | raw | 22,032 | 45,121,536 | 2.694420992e-06 | 1.128259572e-07 | false | false | 0 |
| B_seed2 | clamped | 22,032 | 45,121,536 | 2.694420992e-06 | 1.128006496e-07 | false | false | 0 |

### Global pooled reductions

The global RMS is `sqrt(sum(checkpoint sum-squared vector errors) / sum(point counts))`, after normalizing each case by its own drag length. It is not the mean of the per-case or checkpoint RMS values. The two stages cover the same fixed cases separately; none of these points, drags or seeds is an independent statistical subject.

| Stage | Cases | Point comparisons | Max / drag length | Pooled RMS / drag length | Within tolerance |
|---|---:|---:|---:|---:|---|
| raw | 132,192 | 270,729,216 | 2.694420992e-06 | 1.024374741e-07 | true |
| clamped | 132,192 | 270,729,216 | 2.694420992e-06 | 1.023472219e-07 | true |

Raw and post-clamp arrays are audited separately. Absolute-coordinate and object-height-normalized reductions, maximum component differences and worst-point identities remain in the compact/full JSON evidence.

## Coverage, constraints and exactness

- The population is six checkpoints, 55 objects per checkpoint, 459 common-valid targets, three repair-input seeds and 16 drags. Each checkpoint/stage covers 22,032 cases and 45,121,536 point comparisons. All 330 source file pairs and 264,384 raw/clamped case-stage rows are retained.
- Exact post-clamp canonical-rest-plus-drag controls: **true**. Constraint failures: **0**. Rows selected by the unchanged tolerance-or-control filter: **0**.
- Source-file byte equality holds for 0 / 330 pairs. Case-row order differs in 0 pairs; drag-axis order differs in 0. Unique complete case keys may be paired across row/drag order differences; canonical point order is never changed.
- File SHA equality, numerical array equality and IEEE float64-bit equality are different statements. NPZ container or metadata differences alone do not imply different point positions.
- The AWS re-export agrees exactly numerically with the archived training metric tables: **true**. This exporter flag uses Python numeric equality; it is not an IEEE-byte comparison or a claim of historical coordinate recovery.

## Evidence and independent checks

- [Complete formal comparison](evidence/SUMMARY.json), [bound intake](evidence/INTAKE.json), [formal registration](evidence/REGISTRATION.json), and [independent final audit](evidence/FINAL_AUDIT.json).
- [Compact 12-row table](coordinate_summary.csv); the full per-case and exceedance CSV files are included in the [C audit Release](https://github.com/yongyi2002/selection-repair/releases/tag/c-coordinate-replay-v1-20261128). The [artifact receipt](ARTIFACTS.json) records its archive hash and readback verification.
- The formal implementation performs the actual array subtraction. The independent final audit recomputes saved-CSV arithmetic and verifies opaque source-file/transport byte hashes; it does not repeat the array subtraction or run the model.
- The original [preparation registration and source review](preparation/) remain preserved. The prior preparation-only README/STATUS are retained under `preparation/before_final_publication/`.

The [A reference Release](https://github.com/yongyi2002/selection-repair/releases/tag/a-edit-coord-reexport-v1-20261128) supplies the fixed-checkpoint re-export. The [earlier C replay Release](https://github.com/yongyi2002/selection-repair/releases/tag/c-editor-val-audit-v1-20261128) supplies the already completed local replay. The intake preserves the detailed environment comparison and its limitations. The 348-file export was completely hashed after safe extraction, and all ten transport assets match the announced master checksum list. The export receipt reports 1,377 retained-cache hashes matched; C binds that receipt and cache index to the accepted original package rather than claiming a new direct inspection of A's EBS. The final independent audit is an automated second implementation, not a claim of human team approval.

Environment limitation: Training host records do not include CPU model or instance identity. platform/machine/Python equality does not prove identical physical CPU.

## What this supplement does and does not establish

This is a numerical reproducibility supplement. It does not alter the [previous development-set editing-quality results](../c-editor-seen-val-replay-20261128/README.md): the primary network B reduced balanced error chiefly by moving background less, while target error, completion deviation and local distortion worsened. Numerical agreement cannot convert that measured tradeoff into overall editing superiority or the registered multi-criterion success claim.

No new model, solver, training, GT scoring, bootstrap, original-test evaluation or new-held-out evaluation is performed here. Models, lambda, seeds, thresholds, metrics, conditions and success criteria remain unchanged. Historical training-time coordinate outputs remain unavailable, and `strict_original_coordinate_replay_admission` remains `false`.

**New-held-out admission is not automatic.** Before opening that set, the team must record whether it accepts this fixed-checkpoint re-export supplement as the replacement numerical evidence for the missing historical coordinate files. That decision must retain the original limitation, the actual agreement/mismatch flags and the unchanged once-only evaluation rules.

## Receipt identities

| Receipt | SHA-256 |
|---|---|
| summary_sha256 | `7206c35cab838037d68e7be3d96da15d42920009ef8043b4a8f605da5b3c37bf` |
| intake_sha256 | `ec320d2b1e7db56dfe7e25433c74f3342d19f22a332adf6f424e5af4da0f05b7` |
| final_audit_sha256 | `c63380cdbb0eb1e555da01d4f0d05a3d766d6d431be0494a8a2600e0510a3e69` |
| registration_sha256 | `0e3b5426b0c5edbfd390decab3572d70c6a31e7225f686f7035c339d185ebff3` |

Full independent-audit limitations are preserved verbatim in `evidence/FINAL_AUDIT.json`. A completed arithmetic audit verifies its stated evidence; it does not silently promote a numerical mismatch to a pass.
