# Independent static review of C's coordinate comparator

Scope: source/text inspection only. No real coordinate arrays, model, solver, AWS job or held-out input was opened or executed. The parent reported 15 synthetic tests passing; this review inspected those tests but did not independently execute them.

Reviewed source SHA-256:

| Source | SHA-256 |
| --- | --- |
| `src/srepair/edit/c_coordinate_compare.py` | `350b6c4123b75a58444ac5dee1e558ed7924ddeeafbbe6f92585a0b2696d158b` |
| `tests/test_c_coordinate_compare.py` | `8262b00e2c7e566c8f8537a801ac2085d6fc9f621aec1d798020a175e94a3ab4` |
| `src/srepair/edit/c_reexport_intake.py` | `ead590114526773d85131ebb6a2ec07ae04a5ee71f54f95438f037ce23afa687` |

## One production interface blocker

At the reviewed version, `c_coordinate_compare.preflight` loads the hash-bound constraints JSON and treats its outer dictionary as the object-ID dictionary. In particular, line 307 requires `set(constraints) == set(objects)`.

B's announced `export_coordinates.py` writes `constraints.json` as `{"label": ..., "objects": {object_id: ...}}`. `c_reexport_intake.audit` validates `cons['objects']` but binds the unchanged original `constraints.json` file. Consequently the comparator receives outer keys `label` and `objects`, not the 55 object IDs, and rejects an otherwise valid production export before loading coordinate pairs.

The minimal fix is to retain the original file/hash binding, validate its provenance label, then extract its `objects` dictionary in comparator preflight. No numerical method, population, tolerance or scientific analysis needs to change. Add a synthetic wiring regression that exercises this wrapper through preflight; the current tests exercise local helpers and `validate_intake` but do not traverse this successful intake-to-preflight path. The comparator should not be marked production-ready until this interface fix is verified.

## Numerical logic is correct in the inspected implementation

- `compare_case` reports maximum pointwise Euclidean distance separately from maximum absolute coordinate component. The `[3, 4, 0]` synthetic case distinguishes the two definitions.
- RMS is a vector RMS: `sqrt(sum(pointwise_L2 ** 2) / point_count)`. Accumulators pool squared errors and point counts across cases/files, rather than average individual RMS values. Drag and height normalization occur before each squared-error contribution is accumulated. The unequal-point-count and unequal-drag tests cover these distinctions.
- Every raw and clamped coordinate case is processed; neither stage is inferred from the other. Each has its own checkpoint/object accumulator, maximum, pooled RMS, exactness flags and tolerance status.
- The fixed numerical threshold is inclusive `1e-5` in drag-length-normalized pointwise L2 units. A case must satisfy both maximum and RMS criteria; the full result requires every case to pass. The RMS cap only enforces the mathematical RMS <= maximum bound against positive-sum roundoff; it cannot hide a maximum exceeding tolerance. No CLI tolerance override exists.
- Numeric equality and IEEE float64 bit equality are correctly separated using numeric array equality and `uint64` views. The signed-zero test demonstrates the difference. An NPZ byte-hash difference is recorded as a provenance diagnostic, not used as evidence of numerical disagreement.
- Full finite float64 array shape validation precedes numerical comparison. Invalid normalizers, nonfinite data and arithmetic overflow produce errors instead of a pass.

## Pairing, identity and completeness

- Target/repair rows and AWS drag axes are keyed, so storage-order changes cannot silently compare the wrong condition. Points are never aligned, matched by nearest neighbor, resampled or reordered.
- The canonical point-order SHA is bound to the accepted original plan and the incoming constraints. Actual canonical points are rehashed before use. A different point order is a hard identity error.
- C's original coordinate files lack `editing_seed` and `drag_indices`. Inferring those two fields from the registered checkpoint directory and the frozen 16-drag axis is explicit and appropriate; the data are not required to contain metadata they never saved.
- The CLI enforces the accepted plan digest, exactly 55 original seen-val objects, 459 common-valid targets, six A/B checkpoints, three repair seeds and 16 drags. It checks 22,032 cases and 45,121,536 point comparisons per checkpoint per stage, for 132,192 cases per stage over six checkpoints.
- Checkpoint hashes bind to the independently accepted selected-checkpoint index; each coordinate file binds both to the incoming AWS file index and to C's original `RESULT.json` coordinate hash. Exact archive field sets, unique row keys, expected case sets, file coverage and safe paths are checked.
- Post-clamp control positions are checked against canonical rest points plus the canonical drag; raw positions are compared without imposing an inappropriate raw-control constraint.

The comparator intentionally relies on a separately complete, externally hash-bound intake for original package/input provenance and archived metric validation. That division is reasonable. A coordinate-only `numerical_agreement: true` must not be described as proving all protocol gates passed if the separate intake reports non-exact AWS metric replay. Report those two results separately.

## Failure semantics and claims

Missing, inconsistent or incomplete input causes `FAILURE.json` with `complete: false`; it cannot produce a complete numerical pass. Existing output directories are refused. Complete but numerically disagreeing data produce a complete comparison with an explicit false agreement status and retained over-tolerance rows. Both are appropriate audit outcomes.

The comparator consistently describes the incoming arrays as coordinates re-exported from fixed checkpoints and leaves historical-training-output admission false. It does not retroactively claim that previously absent training-time arrays existed.

No other scientific or numerical blocker was identified in this static review. Successful synthetic tests and this source review do not establish agreement of the as-yet-undelivered real coordinate package.

## Wrapper fix: static follow-up

The comparator author fixed the production interface after the finding above. The updated comparator SHA-256 is `d170554122f73a423751aa3d193c889f52e4dbc46bdcd5f1dab9c0a8a080aa0b`; updated tests SHA-256 is `5f1e3e31fe49172f105db079422cfa57a41566e6c3a444df053ebbbe5506bce4`. This reviewer independently rehashed both files and inspected the changed parser, preflight call and new regression.

`preflight` now verifies the original constraints file binding before calling `parse_constraints`, which requires the exact exporter wrapper and provenance label, checks `objects` is a mapping, and returns that mapping. The new synthetic test constructs 55 fictitious objects, 459 targets, six checkpoint identities and 330 file bindings, then traverses the real preflight. It also rejects an unwrapped dictionary and a false historical-output label. The author reports all 16 synthetic tests passing; this follow-up independently inspected the test and fix but did not rerun tests or read real coordinate arrays.

The identified source-interface blocker is resolved in this updated version. Real-package intake and full coordinate comparison remain pending and must not be inferred from this static result.
