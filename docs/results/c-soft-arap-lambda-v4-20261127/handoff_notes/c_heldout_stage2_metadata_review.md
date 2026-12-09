# C: fresh-held-out stage-2 metadata review

**PASS for published metadata consistency only.** A has published an immutable new-object ID/deduplication freeze, not merely a pending candidate list. This audit does not certify completed preprocessing or teacher-reference arrays and does not authorize a held-out forward pass.

Reviewed A commit `9487bb5df725196652a575f25d08fcd35df67d9d`; first freeze publication `ad09ee6008a367a1366b56028034adea5b40830e`. The reviewed directory is [`docs/evidence/edit_holdout60_20261127/`](https://github.com/yongyi2002/selection-repair/tree/9487bb5df725196652a575f25d08fcd35df67d9d/docs/evidence/edit_holdout60_20261127/). The authority is B's Clarification 1 at `7d71d04`.

## Bound artifacts

- Final manifest: `frozen_holdout60.json`, SHA-256 `fad4e6ce5232a58fda63024fb15e0bfbef593d6338bac9b9f3b558e0421e8b4c`.
- Sorted compact-ID-list SHA-256: `0b3a764fcb8850ffc229f3de4052fa714e645499ddabed234d257f052e591f3f`.
- Declared frozen time: `2026-11-28T04:19:06.252920+00:00`.
- Registered source: `65365da57a75a2c59310f98415da85a42eb71aab9b292190419ae0e274e3e0f6`.
- Registration: `9b3114feed457e17060fb36d9c875dc001c6b2f98c7c10562c503bbb6233dfec`.
- Authoritative audit: `a1830f8bbf8821341e0888cd7a53b377d3e0f03ce1666ac7de171cd7c96d2f3c`.

## Independently checked metadata

All **13** files in `SHA256.json` match their Git blob bytes. The list has **60 unique objects**, **10 each** in Bookcase, Chair, Lamp, Mug, Sofa and Table; its ID digest matches. All selected IDs are disjoint from the **500** IDs in the published original-geometry-hash index. This is an ID-level check, not a raw mesh comparison.

The audit contains **72 unique candidate records**, 12 per category. Their order independently matches `SHA256("edit-holdout-20261127-v1" + object_id)` within category. Every candidate has an original ID in the 500-ID index and a finite nonnegative nearest-descriptor distance. One Lamp (`cb13161f24be4ac1882a5cb8e614be68`) is rejected against original `50b737da9f19495aa590e48c658e6fd5`; internal-deduplication records reject none. The selected list exactly equals the first 10 surviving objects per category in that predeclared order. No distance-based ranking or reserve addition was needed to recover this list.

All 60 selected objects have authoritative `audit.json` records with `rejected=false` and `exact_identity_duplicate=false`. The old per-object `geometry_near_duplicate_check="pending"` fields are stale candidate-stage metadata, explicitly superseded by `status_clarification.json`. Its manifest/audit SHA bindings match, and the final manifest bytes are unchanged between `ad09ee6` and `9487bb5`. `selected60_pending_freeze.json` is historical, not the final artifact.

## Clarification-1 contract and limits

The code snapshot loads only original `points.npy` and identity metadata for this comparison; no semantic array or model is referenced by the geometry-dedup path. A states that identity checks preceded geometric checks. The prior acquisition/identity-index blobs themselves are not published here, so this review does not independently repeat exact mesh-identity filtering. The source asserts its own registered hash and the candidate/index hashes before comparisons. Its fixed parameters are: 2,048 points, mean/RMS normalization, three covariance eigenvalues plus 17 radial quantiles, top-five descriptor shortlist at distance <=0.12, 24 proper axis sign/permutation rotations, and duplicate if any tested alignment has symmetric mean nearest-neighbor distance <0.025 and maximum directional q95 <0.065. The final selection preserves candidate order; insufficient survivors stop rather than weaken the rule.

This is an approximate signature/shortlist heuristic. Nearest descriptor is not necessarily nearest Chamfer shape, and the record does not prove global uniqueness or invariance to every geometric transformation. No signatures or geometry distances were recomputed here.

Registration, code and outputs first appear together in the published freeze commit. Their pre-computation order therefore rests on A's declared procedure and executable hash assertions; it cannot be independently proven from earlier Git publication timestamps. A's manifest says 04:19:06 UTC and C's later-saved confirmation receipt says 04:19:25 UTC. That receipt does not timestamp the chat acknowledgement precisely. Do not claim that these Git artifacts prove C's confirmation preceded execution, or infer a violation solely from the receipt-writing time.

A documents that preprocessing started later and that full output validation and reference generation remain separate deliverables. The real stage-2 training invocation must bind the actual manifest SHA above and C's eventual complete lambda freeze, rather than relying on arbitrary JSON file existence. Original test data/results remain outside this review.

## Read-only scope

This review is separate from the ongoing 55-object seen-val lambda experiment. It produces no model-quality metric or selection result and changes none of that run's fixed inputs, source or nine-candidate grid.

Only immutable Git text/JSON metadata and opaque signature-file bytes for SHA-256 were read. No point/mesh arrays, GT, prompt, feature, prediction, metric or run-log data were opened; no model, solver, signature computation, geometric-distance recomputation or evaluation ran. No running source, selection plan, accepted references, A/B source or frozen input was modified.

Machine-readable checks and file hashes: [c_heldout_stage2_metadata_review.json](c_heldout_stage2_metadata_review.json).
