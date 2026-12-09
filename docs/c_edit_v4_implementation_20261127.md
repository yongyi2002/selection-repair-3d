# C revision-4 implementation handoff

Branch: `yunxiang/c-edit-v4-20261127`, cut from `freeze-2026-11-28` and merged
with B's confirmed revision-4 decision. Both sides' appended decision history
were preserved. The original execution tag is not moved; this branch is for
the new extension, not a competing source for the completed original test.

## Delivered code

- [Four comparators and explicit soft-energy convention](../src/srepair/edit/c_comparators.py).
- [Balanced error, quality guards, diagnostics and hierarchical aggregation](../src/srepair/edit/c_metrics.py).
- [Val-only metadata/hash preparation and global lambda selection](../src/srepair/edit/c_select_lambda.py).
- [API and command guide](../src/srepair/edit/README.md).

The shared numerical teacher is copied byte-for-byte, with its original hash.
No existing model, baseline, evaluation or frozen configuration is modified.
The new code uses NumPy/SciPy CPU only and performs no learned-model inference.
Cross-fitting remains B's seed-0-per-fold operation; it is distinct from the
three frozen B02 repair-input seeds used for validation selection.

## Data acceptance

C's [train-label acceptance and independent replay](https://github.com/yongyi2002/selection-repair/blob/f121e906e3656eddcec1c17d11958a19a97afe12/docs/results/c-edit-teacher-train-v4-20261127/README.md)
is recorded at a pinned commit of the original report branch. It covers all 290 train objects,
2,773 output hashes, 1,160 input hashes and 39,728 edits, plus 40 independently
re-solved train cases. That acceptance does not admit train references as val.

A separately published the 55-object seen-val package; C's
independent scope/source/hash/geometry acceptance
has passed. The shared population has 459 valid targets/7,344 reference edits;
one invalid target is excluded for every candidate. No editing model is trained
as part of data audit, comparator implementation or lambda selection.

The combined new synthetic suite passes 36 tests. A separate 2,048-point worker
integration covers all 432 synthetic candidate/seed/drag conditions, with exact
control clamping and independently reproduced aggregation. See
[implementation evidence](evidence/c_edit_v4_implementation_20261127/READINESS.json).

## Selection and delivery contract

Only the registered nine lambda pairs, three B02 inputs and fixed 16 drags are
permitted. The global primary is balanced error with the declared per-object
and category averaging. Tie tolerance is `1e-4`, then ascending lambda pair.
No guard, individual category, target or seed selects a different lambda.

The concrete admitted plan records all sources and bytes. A completed
`FREEZE.json` is the authority for constructing Network B's residual inputs;
until it exists, this document does not announce a selected value. Preserve
all grid rows and failures. No original test or new held-out forward is used
for lambda selection; the new held-out/deduplication freeze remains an editing
network training prerequisite.

The original paper continues independently. New results are post-freeze and
must not be mixed into the original held-out comparison.
