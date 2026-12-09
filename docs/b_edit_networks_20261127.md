# B: editing networks A and B (revision 4), implementation note

Branch `yongyi/b-edit-extension`, cut from `freeze-2026-11-28` and merged with
C's `yunxiang/c-edit-v4-20261127` (comparators, metrics, lambda selector).
Nothing under `src/srepair/model/` changes. No editing network has been trained
for real: `b_train` refuses a non-smoke run until A's held-out freeze record
exists, and network B also requires C's `FREEZE.json` and comparator-4 outputs
built with that lambda.

## Code

- `src/srepair/edit/b_data.py`: input sources, per-point features, references.
- `src/srepair/edit/b_networks.py`: `EditNet` (B02 PointNet++ modules imported
  unchanged, three-channel head), control clamping, balanced loss.
- `src/srepair/edit/b_soft.py`: comparator-4 precompute with the frozen lambda
  (train: per pair with that pair's input mask; val: per frozen B02 seed).
- `src/srepair/edit/b_train.py`: training, snapshots, seen-val scoring with
  C's `c_metrics.evaluate_drag` and `aggregate_records`, gates and audit.
- `tests/test_edit_b_networks.py`: 6 tests (source mix, redraw, E1 changes,
  loss definition, clamping, untrained network B equals its comparator input).

## Inputs and outputs

Per point, in this order: xyz (3), soft mask (1), soft mask mean over the 16
nearest neighbors (1), drag direction (3), drag length over object height (1),
control indicator (1), DINO visibility (1), DINO PCA64 from the frozen
full-train PCA and scale (64); 75 channels. Network B adds the comparator-4
displacement divided by drag length (3). Outputs are displacements in units of
drag length. Controls are clamped to the drag before the loss and in every
scored output.

The loss is half the sum of target-region and background-region mean squared
error of the normalized displacement, which equals the registered surrogate
(regional MSE divided by squared drag length).

## Implementation choices for A and C to acknowledge

Status: C confirmed all four on 2026-11-28 in the team chat after checking the
document and code at `02c6200`, including the fixed data seed 0 and the source
plan shared by the three editing seeds. A: pending.

1. Source plan seed. Each valid train pair draws its source (and, for
   perturbed GT, its E1 change) from a generator keyed by data seed 0, object,
   target and drag index. The plan is shared by networks A and B and by
   editing seeds 0 to 2; editing seeds change initialization and sampling
   order only. This keeps one comparator-4 precompute for all seeds.
2. Perturbed GT. GT is defined on every point, so E1 patches are taken over
   all points (20% distance quantile around a random point) rather than over
   click visibility; the noise sigma 0.15 and quantile 0.2 are the frozen E1
   values.
3. Extra channels. Revision 4 lists the soft mask, drag vector and control
   indicator. The implementation also gives the soft-mask neighborhood mean
   and DINO visibility (both already B02 inputs), drag length over height, and
   for network B the comparator-4 displacement. Network B's head is
   zero-initialized, so before training it reproduces comparator 4 (measured
   difference 5.9e-8 drag lengths, float32 features).
4. Update grid. For each learning rate, one 20,000-update run also saves and
   scores its state at 10,000 updates. With fixed seed, sampling schedule and
   constant learning rate this equals a separate 10,000-update run; checked
   bit-for-bit on a smoke pair (10 of 20 updates against 10 updates).

## Smoke checks (scratch outputs, not results)

- Network A, 12 train objects, 30 updates, 3 val objects: loss 0.59 to 0.44;
  C's aggregation accepted 1,104 rows. About 65 ms per update on CPU, so a
  20,000-update run takes roughly 22 minutes on an idle machine; seen-val
  scoring of 55 objects takes about 4 minutes.
- Network B with a smoke-only lambda (10, 10), not C's selection: the
  comparator-4 cache equals a fresh `soft_arap_drag` exactly; 290 train
  objects should take about 15 minutes to precompute with 6 workers.
- A real run without the held-out freeze record stops before creating output.

## Planned execution once the gates are met

1. C freezes lambda; B runs `b_soft train` and `b_soft val` with that
   `FREEZE.json`.
2. Seed-0 screening on seen val: networks A and B, learning rates 1e-3 and
   3e-4, one 20,000-update run each with a 10,000 snapshot (four runs, eight
   settings). Selection per network by C's balanced error, ties within 1e-4
   to fewer updates, then lr 1e-3. Stop rule against comparator 4.
3. If continuing, seeds 1 and 2 for both selected settings; network B stays
   primary. Then C's replay and the single held-out batch.
