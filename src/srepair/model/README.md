# B: models and controlled experiments

This implementation extends A's `7ac7e0c` branch. It keeps the historical smoke
CLI and helper functions used by the earlier experiment modules. The configurable
small network extends the existing smoke architecture; it does not claim to
reconstruct the earlier unshared legacy model.

## Existing local data

The local project already contains all processed data. No dataset download is
needed. From the repository root use:

- Manifest: `../handoff_data/sim_v21_repro/bulk500.json`
- Objects: `../handoff_data/sim_v21_repro/objects`
- Version: `prompt_version=v2`, simulator `spatial-empirical-v2.1`, training ready.
- Counts: 290 seen train, 55 seen val, 55 seen test, 100 unseen test.
- Manifest SHA-256: `70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b`.
- Simulator calibration: `629079c179477bd4ac530475f82e9b5288151de664cb534ebc889dd487d30471`.

The original v1 data and v2 intermediate are also present. The default trainer
requires v2 metadata, rejects `training_ready=false`, and refuses matched
simulator arrays when simulator metadata/status is pending. It never substitutes
legacy arrays for missing simulator arrays. Data are read in place.

## Train one configuration

Run all commands from the repository root. Install `envs/requirements-local.txt`
into your training environment, which needs NumPy, SciPy and PyTorch. The core
trainer has no foundation-model or CUDA-extension dependencies.

```bash
export PYTHONPATH=src
python -m srepair.model.train --config src/srepair/model/example_config.json
```

`example_config.json` is a development configuration, not the team's selected
final setting. Set `output` to a new directory for every run. Existing outputs
are never overwritten. JSON keys are checked strictly; misspelled keys fail.
Paths are relative to the current working directory and become absolute in the
saved configuration.

Configurable factors:

| Key | Values |
| --- | --- |
| `protocol` | `text` (set targets), `click` (instance targets) |
| `source` | `real`, `sim`, `legacy`, `mixed` |
| `representation` | `raw`, `binary`, `augment`, `rank` |
| `dino` | `none`, `pca64`, `shuffled` |
| `backbone` | `small`, `pointnet2` |
| `head` | `direct`, `residual` |
| `parameter_matched` | E2(c), small network without DINO |
| `train_ids` | null or `{"file":"data/splits/e7_subsets.json","key":"p025"}` |
| `pca` | null to fit exact-subset train-only PCA; or audited PCA NPZ |
| `device` | `cpu`, `cuda`, `cuda:0`, or another PyTorch device |

Optimizer, learning rate, loss weights, batch size and total updates are explicit
configuration fields. Final-step checkpoints are used; checkpoint selection adds
no updates. Sampling is uniform over training objects, then uniform over that
object's targets. Source and augmentation RNGs cannot change the object/target
schedule. The schedule hash is written to `audit.json`.

### Resume a run with more updates

Every run also saves `train_state.pt`: the final weights, the optimizer state,
all RNG states, the sampled batch schedule, source counts and the loss trace.
To continue a completed run, write a new config that differs only in `steps`
(larger), `output` (a new directory) and optionally `log_every`, then pass the
prior run directory:

```bash
python -m srepair.model.train --config longer.json --resume-from outputs/prior_run
```

The resumed run is exact: on the same host and thread count, with the same model
code, training to N updates and resuming to M gives the same weights, schedule
hash, threshold and predictions as an uninterrupted M-update run. The trainer
refuses to resume if any other config key, the manifest, the train subset, the
PCA or the model code (`configuration.py`, `data.py`, `experiment.py`,
`networks.py`, `pointnet2.py`) differs, and it never writes into the prior run.
`audit.json` and `results.json` of the new run record the prior run under
`resumed_from`. Runs trained before resume support have no `train_state.pt` and
cannot be resumed; retrain them from scratch.

Mixed training uses exactly half real and half simulated examples in **each**
batch and therefore requires an even batch size. It gets the same number of
optimizer updates as either single-source arm. Validation and prediction always
use real logit-mean prompts. Legacy is supplementary and never a formal E3 arm;
its values outside protocol visibility are masked by the representation builder.
Thus this legacy option compares the historical noise generator while preserving
the network's visibility contract; it is not a replication of an unmasked
all-visible legacy input pipeline.

## E1, E2, E3 and the eight cross checks

Generate reviewable plans without starting training:

```bash
python -m srepair.model.suites --base-config src/srepair/model/example_config.json \
  --experiment E1 --plan-dir outputs/b_plans/e1 --binary-thresholds 0.3 0.5 0.7
python -m srepair.model.suites --base-config src/srepair/model/example_config.json \
  --experiment E2 --plan-dir outputs/b_plans/e2
python -m srepair.model.suites --base-config src/srepair/model/example_config.json \
  --experiment E3 --plan-dir outputs/b_plans/e3
python -m srepair.model.suites --base-config src/srepair/model/example_config.json \
  --experiment cross --plan-dir outputs/b_plans/cross
```

Add `--run` to generate a new plan and execute it sequentially. Or run individual
JSON files with `srepair.model.train --config ...`. For completed individual runs,
collect with the **same** base config, seeds, PCA and binary candidates, and
`--collect-only --plan-dir <existing plan dir>`. Do not edit plan inputs between
execution and collection.

Both protocols are always included and trained independently. E1/E2/E3 default
to seeds 0,1,2; cross defaults to seed 0. `--seeds` overrides the planned seeds.
Generating a plan does not register extra seeds. Final combinations still need
the team's seen-val selection and `docs/seed_registry.md` entry.

E1 has four representation families. Without `--binary-thresholds`, the binary
input threshold is the fixed value from the base config. With the flag, each
candidate gets an independent, matched-budget model; `summary.json` chooses the
threshold per protocol by mean seen-val IoU across **all** planned seeds after
all candidates finish. Carry only the selected candidate to final evaluation.

The output mask threshold is selected separately for every trained model from
`output_thresholds` on **identity seen val only**, then saved in its checkpoint.
It is held fixed for every input transform and all later prediction runs.

E1 evaluates identity, center compression, powers 0.5/2, temperatures 0.5/2, and
three explicitly out-of-scope stress conditions: Gaussian point noise (sigma
0.15), a missed spatial patch, and an extra spatial patch (20% of visible points
by distance quantile). Stress patches are chosen independently of GT. Rank
invariance is asserted only for the strictly increasing global transforms.
Per-view calibration stress is not implemented: it requires per-view soft
probability caches rather than the fused probabilities consumed here.
`metrics.json` includes per-target input changes and binary threshold crossings.
Unperturbed differences between representations are available from each arm's
identity report. Low-coverage reporting uses the **original real prompt** at 0.5:
target recall <= `coverage_threshold` (default 0.1), fixed across transforms.

E2 controls are:

- (a) no DINO: 11,937 parameters.
- (b) DINO PCA64: 15,009 parameters.
- (c) no DINO, widened first hidden layer: 15,045 parameters (0.24% difference).
- (d) same network as (b), with PCA vectors permuted between visible points of
  each object. The permutation is deterministic by seed/object and used for
  both training and inference. Missing features and visibility flags stay fixed.

All prompt-derived channels, including neighborhood means, consume the selected
representation. No raw channel bypasses rank/binary/augmentation.

## PCA and E7 handoff to A

PCA is centered, unwhitened, fitted on all visible points in the exact admitted
training object subset. It never fits on val/test. An external PCA needs its
`.json` sidecar and matching training IDs, manifest, NPZ, DINO and visibility
hashes. A's `preprocess.dino_pca` artifact format is supported directly.

After projection all 64 PCs are divided by one train-fitted scalar: the
population standard deviation (`ddof=0`) of PC1 over every visible point in the
exact training subset. This preserves relative PC scales and is not whitening.
The scalar is recomputed for both newly fitted and externally loaded PCAs;
p025 never borrows p100's scale. `pca.json` records `feature_scale`, its method,
ddof and visible-point count. `checkpoint.pt` binds `dino_feature_scale`, and
prediction rejects a missing, invalid or mismatched scalar instead of guessing.
Old unscaled DINO checkpoints need retraining for the revised pipeline.

External PCA NPZ files are copied byte for byte to `pca.npz`, preserving A's
original SHA-256; `source_pca_sha256` records it explicitly as well. Only the
run-local JSON sidecar receives the scaling fields; A's artifacts are unchanged.
Subset lists must contain the selected key's `train_ids_sha256`; absence fails.
Train/val simulator versions and calibration hashes are recorded separately in
the run audit and checked for consistency. Missing simulator provenance is
recorded as null for real-prompt datasets. Object caches belong to each store,
so train and val no longer compete for a shared 128-object cache.

Generate a shared full-training PCA once:

```bash
python -m srepair.preprocess.dino_pca \
  --objects ../handoff_data/sim_v21_repro/objects \
  --manifest ../handoff_data/sim_v21_repro/bulk500.json \
  --subsets data/splits/e7_subsets.json --key p100 \
  --output outputs/b_pca/pca_p100.npz
```

Pass `--pca outputs/b_pca/pca_p100.npz` to E2/cross suite generation to reuse it
without repeated fitting. With no external PCA each DINO arm fits its own exact
training subset. For E7 edit the selected model's config:

```json
{
  "train_ids": {"file": "data/splits/e7_subsets.json", "key": "p025"},
  "pca": "outputs/b_pca/pca_p025.npz"
}
```

These are overrides, not a complete config. Repeat p025/p050/p100, keeping
`steps`, optimizer, batch size and the other selected factors identical. Set
`pca=null` for a no-DINO model, or to fit each matching subset automatically.
Never reuse p100 PCA for p025/p050. No final E7 configuration is chosen here.

## PointNet++ handoff to C

Set `backbone=pointnet2` in an otherwise identical selected config. The adapter
uses FPS, radius ball grouping, two local set abstractions plus a global one,
and inverse-distance feature propagation to the original point order. Defaults
are 256/64 centroids, radii 0.2/0.4 in the existing canonical coordinate units,
and 32 neighbors. These are tunable development settings, not new frozen
protocol values. The adapter is a compact native-PyTorch implementation inspired
by [PointNet++](https://arxiv.org/abs/1706.02413), not an official pretrained model.
It supports CPU and CUDA without compiled extensions. It has no normals input,
and makes no claim to reproduce a published PointNet++ benchmark score. C runs
E6 on the team-selected configs. E2(c)'s parameter match is defined for the small
network; do not label an unmatched PointNet++ control as parameter matched.

## Prediction contract for C

Every training run writes:

```text
<output>/config.json
<output>/checkpoint.pt
<output>/train_state.pt          # optimizer and RNG state for --resume-from
<output>/pca.npz + pca.json       # DINO only
<output>/audit.json
<output>/results.json
<output>/val/<transform>/<object_id>.npy
<output>/val/<transform>/config.json
<output>/val/<transform>/metrics.json
```

Arrays are float32 probabilities in [0,1], shape `(S,N)` for text or `(I,N)` for
click. Rows follow `meta.json/set_targets` or `instance_targets`; points follow
`points.npy`. The prediction-side config records target metadata, file hashes,
protocol, transform, checkpoint hash and the frozen output threshold. C can
apply `>= output_threshold` for hard masks or consume the probabilities for LBS.

Model-development IoU/precision/recall aggregate targets within an object, then
objects within a category, then categories. Seen/unseen groups are separate.
These summaries are not a replacement for C's paired object bootstrap and
multi-seed uncertainty reporting.

Reload without training or retuning:

```bash
python -m srepair.model.predict --checkpoint outputs/b_runs/baseline_v2/checkpoint.pt \
  --split val --output outputs/b_predictions/recheck
```

For eventual frozen test evaluation, `--split test --test-reason '<reason>'`
uses the saved config/PCA/threshold and calls C's shared test-run logger **before
opening any test object files**. This implementation work performs no real test
inference. Only use that path after the team's final freeze; predictions alone
do not establish that a multi-seed config was registered.

## Verification and current limits

```bash
python -m unittest discover -s tests -p 'test_*.py'
python -m unittest discover -s tests -p 'test_model_experiment.py' -v
```

The full-suite command also needs the preprocessing dependencies, including
numba and trimesh. B's tests live in `tests/test_model_experiment.py`, and standard
test discovery now includes them. Behavioral tests cover split gates and test-log order, exact PCA
subset/input hashes, protocol visibility/target axes, full-network rank
invariance, fixed mixed budget and shared schedules, parameter/shuffle controls,
PointNet++ gradients/permutation behavior, checkpoint replay and macro averaging.
They also compare the feature scale against direct NumPy standard deviation,
reject missing subset hashes and mismatched checkpoint scales, preserve external
PCA bytes, and verify simulator provenance and independent object caches.

An earlier unscaled engineering run on the existing real data covers twelve settings,
using 74 stratified train objects and all 55 seen-val objects (12 updates per
small-network setting, 2 for PointNet++). Saved shuffled-DINO predictions reload
exactly. These runs establish execution and interfaces only. Formal multi-seed
E1/E2/E3/cross trainings, final configuration selection, seed registration, E6/E7
execution and all final test evaluations remain project work; no conclusions or
final choices are inferred from these short runs.

Review-fix verification (2026-11-25): the two provided 200-update click configs
were rerun to new directories under `outputs/b_review_20261125_scaling/`. Real
DINO seen-val category IoU was 0.311355 and p025 mixed DINO was 0.360642. Fitted
PC1 scales were 10.6931022850 (290 train objects) and 10.8343939217 (74 objects),
both matching direct NumPy population std over visible training points. The
p025 source/output PCA SHA-256 remained
`50f5812065e7d6497a8648e95c43bd3ee692d6e50c601572f1e8a949e422550b`.
All 55 p025 seen-val probability arrays and metrics were exactly reproduced by
checkpoint inference. Both audits record simulator v2.1 and calibration
`629079c179477bd4ac530475f82e9b5288151de664cb534ebc889dd487d30471`.
These are short engineering checks, not formal multi-seed conclusions.
The 86-test suite passes in the complete dependency environment; the requested
`hw1_env` passes the 21 B tests and otherwise retains three existing import
errors due to missing numba in preprocessing test modules.
