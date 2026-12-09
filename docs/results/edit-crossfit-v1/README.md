# Cross-fitted B02 repair probabilities on train (edit-learning extension)

Completed 2026-11-27 by B under the confirmed revision 4 of the post-freeze
edit-learning entry (`docs/decisions.md` on `yongyi/b-model-experiments`,
confirmed at `e8d0b5a`, protocol text identical to `b42bdb9`). These
probabilities are the "cross-fitted repaired" source (50%) of the editing-network
training inputs. No editing network was trained, no held-out object was read,
and no test array was opened.

## What was run

- Code: `src/srepair/edit/crossfit.py` (SHA-256 `995db7cc…`) and
  `src/srepair/edit/check_crossfit.py`, on branch `yongyi/b-edit-extension` cut
  from `freeze-2026-11-28` (`07b031e`). Nothing under `src/srepair/model/`
  changed; its `data.py` hash `dedc9852…` matches the frozen B02 runs.
- Folds (`folds.json`): seen train objects grouped by category in ascending
  name order; within a category, IDs sorted by SHA-256 hex of the UTF-8 object
  ID; one counter runs across categories and fold = counter mod 5. Each fold
  holds out 58 objects; every category differs by at most one object between
  folds.
- Fold models: the frozen B02 seed-0 configuration, retrained with the unchanged
  trainer on the four other folds (232 objects). Relative to the frozen config,
  only `train_ids`, `pca` (null, so the trainer refits DINO PCA and feature
  scale on exactly the 232 objects) and `output` change; the code rejects any
  other change. Seed 0, 8,000 updates, CPU, four threads.
- Prediction: each fold model predicts its 58 held-out objects with real click
  prompts. Outputs are float32 probabilities, not thresholded, in
  `meta.json/instance_targets` row order and `points.npy` point order.

## Checks

| Check | Result |
| --- | --- |
| Full-train refit with the same tooling reproduces the frozen B02 PCA | max abs difference 0 (mean and components); scale 10.693102285014964 in both |
| This module's inference path reproduces each fold trainer's own val export | max abs difference 0 for all five folds |
| Each train object predicted by exactly one fold that did not train on it | 290 objects, 2,484 targets; fit and held-out IDs disjoint per fold |
| Arrays | float32, shape (targets, 2048), finite, in [0, 1]; SHA-256 recorded per file in `oof_index.json` |
| Unit tests (`tests/test_edit_crossfit.py`) | 4 pass, including loading every fold subset through the unchanged trainer |

Per-fold details (`oof_index.json`): fold PCA explained variance at 64
components 0.822 to 0.825, feature scale 10.61 to 10.81, training 526 to 555 s
each. Each fold trainer also selected an output threshold on seen val as it
always does (0.3 to 0.7); it is recorded but not used, since editing inputs use
soft probabilities. Runs record `working_tree_dirty: true` because the new
`src/srepair/edit/` files were untracked at run time; the model code hashes in
each run's audit equal the frozen ones.

## Why cross-fitting (train objects, threshold 0.4 of frozen B02 seed 0)

| Category-macro on 290 train objects | IoU | Precision | Recall |
| --- | --- | --- | --- |
| Cross-fitted (out-of-fold) | 54.66 | 65.67 | 76.15 |
| Frozen B02 seed 0, in-sample | 61.89 | 70.50 | 79.21 |

For reference, frozen B02 seed 0 scores 55.60 on seen val, and the five fold
models score 54.44 to 56.20 on seen val. Out-of-fold IoU per held-out fold is
52.21 to 57.64. In-sample predictions are about 7 IoU points better than what the
model achieves on objects it has not seen; out-of-fold predictions match
seen-val quality. This comparison is descriptive and uses train objects only.

## Files

- `folds.json`: fold rule, IDs and ID hashes (SHA-256 `dd06ea78…`).
- `oof_index.json`: per-object fold, path, shape and hash; per-fold checkpoint,
  PCA and scale hashes (SHA-256 `116b4e73…`).
- `crossfit_check.json`: the comparison above (SHA-256 `d58dce80…`).
- `run.log`: training log.

The arrays and fold checkpoints (51 MB, `edit_crossfit_v1.tar.gz`, SHA-256
`52209b67dd1a5c66d449f93fcf3fc4ce8091012cdb7f8e9ffba474b5e1e5bd38`) are kept
outside Git. Reproduce from the repository root with
`PYTHONPATH=src python -m srepair.edit.crossfit all --base-run <frozen B02 seed-0 run> --out <new dir>`.
