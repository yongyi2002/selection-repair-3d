# Independent AWS editing-network package audit

**Result: package integrity and checkpoint metadata PASS. Checkpoint inference replay has not been performed by this audit.** This result does not establish edit quality, guard non-degradation, held-out admission, or end-to-end latency.

## Scope and immutable identities

This audit reads the delivered archive, JSON metrics/configuration, Git source blobs and checkpoint state dictionaries. It does not import production modules, construct a network, call a forward pass, read original geometry/feature/held-out arrays, train, run any solver, or change the supplied artifacts. Only this `package_audit/` directory is written.

| Identity | Value |
|---|---|
| Training/source commit | `1a6454542c22208984288db32b73d6579edff4f5` |
| Archive | `edit_runs_v1.tar.gz` |
| Archive SHA-256 | `56144385588dfb979b93d6c47f517ced4f621b83641359fc7acc4e1debcabb38` |
| Lambda-freeze SHA-256 | `e66e32f2795c139fc0c5c03b7d720034226ca0192b0071ea7a7c8bd6e53ae382` |
| Declared held-out-list freeze SHA-256 | `fad4e6ce5232a58fda63024fb15e0bfbef593d6338bac9b9f3b558e0421e8b4c` |
| Full-train PCA SHA-256 | `4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913` |

The held-out and PCA identities above are consistent declarations in the package, not an independent verification of their original file bodies. Those bodies are not included here.

## Checks completed

- The leaf manifest exactly covers all **67** extracted files, without missing or extra leaves, and every SHA-256 matches. Outer and archived `selection.json` are byte-identical.
- All **9** run directories have matching full-run settings and **13** loadable checkpoint states. Each checkpoint's SHA matches its `results.json`; its embedded configuration, updates, gates and input-source-plan hash match the companion files. Every stored state tensor is finite. A has **179,011** parameters and B **179,299**.
- All seven code hashes in every run audit match both the exact Git source commit and current source bytes: `b_data.py`, `b_networks.py`, `b_train.py`, `b_soft.py`, `c_metrics.py`, `c_comparators.py`, and `model/pointnet2.py`. The soft-cache metadata additionally binds the unchanged `_frozen_drag_solver.py` to that commit. Every run declares a clean training checkout and no test/held-out read.
- Training configuration is consistent: train 290, batch 4, data seed 0; seed-0 screening covers both networks × two learning rates × 10k/20k updates. Both selected settings are learning rate `3e-4`, 20k updates; editing seeds 1 and 2 complete each selected setting. The extra independent A/`1e-3`/seed-0 10k run has **bitwise-identical weight tensors** to that screening run's 10k snapshot. This is the one explicit snapshot-prefix equivalence check, not a separate equivalence experiment for all settings.
- The fixed 50/20/15/15 input-source recipe, source-plan hash and 39,728 valid target-drag pairs agree across all runs. All run metadata agree on the OOF-index, train-reference, val-reference and full-train-PCA hashes.
- The declared `(lambda_h, lambda_a) = (100, 1)` and lambda-freeze hash agree in selection, B checkpoints, B run gates and both soft-cache manifests. The manifests declare 2,483 train-cache NPZ files and 1,377 seen-val-cache NPZ files. **Those NPZ bodies are not in this archive.**
- All **12** evaluated checkpoint tables have exactly **22,032** distinct rows: 55 objects, 459 valid targets, three repair-input seeds and 16 drags, at the declared editing seed. No condition is duplicated or missing relative to the delivered val-cache manifest. All rows contain finite metrics.
- An independent standard-library implementation reconstructs aggregation in the registered order: drag → target → repair seed → editing seed → object → equal-weight category mean. Per-state mean and per-object metrics match the saved results within `1e-12`. All three selected editing seeds together match the delivered seen-val means and per-category metrics; the maximum mean discrepancy is below `6e-17`.
- The screening selection and stop decision independently reproduce: minimum seen-val balanced error, ties within `1e-4` to fewer updates and then learning rate `1e-3`; both networks beat comparator 4, so continuation is permitted and B remains primary.

## Six selected checkpoint identities

Paths below are relative to the extracted `edit_runs/` directory. The machine-readable [`selected_checkpoints.json`](selected_checkpoints.json) also records their absolute local paths.

| Network | Editing seed | Checkpoint | SHA-256 |
|---|---:|---|---|
| A | 0 | `stage1/A_lr3e-4_seed0/updates_20000/checkpoint.pt` | `3d100e909ecc72d2b68d26e535c92e0dbc622fa34a42e019773ed29366c79e90` |
| A | 1 | `stage2/A_lr3e-4_20000_seed1/updates_20000/checkpoint.pt` | `3df9d42c8b139347e1e421b3d85734ab7e08b173a0e0866fec3d086e571203e4` |
| A | 2 | `stage2/A_lr3e-4_20000_seed2/updates_20000/checkpoint.pt` | `ee2fc074428351efc795a12a5b223c74fbd08590dbb121ced3bf4a27417405e1` |
| B | 0 | `stage1/B_lr3e-4_seed0/updates_20000/checkpoint.pt` | `02b89b0de77398bc7665213ecb5918f4ae49f7e74367a4c51b26af427797e5f8` |
| B | 1 | `stage2/B_lr3e-4_20000_seed1/updates_20000/checkpoint.pt` | `46e3412ff329dc0615a148ce6ad445857192272443b4457508303b301f075a02` |
| B | 2 | `stage2/B_lr3e-4_20000_seed2/updates_20000/checkpoint.pt` | `353db6eb45e36a56d0d69690585f1f06a160aac1ec6411a83af63c80e0c7bdf7` |

The independently reaggregated selected seen-val balanced errors are A `0.17716642958810072`, B `0.1779308772264527`; the delivered comparator-4 scalar is `0.2017023749151645`. Comparator 4's scalar is checked for internal consistency here, not recomputed from geometry. Lower primary error alone does not satisfy the protocol's quality-guard criterion.

## What is still required for actual checkpoint replay

1. **Coordinate references are missing.** The source `b_train.evaluate` saves per-condition metrics in `val_rows.json`, but not raw per-point predictions or control-clamped predictions. A C forward pass can compare its reconstructed metrics with these tables, but cannot report maximum/RMS coordinate discrepancy or bitwise agreement against the original AWS predictions from this archive. To perform that comparison, the original corresponding coordinate outputs must be supplied, or the report must explicitly mark coordinate-level original-output comparison unavailable. Newly computed C outputs must not be described as original AWS references.
2. **B's soft-ARAP inputs are missing.** `soft_val_meta.json` supplies per-file hashes, not the 1,377 NPZ bodies. B requires their positions as both residual input and baseline output. Replay needs either those original cache files or an independently logged reconstruction with frozen geometry, probabilities, controls, solver, lambda and 20 iterations. An independently reconstructed cache must be identified as such; agreement with the supplied original hashes must be measured rather than assumed.
3. **Shared original inputs are outside this package.** The original 55 seen-val objects (points, DINO features, visibility, GT for scoring), teacher-reference NPZ files, three B02 repair probability sets, and frozen full-train PCA/feature scale must be mapped from separately verified local artifacts. The AWS absolute paths in the delivered configs require a transparent, hash-preserving local path mapping.
4. **Full training-input and held-out provenance require separate artifacts.** The OOF index/body, train reference bodies and frozen held-out object/deduplication list are not packaged. Their recorded hashes agree across runs, but this package alone does not prove their content or timing. `b_train` checks held-out-freeze existence and records its digest; it does not validate the list or deduplication content. That validation belongs to the separate stage-2 evidence. No held-out array was opened in this audit.
5. **The actual manifest bytes are not bound explicitly by `b_train`'s result audit.** The manifest appears as an AWS path in configuration; there is no separate manifest-SHA field in `results.json` or checkpoints. The independently verified input bundle must supply that binding. This limitation does not alter source or package checks.
6. **Timing has a narrower scope.** Saved evaluation forward time excludes comparator-4 solving and cached preprocessing. It cannot establish B's end-to-end latency or a speedup.

These are limits of what the supplied archive contains, not permission to rerun or tune a held-out experiment. Independent replay is restricted to seen-val, and no held-out admission is established by this document.

## Reproduction and evidence

Run from the source checkout, using a Python environment with PyTorch available:

```sh
/Users/twentee/Documents/Codex/2026-11-20/genj/work/dog_motion_pilot/.venv/bin/python outputs/c_editor_replay_20261128/package_audit/audit_package.py
```

This audit used PyTorch **2.15.0** solely for `torch.load(map_location='cpu', weights_only=True)` and finite/equality checks on stored tensors. It did not use that version for inference or claim environment-matched numeric replay. The training metadata declares PyTorch `2.5.1+cpu`, NumPy `1.26.4`, Python `3.10.12`, four Torch CPU threads on AWS x86-64 Linux.

- [`audit_package.py`](audit_package.py): executable independent audit; SHA-256 `0e512dc0b0ed1f23811262dfb32725fa85c6b20454f0d4e9d86f870206efa369`.
- [`package_audit.json`](package_audit.json): full receipt; SHA-256 `fa7e8832aba03d062b59e47fb0b576225b73c3754cdc33765c8ab2f21d2674e0`.
- [`selected_checkpoints.json`](selected_checkpoints.json): six selected checkpoints; SHA-256 `7f860f826829193c577905d2538aa8dbf97bc3d97165afe7b68467ab5dd05e99`.
