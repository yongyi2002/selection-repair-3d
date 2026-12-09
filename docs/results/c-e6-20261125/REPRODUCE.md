# Reproducing the C/E6 development comparison

This release separates **checking saved results**, **recomputing metrics from saved probabilities**, **actual checkpoint inference replay**, and **training new models**. The reported study contains 18 newly trained PointNet++ runs and 18 reused B small-network references. It evaluates 55 seen-validation objects, not final-test data.

## Artifacts and source version

Download the two ZIPs and their SHA256 sidecars listed in [ASSETS.json](ASSETS.json), then verify them locally before extraction:

```bash
shasum -a 256 -c c_e6_pointnet2_delivery_20261125.zip.sha256
shasum -a 256 -c c_yunxiang_results_20261125.zip.sha256
```

The model ZIP contains `E6_pointnet2/{text,click}/{b_dino,a_no_dino,sim}/seed{0,1,2}/`, including checkpoints, configurations, audits, results, and `val/identity/` probability exports. Its SHA manifest binds every packaged file. The report ZIP contains the full English report, statistical evidence, and `source/c_e6_source_1dd6aba.tar.gz`.

Extract that source archive into a new directory. Its `source/` folder is the **frozen implementation/delivery snapshot associated with this study**, commit `1dd6aba3f54706c608a24605620b1c34a9d8373f`. It includes post-training reporting/audit changes; it is neither a claim about the training-start commit nor a substitute for the current remote HEAD. Scientific model files are bound by each run's `audit.model_code_sha256`. Use this snapshot for the commands below rather than assuming the publication tag has identical implementation files.

Original datasets and B reference weights/exports are not redistributed. Some original absolute paths remain in audit/config JSON as provenance; they are not download links or usable paths on another machine.

## Required data and environment

For probability/GT recomputation, obtain the unchanged V2 prompt / simulator v2.1 data from the team. The manifest is `bulk500.json`, SHA256 `70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b`. Preserve object IDs, point order, target order, category labels, train/validation split, and DINO/PCA scaling. Do not reconstruct a replacement split from the exported predictions.

The recorded E6 training environment was Linux x86 CPU, Python 3.12, PyTorch 2.5.1+cpu, NumPy 1.26.4, and SciPy 1.14.1. CPU and precision differences can affect numerical outcomes. These package versions alone do not guarantee bitwise retraining parity. For the commands below, run from the extracted `source/` directory with its dependencies available and `PYTHONPATH=src`; an editable-package installation is not required.

## Independently rescore the public PointNet++ exports

Set these three paths to your extracted model ZIP and original data:

```bash
export E6_EXPORT_ROOT=/path/to/extracted_model_zip/E6_pointnet2
export E6_DATA_OBJECTS=/path/to/simulator_v21/objects
export E6_DATA_MANIFEST=/path/to/simulator_v21/bulk500.json
```

Run from the extracted source snapshot's `source/` directory:

```bash
PYTHONPATH=src python - <<'PY'
import json, os, sys
from pathlib import Path
sys.path.insert(0, 'scripts')
import analyze_c_e6_comparison as a
models = Path(os.environ['E6_EXPORT_ROOT'])
objects = Path(os.environ['E6_DATA_OBJECTS'])
manifest = Path(os.environ['E6_DATA_MANIFEST'])
assert a.sha(manifest) == '70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b'
val_ids = [r['object_id'] for r in json.loads(manifest.read_text())['objects']
           if r['split'] == 'val' and r['seen'] is True]
gt = a.load_validation_gt(objects, manifest, val_ids)
verified = 0
for protocol in a.PROTOCOLS:
    for arm in a.ARMS:
        for seed in a.SEEDS:
            folder = models / protocol / arm / f'seed{seed}'
            rows, signature, evidence = a.read_run(
                folder, protocol, arm, 'pointnet2', seed,
                ground_truth=gt[protocol])
            assert evidence['independent_gt_recomputation']['verified']
            verified += 1
print({'verified_e6_runs': verified, 'checkpoint_inference': False})
PY
```

Expected count: 18. This checks checkpoint-file binding, probability-file hashes and shapes, object/target/point order, stored metrics, and all seven threshold candidates against the original GT. It computes binary masks with `probability >= threshold`. Empty/empty scores are 1; a one-sided empty mask scores 0. Threshold selection is exact Python `max` with key `(category_macro_iou, -abs(threshold-0.5), -threshold)`; no tolerance is introduced to redefine ties. This procedure reads seen-validation arrays only and does **not** load model state for a new inference pass.

The public handoff layout differs from the original cloud job layout. The original `summarize_c_e6_runs.py` / `analyze_c_e6_comparison.py` command-line interfaces expect original `plan.json` and `development/<run_id>` trees; do not pass the rearranged `E6_pointnet2/` directory to those CLIs. The `read_run` API above is the appropriate interface for the public layout.

## Recompute the full backbone/input comparisons

The full 14 contrasts additionally need the team's original 18 B references, including their checkpoints and exports. Their layout is `E2/{text,click}/{b_dino,a_no_dino}/seedN` and `E3/{text,click}/sim/seedN`. They are not in either public ZIP.

Read the B runs with `read_run(folder, protocol, arm, 'small', seed, ground_truth=gt[protocol])`. Store returned target rows for both backbones in `data[protocol][backbone][arm][str(seed)]`, then call `aggregate_comparisons(data)` from the frozen analysis module. This uses the recorded 5,000 category-stratified paired-object bootstrap draws. Average seeds per object before resampling; report seed SD separately. Keep every run's original selected threshold. The compact [results.json](results.json) preserves group seed scores, category summaries, all contrasts, and bootstrap settings for comparison.

These are descriptive development intervals, without multiplicity adjustment or a correction for repeated validation/model selection. They are not final-test confidence claims, parameter-matched architecture comparisons, or evidence of downstream E5 success.

## Optional: train a new run with the same configuration

Start from the relevant exported `config.json`. Write a **new local config** with only `objects`, `manifest`, and a new `output` directory changed. Keep `device=cpu`. For a DINO run, point `pca` to that run's included `pca.npz` with its adjacent `pca.json`; for a no-DINO run keep `pca=null`. The included PCA SHA is `4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913`.

Preserve the backbone, protocol, source arm, seed, 4,000 updates, optimizer/loss/batch settings, point count, and threshold grid. Use random initialization, not a supplied checkpoint warm start. Avoid overwriting original exports.

```bash
PYTHONPATH=src python -m srepair.model.train --config /path/to/new_local_config.json
```

The explicit `--config` invokes the unified experiment trainer. Retraining or new checkpoint inference is a separate execution and was not performed by the independent probability/GT metric audit. Report its actual environment and measured output differences rather than assuming identity.


## Follow-up: actual checkpoint inference and downstream editing

The original commands above rescore exports; they do not rerun inference. The [follow-up audit](followup/README.md) now records a separate 36-checkpoint forward-pass execution and a six-run PointNet++ E5 extension. Use the updated integration branch for the new scripts; the historical release tag and tarball predate these scripts. The original snapshot `1dd6aba` is now reachable from the integration branch, which also retains B `33981dc` and the original result commit. Model code remains identical to B `79dfa29`.

Unpack the entire original model ZIP, retaining `DELIVERY.json` and `MANIFEST.json`
next to `E6_pointnet2/`. The clean report ZIP contains the inventory template.
The following generates a new local-path inventory without changing original
hashes, configurations or metrics, then actually loads and evaluates all weights:

```bash
python scripts/build_c_e6_replay_inventory.py \
  --model-root /path/to/extracted_models/E6_pointnet2 \
  --summary-template /path/to/extracted_report/audit/strict_e6_summary.json \
  --output /path/to/new/local_replay_inventory.json

OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python scripts/replay_c_e6_checkpoints.py \
  --summary /path/to/new/local_replay_inventory.json \
  --b-reference /path/to/team_B_reference \
  --objects /path/to/simulator_v21/objects \
  --manifest /path/to/simulator_v21/bulk500.json \
  --output /path/to/new/replay_results
```

The B root must contain the E2/E3 layouts described above, including weights;
those weights are supplied separately by the team. Output directories must be
new. The replay never uses original AWS paths from the historical plan fields.
Compare `audit.json`, `run_summary.json` and per-array/per-target differences,
not just a rounded headline score. No frozen exports are overwritten.

The supplement also contains `e5_previous/`, the exact prior E5 summary, plan,
input hashes, GT controls and records required for a self-contained follow-up
comparison (original 3D data and model exports still required). Run:

```bash
python scripts/evaluate_c_e6_downstream.py \
  --review /path/to/new/local_replay_inventory.json \
  --objects /path/to/simulator_v21/objects \
  --manifest /path/to/simulator_v21/bulk500.json \
  --previous /path/to/extracted_followup/e5_previous \
  --output /path/to/new/e5_pointnet2_results \
  --bootstrap 5000
```

This reuses the exact earlier baselines and adds the six real+DINO PointNet++
runs. It does not select new thresholds, refit a model, or evaluate final test.
