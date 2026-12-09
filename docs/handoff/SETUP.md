# Handoff setup

> **Historical document (2026-11-24).** This guide installed the first dataset
> handoff and the early experiment archive for teammates. The text below is kept
> as written. Its branch name, release downloads, `docs/a_handoff.txt` reference
> and Point-SAM status are out of date: work now happens on `main`, and
> `src/srepair/baselines/pointsam_adapter.py` is a complete adapter. The final
> results use the simulator v2.1 dataset, not the dataset installed here. For the
> current setup, see the [README](../../README.md).

Use branch `xinyi0716/data-experiments-handoff`. Run all commands from the repository root. Python 3.11+ is recommended; archive extraction requires the standard-library `data` tar filter (available in current Python 3.11 patch releases and 3.12+).

## Download and install

Download the private repository release assets into a directory outside the checkout:

- `gpu_bulk500.tar.gz`: original processed 500-object GPU dataset.
- `experiments-20261124.tar.gz`: configs, checkpoints, per-object results, audits, and historical protocol/result records.
- `SHA256SUMS.json`: file sizes and SHA-256 digests.
- Optional `source-assets-500.tar.gz`: exactly the 500 frozen source meshes and annotations, excluding unused candidates.

Authenticate GitHub using your own account; no credentials are bundled. Allow approximately 13 GB free disk space for archives and extracted files. Install into a clean checkout so existing results are not overwritten.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r envs/requirements-local.txt
export PYTHONPATH=src
python scripts/install_handoff.py --assets /path/to/downloads
# Add --with-sources if original meshes/annotations are needed.
python -m unittest discover -s tests -p 'test_*.py'
python scripts/validate_object.py --all outputs/scale_gpu/gpu_bulk500/objects --full
```

The preserved environment snapshot is `outputs/scale_gpu/environment_freeze.txt`; this describes preprocessing, not a mandatory platform-independent lockfile. Training was tested with PyTorch 2.10.0 on CPU. The full preprocessing test suite may also need the dependencies listed in `envs/requirements-preprocess-cpu.txt`. Foundation-model code and weights are separate dependencies; current training on the processed dataset does not require those weights.

## Artifact map

| Path after extraction | Contents |
|---|---|
| `outputs/scale_gpu/bulk500.json` | Authoritative frozen object list and acquisition settings |
| `outputs/scale_gpu/gpu_bulk500/objects/ID/` | Processed object records |
| `outputs/scale_gpu/object_file_sha256.json` | Per-file content hashes, relative to `outputs/scale_gpu` |
| `outputs/scale_gpu/delivery_validation.json` | Existing full-schema validation of 500 objects |
| `outputs/training_smoke/` | Initial 32-object setup and configuration |
| `outputs/e1_real_text_dev/` | Representation experiments, three seeds, transformation audits |
| `outputs/e1_diagnostics/` | Oracle, singleton and collision diagnostics |
| `outputs/residual_repair_dev/` | Matched direct/residual controls |
| `outputs/loss_comparison_dev/` | BCE weighting and Dice experiments |
| `outputs/dice_architecture_dev/` | Architecture-by-loss control |
| `outputs/train_scale_32_290/` | Fixed-step data scaling |
| `outputs/train_equal_exposure/` | Matched expected object-exposure experiment |
| `outputs/pre_aws_validation/` | Smoothing baseline, threshold grid, DINO interface smoke |
| `work/scale_cpu/meshes/` and `annotations/` | Optional source assets at original manifest-relative paths |

Earlier `docs/a_handoff.txt` describes the initial CPU pilot only. `configs/protocol.yaml` contains historical scaffold defaults. Neither overrides the released GPU manifest, per-object metadata, or experiment-specific configs. Do not combine CPU and GPU prompt versions.

## Data dictionary

Each object has `points.npy` (2048×3), `gt_mask_set.npy` (text target count×2048), and `gt_mask_instance.npy` (instance count×2048). Corresponding real and simulated prompts are `raw_prompt_text_logit.npy`, `raw_prompt_text_vote.npy`, `raw_prompt_click_logit.npy`, `raw_prompt_click_vote.npy`, `sim_prompt_text.npy`, and `sim_prompt_click.npy`. The `logit` name is historical: these values are probabilities averaged after sigmoid.

`feat_vis.npy` records point visibility; `prompt_vis_click.npy` records click-protocol visibility. `dino_feat.npy` has shape 2048×384. `meta.json` defines ordered targets, split, seen status, source hashes, normalization, exclusions, and model versions. View RGB, depth, camera parameters, sampled face indices, detections, clicks, and visibility records are retained. Unobserved points are not automatically negative evidence; preserve visibility inputs.

## Reproduce or extend experiments

The code intentionally retains the frozen relative `outputs/` layout to reproduce cached comparisons. New runs must use new output directories. Cached reference artifacts are verified by the experiment modules; do not silently replace them with a differently trained model.

```bash
export PYTHONPATH=src
python -m srepair.model.train --manifest outputs/scale_gpu/bulk500.json --objects outputs/scale_gpu/gpu_bulk500/objects --output outputs/recheck_smoke
python -m srepair.model.e1 --smoke-config outputs/training_smoke/config.json --objects outputs/scale_gpu/gpu_bulk500/objects --output outputs/recheck_e1
python -m srepair.model.residual_exp --output outputs/recheck_residual
python -m srepair.model.loss_exp --output outputs/recheck_loss
python -m srepair.model.dice_arch_exp --output outputs/recheck_architecture
python -m srepair.model.scale_train_exp --output outputs/recheck_scale
python -m srepair.model.exposure_train_exp --output outputs/recheck_exposure
```

The last five commands read the original reference outputs in addition to creating new results. For a clean end-to-end regeneration, use a separate checkout and the canonical output names, in the order shown; retain the frozen training-smoke config as the initial E1 specification. Diagnostic and audit modules also use fixed output paths. To rerun `baseline_audit` or `dino_smoke`, first move the existing corresponding `outputs/pre_aws_validation/baselines` or `dino_smoke` directory into an archive location. Do not overwrite released evidence.

`src/srepair/baselines/pointsam_adapter.py` is still a placeholder, not a completed Point-SAM baseline. The training experiments here use text prompts only. See the experiment report for the remaining controls and limits on interpretation.

Historical Chinese-language presentation generators are excluded from the experiment bundle. Their numeric JSON outputs are preserved; the consolidated English report replaces their prose. Code-hash records describe the original run snapshots and may refer to those omitted presentation-only scripts.
