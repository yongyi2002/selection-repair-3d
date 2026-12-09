> English translation of [pointsam_runtime_notes.md](pointsam_runtime_notes.md). The original is kept byte-identical because its SHA-256 is bound in `configs/final_test/c_baselines_candidate.json` and `docs/report/c_claim_sources.json`. If the two differ, the original is the record.

# Point-SAM runtime and adaptation notes

2026-11-25. The current implementation uses the official ViT-L weights and runs inference on the local CPU; Point-SAM was not fine-tuned on this project's data. No AWS instance, training job or other paid resource was created; this work had no AWS cost. These notes record the interface implementation and the conditions for reproduction; performance conclusions are produced separately by the unified evaluation script.

## Current valid outputs

- `outputs/pointsam_interface_10_official_color`: 10 seen-train objects chosen by rotating through categories and sorting by ID within each category; 37 text targets (each run with both adaptations) and 78 click instances; 10.15 seconds in total including model loading.
- `outputs/pointsam_seen_val_55_official_color`: all 55 seen-val objects; 239 text targets and 460 click instances; 37.83 seconds in total including model loading.
- CPU, float32, 4 torch threads, the existing 2048 sampled points per object, 512 groups of 64 points each. Surface points were not resampled and point order is unchanged.
- In each folder, `predictions/mask/{text,click}` and `predictions/topk/{text,click}` are the unified evaluation inputs. The click predictions in the two folders are identical; they are stored twice only to fit the unified two-protocol evaluation interface.
- Raw logits, the predicted quality scores of the three candidates, the selected candidate index, the original exact click xyz and the coordinate normalization parameters are kept in `objects/<ID>/`.
- The `write_prediction` sidecar binds the point array, target order, original prompt, visibility and prompt_version; later validation reads every bundle back.

The earlier `pointsam_timing_one`, `pointsam_interface_10` and `pointsam_seen_val_55` used the click coordinates in the scaling radius, which could make the text branch depend on GT-assisted clicks as well; they are retired. The later `*_geometry_only` runs fixed the coordinates but still used the old demo's RGB [0,1] convention, while the official training/evaluation configuration uses [-1,1]; they are retired too. The old evidence is kept with `SUPERSEDED.json`; which convention to keep was not chosen by looking at IoU.

## Official source and weights

Source folder: `/Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/Point-SAM`.

Pinned source revision: `25f4fd9675479f3c951e830771595855ff7ed466`.

Weight file: `/Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/model.safetensors`.

Official download: [yuchen0187/Point-SAM/model.safetensors](https://huggingface.co/yuchen0187/Point-SAM/resolve/main/model.safetensors). File size 1,244,245,632 bytes; SHA256: `bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2`. Loaded with safetensors under a strict key and shape check; 311,042,348 parameters were counted. All weights in the model instance come from this file; no timm pretrained weights are downloaded separately.

The code repository is labeled [MIT](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/LICENSE) and the [HF model card](https://huggingface.co/yuchen0187/Point-SAM) is labeled Apache-2.0; record them separately.

## Full input convention check

1. **Coordinates**: center on the arithmetic mean of `points.npy` only, and divide by the largest Euclidean distance of a sampled point from that center, giving a unit sphere of radius 1. This is not the bbox center and there is no factor of 2. It matches the official [transforms.py L56–68](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/datasets/transforms.py#L56) and [eval_kitti.py L82–88](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/evaluation/eval_kitti.py#L82). Official training normalizes a denser point cloud before sampling, while this project provides only a fixed 2048 points, so the formula matches but the supporting point set is not identical.
2. **Exact clicks**: read `instances[*].per_view[*].clicks[*].xyz` from `clicks.json` and match by instance_id to `meta.instance_targets`. The original count and positions are kept, with only the geometric transform above applied; `point_index` is never substituted, and clicks are not clipped or snapped. The normalization center and radius do not depend on any click. A click may lie slightly outside the unit sphere of the sampled points; this is not silently corrected. If a coordinate falls outside the [-1,1] cube allowed by the official positional encoding, the run must fail explicitly rather than use GT to change the coordinate.
3. **Rendered RGB → point RGB**: use `visibility_by_view.npy` and the camera R/t/K, sampling only in views where the point is visible and inside the image. The projection formula is the same as this project's `preprocess.visibility.project`; bilinear lookup uses the pixel center `xy-.5`, and views are averaged. The external adapter receives RGB [0,1]; unseen points are filled with gray .5. This input is color derived from this project's renders, not the original mesh vertex color.
4. **Model color**: the backend then applies `(rgb01-.5)/.5`, giving [-1,1]; unseen gray .5 becomes 0 in the model. The authoritative basis is the official [NormalizeColor L71–83](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/datasets/transforms.py#L71), the [training config mean/std=.5](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/configs/dataset/partnet.yaml#L9), the [validation config](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/configs/dataset/partnet_val.yaml#L9) and [eval_kitti.py L73–79](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/evaluation/eval_kitti.py#L73). The older [inference.py](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/evaluation/inference.py) and the demo only divide by 255, an inconsistency inside the source; this work explicitly adopts the training/official evaluation convention and does not choose the color range by comparing validation IoU.
5. **Feature shape**: the features passed to `pc_encoder(coords,features)` are RGB only, three channels; xyz must not be concatenated again. The official [KNNGrouper L103–120](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/model/common.py#L103) already concatenates local relative xyz with RGB to form the 6 channels PatchEmbed needs.
6. **Model parameters**: ViT name `eva02_large_patch14_448`; PatchEmbed 6→512; encoder output 256; TwoWayTransformer depth 2/embed 256/head 8/MLP 2048; MaskEncoder 256; MaskDecoder 256. The constructor argument order was checked item by item and matches the [official config](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/configs/model/default.yaml). The 512/64 grouping comes from the [README's recommended inference settings](https://github.com/zyc00/Point-SAM#evaluation-and-inference), but the config file actually says 1024/256; this is an explicit adaptation difference that strict weight loading would not detect. This cannot be called a full reproduction of the official configuration or of the paper's metrics.

## Prompts, candidates and the GT boundary

- Click protocol: the existing positive clicks are passed in at once; no extra points are sampled from GT or error regions. The official `PointCloudSAM.forward` is not called, because it uses GT internally to generate follow-up prompts.
- Text mask adaptation: although its file name contains "logit", `raw_prompt_text_logit.npy` actually holds [0,1] probabilities. Invisible points are first set to 0, values are clipped to [1e-4,1-1e-4], converted to log-odds and fed to the official MaskEncoder; the sparse point prompt is empty. The fourth channel of the official [MaskEncoder](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/model/prompt_encoder.py#L69) is indeed a raw logit with no internal binarization. This is a genuine soft-mask interface, not a fake placeholder.
- In mask mode, invisible points are negative evidence of about -9.21, **not unknown**; the official mask encoder has no counterpart of this project's visibility channel, and this must be disclosed as a limitation.
- Text top-k adaptation: fixed k=4, taking the highest-scoring points among visible points with score > 0; ties are broken by the fixed point order; if none qualify the prediction is empty, with no positive prompt invented. There is no spatially spread selection and the answer plays no part in choosing points.
- All modes currently use the public `predict_masks` default `multimask_output=True`, producing three candidates from tokens 1–3, selected only by the argmax of predicted IoU. GT plays no part in choosing the mask.
- This three-candidate strategy is an explicit unified adaptation, not a verbatim reproduction of the official step-by-step interactive strategy. The official [forward L165–178](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/model/pc_sam.py#L165) uses multiple masks only on the first step and the single token-0 mask afterwards; the [decoder](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/pc_sam/model/mask_decoder.py#L83) slices according to that switch. In particular, mask-only input, multi-point top-k and several clicks at once are this project's protocol and must not be presented as a reproduction of the official interactive evaluation.
- Point-SAM itself has no language encoder connected here; both text adaptations use the same existing text prompt scores. Its predictions should not be called native Point-SAM text understanding.
- Sigmoid scores are exported as float32; at the logit boundary near 0, the equivalence between the official `logits>0` and the unified evaluation's `prob>=.5` is preserved. The 12 unit tests include a check of this boundary.
- This inference program never reads GT arrays and refuses the test split. Only the unified evaluation program reads GT to compute metrics. The existing clicks themselves were produced under the course's agreed GT-assisted click protocol, so the data generation cannot be claimed to be completely GT-free.

## Portable CPU implementation and scope of verification

The official installation uses CUDA torkit3d and Apex; neither was compiled for local inference. Portable mode provides FPS and batch gather through explicit in-process module replacements and keeps the native `torch.nn.LayerNorm`; no official source file was modified. KNN is already the official torch.cdist/topk implementation.

FPS is greedy sampling that updates the minimum squared distance at each step, starting from index 0. The [CUDA kernel](https://github.com/Jiayuan-Gu/torkit3d/blob/235ecf60497271136f5552cb45bb7cf75ab1cb09/torkit3d/csrc/cuda/sample_farthest_points_kernel.cu) of the official pinned submodule also starts from 0. However, CUDA picks among tied maximum distances by thread/reduction tree, while torch.argmax takes the first global index; **tie order is not equivalent**. Floating-point precision and fused LayerNorm can also cause differences, so this cannot be called a numerical reproduction of CUDA. MPS is not available on this machine and the MPS path was not verified.

Automatic GT point sampling would use Chamfer; this adapter's entry point for it raises an error on purpose to prevent misuse. Random seed torch=0, with no inference augmentation, no dropout, no random resampling and no choice of objects by performance. Across devices, nearest-neighbor/FPS tie results still cannot be guaranteed identical by the seed.

Performed: strict weight loading; 12 unit tests; inference on the 10-object interface set and on the 55 seen-val objects; per-bundle checks of identity, point order and target order, exact xyz, geometric normalization and the predicted-quality argmax. The cached decoder path and the official `predict_masks` in the same portable backend give elementwise differences of 0 for click and mask outputs; this check only proves the cached path is consistent and **does not prove consistency with CUDA or of all preprocessing**; preprocessing was checked item by item as described above.

## Pretraining data overlap

The official paper and data configs include PartNet, PartNet-Mobility, ShapeNet and others; the list of training objects has not been fully published. This project's PartNet/ShapeNet objects may therefore have appeared in its pretraining. It should be described as "the official pretrained model, not fine-tuned on this project", and strictly unseen-object zero-shot generalization must not be claimed. See the [paper](https://arxiv.org/abs/2406.17741) and the [official training data release status](https://github.com/zyc00/Point-SAM#release-schedule).

## Environment and installation for this run

Existing Python: `/Users/twentee/Documents/Codex/2026-11-20/genj/work/dog_motion_pilot/.venv/bin/python`. The dependencies of that venv were not modified; new dependencies were all installed into `/Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/deps` and loaded first through PYTHONPATH.

Actual versions: Python 3.12.14, torch 2.15.0, torchvision 0.29.2, numpy 2.3.5, scipy 1.18.1, Pillow 13.0.0, timm 1.0.22, safetensors 0.8.0, huggingface_hub 0.36.0. `environment.json` is recorded in the valid 10-object folder.

In an existing environment with the base numpy/scipy/Pillow/torch above, the isolated dependencies are installed with:

```bash
/Users/twentee/Documents/Codex/2026-11-20/genj/work/dog_motion_pilot/.venv/bin/python -m pip install --target /Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/deps --no-deps timm==1.0.22 torchvision==0.29.2 safetensors==0.8.0
/Users/twentee/Documents/Codex/2026-11-20/genj/work/dog_motion_pilot/.venv/bin/python -m pip install --target /Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/deps huggingface_hub==0.36.0
```

If the source or weights are missing, clone the official repository and check out the pinned commit, download from the HF address above, and verify the SHA256. The existing folder and weights are complete; do not overwrite the evidence again.

Run the 10-object interface from the project worktree; the output folder must not exist:

```bash
PYTHONPATH=src:/Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/deps /Users/twentee/Documents/Codex/2026-11-20/genj/work/dog_motion_pilot/.venv/bin/python -m srepair.baselines.pointsam_predict --data data/v2_prompt_intermediate/bulk500/objects --out outputs/pointsam_interface_10_REPRO --source /Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/Point-SAM --checkpoint /Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/model.safetensors --portable --split train --limit 10
```

The same command with `--split val --limit 0 --out outputs/pointsam_seen_val_55_REPRO` runs all of seen-val. The program has no test option, and this entry point must not be modified to reach test. Any final test run goes through the team's separate freeze and run-log procedure.

Unified validation evaluation example; only this step reads seen-val GT:

```bash
PYTHONPATH=src /Users/twentee/Documents/Codex/2026-11-20/genj/work/dog_motion_pilot/.venv/bin/python -m srepair.eval.evaluate --objects data/v2_prompt_intermediate/bulk500/objects --output outputs/pointsam_seen_val_eval_REPRO --allow-intermediate-prompts --protocol both --prediction pointsam_mask=outputs/pointsam_seen_val_55_official_color/predictions/mask --prediction pointsam_topk=outputs/pointsam_seen_val_55_official_color/predictions/topk
```

At the current scale the CPU is enough to run and evaluate everything; no AWS is needed for this. The runtimes cover only Point-SAM color lookup, encoding, decoding and writing to disk, not the upstream 2D prompt generation, and cannot be extrapolated directly to large scenes or a hundred thousand points.
