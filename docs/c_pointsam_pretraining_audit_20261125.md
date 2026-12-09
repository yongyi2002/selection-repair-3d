# Point-SAM pretraining provenance and overlap audit

Audit date: 25 November 2026. Read-only review of primary sources and existing local metadata; no training, inference, large dataset downloads or AWS operations.

**Dataset-family exposure is documented. Exact overlap with our 55 validation objects remains unverified.** These are different statements: the uncertainty concerns checkpoint-specific object membership, not whether the Point-SAM paper names PartNet and ShapeNet as training sources.

## Artifact identity

The project uses source revision `25f4fd9675479f3c951e830771595855ff7ed466` from the [official repository](https://github.com/zyc00/Point-SAM/tree/25f4fd9675479f3c951e830771595855ff7ed466). Its README links the ViT-L model on Hugging Face.

The [official weight upload](https://huggingface.co/yuchen0187/Point-SAM/commit/eb099bdc7ac51be44154f935c378020c0b77babc), dated 16 June 2024, records:

- File: `model.safetensors`, 1,244,245,632 bytes.
- SHA-256: `bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2`.

These match the already recorded project checkpoint identity in `docs/pointsam_runtime_notes.md`. This audit did not download the weights again. A matching weight hash identifies the artifact; it does not identify its training objects.

## What the paper establishes

[Section 4 and Table 1 of the official paper, version 2](https://arxiv.org/html/2406.17741v2#S4), report the following training inputs:

| Source | Reported point clouds | Relevant qualification |
|---|---:|---|
| PartNet | 16,442 | Training split; retain ShapeNet-derived objects with textured meshes; use all part hierarchies. |
| PartNet-Mobility | 2,163 | Scissors, refrigerators and doors are held out for evaluation. |
| ScanNet | 1,198 | ScanNet200 training scenes. |
| ScanNet-Block | 24,328 | Blocks constructed from training scenes. |
| Fusion360 | 35,000 | Existing labeled synthetic data. |
| ShapeNet | 20,000 | Pseudo-labeled shapes produced by the data engine. |

This is a paper-level description. It is not a checkpoint-specific manifest or a list of canonical shape IDs. In particular, the released weight above predates the December 2024 paper revision; this review does not assume that every later-reported training detail applies to that exact artifact. [Paper version history](https://arxiv.org/abs/2406.17741).

## What the fixed code does and does not establish

The checked revision contains several alternative configurations:

- [`large.yaml`](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/configs/large.yaml) selects `partnet`; [`partnet.yaml`](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/configs/dataset/partnet.yaml) points to `SeaLab/partnet-shapenet`, split `train`.
- [`voronoi_large.yaml`](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/configs/voronoi_large.yaml) selects [`mixture.yaml`](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/configs/dataset/mixture.yaml): Fusion360, ScanNet-Block, ScanNet, PartNet and ShapeNet.
- [`ground_truth.yaml`](https://github.com/zyc00/Point-SAM/blob/25f4fd9675479f3c951e830771595855ff7ed466/configs/dataset/ground_truth.yaml) instead includes PartNet-Mobility and omits ShapeNet pseudo-labels.

These files were also inspected in the existing local checkout after confirming its Git revision. They establish available training recipes, **not which recipe, overrides, dataset revisions or filtered rows produced the downloaded checkpoint**. The model release provides no binding training manifest that resolves this ambiguity. The [model card](https://huggingface.co/yuchen0187/Point-SAM/raw/main/README.md) contains licensing and a paper citation; the [model file tree](https://huggingface.co/yuchen0187/Point-SAM/tree/main) contains the README, Git attributes and weights, without a training-object roster.

## Some data are public, but a usable identity mapping is missing

The repository still describes training-data publication as forthcoming in its [release schedule](https://github.com/zyc00/Point-SAM#release-schedule). That wording alone is insufficient to conclude that no training data are public.

[`SeaLab/ShapeNet`](https://huggingface.co/datasets/SeaLab/ShapeNet), referenced by the official configuration, is publicly browsable with **19,731 training rows**. Its published [README/schema](https://huggingface.co/datasets/SeaLab/ShapeNet/blob/main/README.md) lists `xyz`, `rgb` and `mask`, rather than canonical ShapeNet object IDs. The [data tree](https://huggingface.co/datasets/SeaLab/ShapeNet/tree/main/data) lists ten Parquet shards and no separate ID mapping. A [dataset revision](https://huggingface.co/datasets/SeaLab/ShapeNet/commit/09012a266ac035d04ba98ebe9556d976cbd167bb) changes the row count and shards, but does not bind that revision to the Point-SAM weight. Public data availability therefore does not prove that this checkpoint trained on every published row.

The PartNet dataset endpoint was not accessible through the web reader during this audit; that does not establish that it is private or nonexistent. Parquet contents and custom file metadata were not downloaded or inspected. No claim is made that an undiscovered mapping cannot exist elsewhere.

## Consequence for our evaluation

The local `data/v21_release/simulator_v21/bulk500.json` contains 55 distinct seen-validation object IDs across Bookcase, Chair, Lamp, Mug, Sofa and Table. Its SHA-256 is `70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b`. Only manifest/metadata were read for this check. Our project’s `val` label does not prove exclusion from another model’s pretraining.

**Object-level deduplication cannot be completed from the audited public materials.** It requires a roster tied to the exact checkpoint and a mapping to our canonical assets, including filtering and dataset revisions. Neither a common category name nor a point-cloud byte mismatch establishes object-level membership or exclusion. No overlap count or overlap-free subset is reported.

Recommended report wording:

> We evaluate the official pretrained Point-SAM checkpoint without project fine-tuning. Its paper explicitly reports training on PartNet, PartNet-Mobility and ShapeNet-derived data, among other sources. The release does not provide a checkpoint-bound object-ID manifest sufficient to audit overlap with our 55 validation assets. We therefore report it as an externally pretrained system baseline, without claiming strict unseen-object zero-shot evaluation. Exact overlap is unknown; neither zero overlap nor confirmed contamination is established.

This qualification concerns the external Point-SAM baseline. It does not change our recorded splits, prediction values or E6 comparisons, and it does not establish that any observed performance difference is caused by pretraining overlap.
