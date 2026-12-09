# Selection Repair: Experiment and Dataset Handoff

Date: 2026-11-24. Status: development experiments completed; final evaluation remains unopened.

## Main finding

A consistent GPU preprocessing pipeline has produced and validated 500 objects. The current small repair network reaches **38.96% category-macro IoU** on 55 seen-validation objects after training on 290 objects. Visible-neighbor smoothing achieves **38.05%**. The paired object-bootstrap interval for the difference is **[-0.36, 2.23] percentage points**: these experiments do not establish an advantage over this non-learning baseline.

All reported model comparisons below use seen validation, not held-out test performance. Extensive adaptive reuse of this validation set makes confidence intervals descriptive. No general claim of unseen-category generalization or successful editing is supported yet.

## Research question and scope

Can a network recover a complete semantic part from an incomplete, noisy 3D prompt, and what roles do confidence representation, lifted visual features, and training-prompt source play? Current training uses real text-derived prompts and same-name part unions. Click-derived data are available, but click-model evaluation is unfinished. Point-SAM integration, formal DINO controls, simulated-versus-real training comparisons, and downstream editing evaluation remain open.

## Earlier exploratory phase

Before the frozen real-prompt benchmark, the project compared language editing, direct displacement prediction, and mask-guided scripted deformation. Historical chair experiments reported 18.2% versus 57.9% editing success for direct displacement versus mask-based editing. A single-seed chair learning curve reached 512 objects, but object count and update count changed together. Later cross-category pilots used 13 training and 21 development objects. Standard synthetic prompts reached 81.3% success, while simulated brush prompts reached only 9.5%; scaling confidence by 0.8 reduced success to 2.4%. These findings motivated the current task. They use different protocols and metrics and must not be compared numerically with the IoU table below. Historical protocol/result JSON files are included in the experiment archive for provenance.

## Dataset and frozen preprocessing

The processed release contains 500 unique objects, 2,048 points per object, eight 448-pixel views, real text and click prompts, simulated prompts, and 384-dimensional DINOv2 features. Categories: Chair 100, Table 100, Lamp 70, Sofa 50, Mug 40, Bookcase 40, Bed 50, Guitar 50.

| Split | Objects | Use |
|---|---:|---|
| Seen train | 290 | Training; includes the original 30 development objects |
| Seen validation | 55 | All current method development |
| Seen test | 55 | Frozen; no semantic evaluation for tuning |
| Unseen test | 100 | Bed and Guitar; frozen |

Splits are object-level. All parts and prompts for an object stay together. The source population is filtered for supported opaque geometry, at most 80,000 faces, 2–64 masks, and at most 40 MiB per GLB. This limits representativeness. Leaf mask annotations define instances; same-name leaves define text target sets. Annotation exclusions remain recorded. Geometry-based deduplication is heuristic, not a proof of semantic independence.

Models: Grounding-DINO tiny, SAM ViT-B, DINOv2 ViT-S/14. The frozen text policy is `context__non_enclosing__quality`: category-conditioned queries, fixed enclosing-box suppression, and SAM quality-based candidate choice without target-GT selection. Original CPU prompts failed the collision gate (60.7% versus a 50% maximum). Twelve candidate strategies were evaluated using six development objects for selection and 24 for confirmation. The chosen strategy passed the original and near-collision gates. GPU confirmation IoU was 0.4102, near-collision rate 7.37%, and 3,840 independent visibility rays passed review. CPU/CUDA detector differences were investigated; the released 500-object collection uses the GPU version consistently.

The files named `raw_prompt_*_logit.npy` store **mean(sigmoid(SAM logits)) across visible views**, not raw logits or sigmoid of mean logits. An empty detection contributes zero; an unobserved view is excluded. Visibility uses exact projected subpixel geometry with tolerance 1e-6. Click prompts use the documented GT-assisted view/click placement protocol; they are not an autonomous text baseline.

## Model and evaluation

The present model is a newly specified 11,937-parameter local-neighbor/global-context network, not an exact reproduction of the earlier approximately 15,000-parameter exploratory model. Inputs include coordinates, prompt, visibility channels, and 16-neighbor statistics. Training uses Adam, learning rate 0.001, batch size four, and uniform object sampling followed by uniform target sampling. Most comparisons use seeds 0, 1, and 2. Residual variants add a learned correction to the logit of the prompt clamped to [0.01, 0.99], with a zero-initialized output layer.

Scores are averaged across targets within objects, objects within categories, then categories, unless explicitly marked object-macro. Three-seed means and seed variation are distinct from the 2,000-draw category-stratified object bootstrap; targets from one object stay together. Harm is newly introduced false-positive foreground relative to the original prompt, with the experiment's all-point denominator; it is not interchangeable with background FPR. Raw metadata and per-object metrics are included for exact definitions.

## Experiment inventory

| Experiment | Configuration and result | Interpretation |
|---|---|---|
| Engineering smoke | 32 train / 55 validation; 300 steps; seed 20261124; object-macro IoU 34.15% vs raw 35.63% | Training and evaluation work; different aggregation from later rows |
| E1 representations | 32 train, 1,500 steps, three seeds: raw 28.15%, binary 26.20%, probability augmentation 29.09%, rank 25.88%; raw prompt 34.59% | None improves raw prompts; invariance alone does not ensure useful repair |
| E1 diagnostics | Zero-prompt IoU 0.39%; visible-GT oracle 83.43%; five of six singletons fit to approximately 98–100%, Mug 71.58% | Oracle is privileged diagnosis, never a method score |
| Residual design | Matched zero-head direct 28.53%, residual 26.36%, both BCE+Dice | Residual parameterization alone is insufficient |
| Loss comparison | Residual BCE+Dice 26.36%, 0.25 BCE+Dice 32.48%, Dice only 35.99% | Loss choice substantially changes shrinkage/recall tradeoff |
| Architecture × loss | Direct Dice 29.35% vs residual Dice 35.99%; two direct-Dice seeds collapse to all foreground | Dice alone is not a universal fix |
| Fixed-step scale | 32 objects 35.99% vs 290 objects 37.35%, both 1,500 steps | +1.36 pp, CI [-0.30, 2.84]; object exposure and category priors differ |
| Matched expected exposure | 290 objects, 13,594 steps: 38.96%; 32 objects, 1,500 steps: 35.99% | +2.97 pp, CI [1.97, 3.97]; more data and compute together, not an isolated data-size effect |
| Strong simple baseline | Raw 34.59%, visible 16-NN smoothing 38.05%, long-trained repair 38.96% | Model advantage over smoothing remains inconclusive |
| DINO interface smoke | Train-only PCA 384→64, 89.07% variance; 15,009-parameter network; 300 steps, seed 0; IoU 34.72% | Interface works; no evidence yet that DINO improves performance |

E1 tests identity, centered scaling, multiplicative scaling, powers, and temperature transforms. Rank normalization is invariant to strictly monotonic changes in exact arithmetic; two extremely small-probability targets exhibited floating-point tie effects under centered addition. The audit is retained. Binary threshold is fixed at 0.5.

Pure-Dice residual repair on 32 objects has 4.15% harm; extending to 290 objects and 13,594 steps raises harm to 8.79%. At the latter setting, precision is 46.75%, recall 71.22%, and selected fraction 42.40% versus GT fraction 25.55%. Better IoU does not establish better preservation of non-target geometry. Step-1,500 weights exactly reproduce the prior short run; the final predeclared step is reported rather than selecting the best intermediate checkpoint.

Threshold sweeps use the same validation data and are explicitly in-sample: a grid from 0.05 to 0.95 selects 0.95 for the long-trained model (39.23% IoU) and 0.05 for the 32-object model (36.26%). Boundary optima do not establish a globally optimal threshold. Primary comparisons retain 0.5.

DINO smoke checks include finite gradients, train-only PCA, zeroed unseen features, and exact reload evaluation. Its fixed four-target monitoring loss worsens from 0.6232 to 0.6272; this is retained, not hidden. Formal E2 still needs parameter-matched and shuffled-feature controls.

## What is ready and what remains

Ready: frozen processed data, validation records and hashes, preprocessing source, local training variants, checkpoints, per-object metrics, regression tests, and this handoff. CPU training is practical for this small network. GPU preprocessing is complete; there is no reason to rerun it merely to begin training.

Next: establish a working Point-SAM baseline; run controlled DINO experiments; compare synthetic, real, and mixed prompts under matched sampling and compute; freeze a final method and evaluation plan before opening either test split. Do not use the held-out arrays to choose thresholds, architecture, categories, or examples. Downstream editing and unseen-category conclusions require separate evaluation.

## Evidence and reproducibility

See [Setup and artifact map](SETUP.md). Machine-readable results and checkpoints are in the companion experiment archive. The original GPU archive is retained byte-for-byte, with SHA-256 verification. No credentials or pretrained foundation-model weights are included. Source meshes/annotations are a separate optional asset for preprocessing and future mesh editing; processed point data suffice for current training. Existing source licenses and dataset terms continue to apply; this private team handoff does not grant new redistribution rights.
