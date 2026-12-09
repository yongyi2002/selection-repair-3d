# Held-out click input contract evidence

This evidence records A's structural inspection of all 60 frozen held-out objects. It is not model inference, semantic scoring, an evaluation result, or authorization to execute a new batch.

## Version semantics

All 60 metadata files declare `input_protocol_version: post_freeze_click_v2_cpu` and omit `prompt_version`. This identifies the CPU click-only v2 preprocessing pipeline. Its click input semantics are compatible with the click v2 inputs used by B02: SAM ViT-H, recorded per-view clicks, quality-based mask selection, soft-probability lifting using stored float32 coordinates, and normalization by visibility counts in the clicked views. It does not assert bitwise equivalence to GPU preprocessing or equivalence to the text protocol.

The preprocessing source is `work/edit_holdout_preprocess/run.py`; the original v2 click accumulation and normalization are in `src/srepair/preprocess/prompt_rerun.py`. A strict, explicit held-out adapter must preserve the original metadata and frozen ObjectStore. Do not invent a `prompt_version` field in the delivered files or relax validation for arbitrary protocol strings.

## Structural inspection

`array_checks.json` records checks for all 60 objects, target counts, version fields, and SHA-256 of every inspected array. All checks passed: points (2048,3); feature visibility (2048,); click visibility, GT instance mask and real click probabilities (target_count,2048); DINO features (2048,384); finite values; binary masks; probabilities in [0,1]; click visibility a subset of feature visibility; zero prompt outside click visibility; zero DINO features outside feature visibility.

GT arrays were loaded only to check shape, finiteness and binary values. No comparison of prompts with GT, semantic statistics, PCA projection, model inference or method selection was performed. This standalone structural check does not claim that the entire inference entry point ran successfully.

## Scope and execution state

The previous batches remain failed batches; this evidence does not replace or alter their logs. Revision 2 and the v3 rehearsal still require review, followed by separate explicit A release. This evidence does not authorize C4 cache generation or final editing evaluation.
