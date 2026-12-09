Revision 4 new-object holdout: inputs and reference deformations

60 frozen objects, 10 each in Bookcase, Chair, Lamp, Mug, Sofa and Table. This is a new-object holdout within seen categories, not evidence about unseen categories. Original500 identity and registered geometry checks preceded selection. See the frozen manifest, registration and audit in edit_holdout_dedup/.

Archives extract into:
- edit_holdout_preprocess/objects/<object_id>: click-only inputs, float32 points, GT instance masks, original GT-assisted clicks, visibility, SAM ViT-H lifted probabilities, DINO features, RGB/depth/face buffers and provenance.
- edit_teacher_holdout60_v4/objects/<object_id>: audit.json and valid target_XXXX.npz reference files.
- edit_holdout_dedup/: frozen ID list and geometry audit.
- executed_source/: source snapshots, preserved byte-for-byte; scripts contain local paths which must be adapted for another machine without changing the algorithm.

Input validation: 60 objects, 498 targets, 2700 file hashes checked. Reference validation: 496 valid targets, 7936 deformations, 556 output files checked. Two invalid targets are retained in audit.json with reasons; every method must use the same validity mask. No method-specific deletion or retry is permitted.

NPZ positions are absolute float64 coordinates in points.npy order. Displacement = positions - points.astype(float64). Each target has 16 drags, with direction/fraction order in registration.json. Distinct control_indices are nearest sampled points from the original two clicks. Controls outside GT and duplicate-click targets are retained according to the confirmed protocol. Anchors have exactly zero displacement; maximum control coordinate error is 5.56e-17. Solver success is not evidence of naturalness.

This release contains reference labels, not trained model predictions or evaluation results. Do not use it for training, tuning, lambda selection or model selection. Final evaluation is once only after seen-val checkpoint replay and configuration freeze. Only C's authorized final evaluation should consume these labels for scoring. The meta split is edit_holdout; original train/test loaders must not silently relabel it. training_ready/evaluation_ready flags remain false pending the team's downstream integration and evaluation gate.

Preprocessing ran on local CPU (torch 2.10.0), whereas original V2 used CUDA. Exact cross-backend equivalence is not claimed. Source, model hashes and software provenance are included. This package is click-only and intentionally lacks text prompts and simulator outputs; it is not the original all-protocol training schema.

The stale per-object geometry_near_duplicate_check=pending values in the frozen manifest are historical fields. audit.json is authoritative; status_clarification.json binds both files. Frozen manifest bytes and IDs are unchanged.

SHA256SUMS authenticates release files; INPUT_FILES_SHA256.json and REFERENCE_FILES_SHA256.json cover per-object files relative to their respective archive roots. Input processing.json files additionally bind each generated file. Uploaded status is recorded separately by publish.sh in PUBLISHED_RELEASE.json.
