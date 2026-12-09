# Independent targeted C follow-up review — 2026-11-25

Scope: read-only review of the checkpoint replay script, its two offline tests, and the E5 follow-up reuse checks. No 36-run replay, training, AWS operation, test-set evaluation, or source modification was performed in this review.

## Conclusion

No substantive blocking issue was found in the requested areas. The implementation actually deserializes and applies checkpoints, performs fresh inference, and compares original and newly produced arrays. A successful execution proves checkpoint-to-export reproducibility under the recorded CPU environment, not independent reproduction of the original training.

## Checkpoint replay checks

- `load_model` uses `torch.load(..., weights_only=True, map_location='cpu')`, exact checkpoint/config agreement, completed-update checks, manifest binding, and `load_state_dict(..., strict=True)`. Missing and unexpected keys and parameter-count mismatches are rejected. Frozen PCA arrays, their hash, train-ID/manifest metadata, and the feature scale are retained and checked; there is no PCA fitting.
- The checkpoint threshold must equal the saved result threshold. The earlier export threshold and original threshold-scan choice are also verified by `analysis.read_run`. Replay scoring and exported metadata use that same value. Recomputing the original candidate scores is an audit of the old selection; the newly inferred probabilities do not select a replacement threshold.
- `replay_run` calls the actual `experiment.infer` forward path on the loaded model. Comparisons use `np.load` of the original export against freshly inferred probabilities, followed by hashes of the separately exported new arrays. It records numerical error, exact array/file equality, original-threshold mask differences, and independently recomputed per-target IoU/precision/recall differences. Small numerical error is not treated as proof of identical masks.
- The admitted objects are exactly the 55 seen-validation manifest rows. Validation GT is bound to original point/meta/GT hashes and target lists. The replay store must consume exactly the original audited validation-file hash map, and target metadata order is checked again before per-array comparisons. The unchanged feature construction uses geometry, prompt/visibility/neighborhood features, and optional DINO; loaded GT labels are not included in the network features.
- All actual data-array paths arise from those admitted validation IDs; `ObjectStore(..., 'val', allow_test=False)` is used. Reading the manifest includes split metadata, but does not load test arrays. No test store or test-metric call appears on the execution path reviewed.
- Output roots must be new. Original source products are read; replay predictions and comparisons are saved under the new root.

## Targeted tests

Executed only `python -m unittest discover -s tests -p test_replay_c_e6_checkpoints.py -v`: **2 tests passed** (0.257 seconds). They verify a real saved checkpoint loads identically, a missing state key is rejected, and an allclose-sized probability difference can change a frozen-threshold mask and target metrics. These two small tests do not alone test every DINO/path branch; the run-time assertions and complete replay artifacts are needed for that broader claim.

## E5 follow-up reuse confirmation

The six-run PN++ real+DINO E5 script imports the existing `edit_transforms` and `evaluate_edit` functions without overriding their parameters. It retains stretch 1.2, bend 20 degrees, the original pivot/axis/span, completion [0.8, 1.2], target NRMSE <= 0.5, and background RMS <= 0.002 times object height. Hard weights use the strictly imported frozen thresholds (text 0.3/0.3/0.3; click 0.5/0.4/0.4); soft weights use the original probabilities. Source prediction hashes are compared against the reviewed source arrays.

The completed E5 final audit verifies 55 independent validation objects, 8,388 target/operator/weight-mode records, 1,398/1,398 GT controls exactly matching old E5, no invalid targets, and no empty prediction counted as success. Old baseline summary entries are reused exactly and the original main-summary SHA is unchanged. The executed script hash matches its recorded plan. These are validation development observations; the E5 follow-up does not designate PN++ as the main model.

## Reviewed source hashes

- `scripts/replay_c_e6_checkpoints.py`: `73f4748fde23ea098012aa88bf34fee2bbf4218487521f6031b74925d377c04a`
- `tests/test_replay_c_e6_checkpoints.py`: `f3d0350d08289fba7a9fd5b5e91cc7628fb02168949d8adbeed126e61e40f26d`
- `scripts/evaluate_c_e6_downstream.py`: `5604785297f1246a08031277401acb35fe81effe0ee9232db6c14ffde155bf28`
