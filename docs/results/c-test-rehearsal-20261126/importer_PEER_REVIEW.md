# Read-only review of the strict B → C test importer

2026-11-26. Reviewed `src/srepair/eval/import_test_predictions.py` without modifying the source or its already-recorded execution evidence. No real test objects, training or cloud operations were used by this review.

No blocking defect was found for the declared **identity-only** bridge. The importer binds an explicitly supplied expected checkpoint SHA to the B export and inference audit, performs an actual `torch.load(weights_only=True)` and strict state-dictionary load, checks finite tensors, preserves the checkpoint-derived seed and frozen output threshold, and verifies subset PCA/scale provenance. Supported path overrides are separated from model configuration.

It checks the complete manifest test IDs, category/seen labels, target order, point shape/order, original audited input hashes, and each prediction hash. Its durable import-intent log precedes object metadata and array loading. Synthetic markers are checked in both directions. C bundles are written to a temporary sibling directory, validated, and renamed only after source hashes are rechecked. Existing destinations are not overwritten.

The original B test-log entry is validated as embedded provenance; the importer does not itself establish that every historical external log file is available. The statistics bridge additionally verifies the C evaluation entry against its actual supplied append-only log. Weight loading is not forward inference: the importer's stated `inference_performed=false` is correct. Independent checkpoint replay remains a separate evidence item.

The new statistics aggregator checks the import metadata's SHA, expected checkpoint SHA, training seed, identity condition, threshold, complete manifest and the per-object importer sidecars. These are matched to the bundle path actually supplied to C and to the hash-bound C output sidecars, preventing a seed-0 export being counted as seed 1 merely by renaming a task.

The actual synthetic bridge evidence is retained separately in `outputs/c_test_import_validation_20261126`. This directory's subsequent combined C evaluations and statistics use that imported bundle without altering it. Scope remains one actual learned seed per protocol and artificial seen/unseen grouping; this is not a real-test performance claim or proof that every future experimental arm has been executed.
