Holdout point-hash namespace clarification

All 60 frozen objects pass the geometry-only correspondence audit. The frozen list points_sha256 is the SHA-256 of the acquisition-stage float64 NPY file, also used by geometry deduplication. The delivered points.npy is produced by casting that same ordered sample to float32 and saving it. INPUT_FILES_SHA256.json authenticates the delivered NPY bytes. These are distinct file identities, not interchangeable hashes.

For all 60 objects, the acquisition hash equals the frozen-list field; float32 cast values and order exactly equal the delivered array; reserializing the cast produces the exact delivered NPY file hash, which equals the released input index. No resampling or point reordering is observed. Source copies and hashes are included.

The failed B batch must remain failed and preserved. Do not replace the frozen list or input package, silently bypass the guard, or reuse the failed batch log. A proposed correction should bind the original list and input-index hashes plus this explicit correspondence mapping, authenticate delivered files via the input index, and retain the acquisition identity as a separate field. B/C must review the change, rehearse it, revise registration, and obtain a separate release before another batch.

A previously checked the identity records but missed this cross-record semantic mismatch. This audit reads only point geometry and existing identity records; it loads no GT, prompt, feature or prediction arrays and runs no model or evaluation. This evidence is not a rerun authorization.
