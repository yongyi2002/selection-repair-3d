# Independent current-main import / E4 / E5 peer review

Outcome: no material blocker found. Reviewed the actual driver and retained execution evidence without repeating model inference, Point-SAM inference, C evaluation or training. No real test inputs were used.

- Verified six distinct original checkpoint SHA-256 values and original checkpoint metadata using weights_only=True: text small + real + DINO, 4000 steps, seeds 0/1/2; click PointNet++ + real + DINO, 8000 steps, seeds 0/1/2. Original and synthetic-copy model tensors match. There is no replacement of the current click model with an old 4000-step model or a repeated seed0.
- Verified each importer binds its actual checkpoint SHA, training seed, strict state-dict load and frozen output threshold. Text thresholds are 0.2 / 0.3 / 0.3; click thresholds are 0.4 / 0.3 / 0.2. No threshold is refitted from these outcomes.
- All six strict import CLIs and all six C evaluation CLIs completed with E5 enabled. The final receipt contains 12 tasks: six learned seed observations plus six protocol/baseline tasks. Learned seed count remains three in both artificial groups and each of the four E5 cells.
- Independently compared all 18 deterministic baseline observations. For raw, smooth16 and Point-SAM, all three repetitions have identical prediction bytes, complete E4 records and all stretch/bend × soft/hard E5 records. Only then are they counted once per protocol, yielding six deterministic tasks.
- Point-SAM is explicitly reused from a prior actual official-backend execution. Its manifest, object input hashes, point and target order, prompt and visibility identities match this exact C evaluation. Native B export input hashes also match those same copied objects. No new B or Point-SAM forward pass is claimed in this stage.
- Independently rehashed the source and retained-artifact inventories, checked all 14 isolated log entries are synthetic, and checked that the original production logs remain unchanged. All current artifact hashes match the sealed source manifest.

The driver compares the old and new model-builder AST and immutable network-definition hashes before using the common C importer; the difference in training/resume code does not substitute model semantics. C E5 uses the existing shared operators and validity/empty-selection rules. This review concerns pipeline correctness, not deformation quality or unseen-category accuracy.

These remain two copied seen-validation objects with artificial seen/unseen flags and only 20 bootstrap resamples. Their intervals have no generalization interpretation. This is current-main interface coverage, not a final-test evaluation, model selection or the official production registry.

Driver SHA256: eb8ed1de3f8b7e936795b2d8a3ad5410a7cdbf0a011f54fdca74710464a0b59f

SUMMARY.json SHA256: 492fbf2766e8787b3a99bc99efca947d193f849ed63ba1d1ea37334ede0375d4

Aggregate SHA256: 444bbb3e7d84b2a058b28973b8724d8ba4bf67a1b152e63dd31bcbc35d2ec9f2

Independently rehashed source files: 85; retained artifact files: 225.
