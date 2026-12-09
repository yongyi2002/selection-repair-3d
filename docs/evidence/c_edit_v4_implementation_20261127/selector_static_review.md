# Independent static review of C lambda selector

Status: **PASS on the reviewed snapshot; no unresolved static blocker**.

Reviewed on 2026-11-28T03:32:30.242067+00:00.

- Source: `src/srepair/edit/c_select_lambda.py`.
- SHA-256 at review: `32f137603d2892dfebbd7ef8b8c483c3a250faaaca75976e5ad50375a50da993`.
- Scope: source and three original B02 run JSON metadata sets only. No
  probability array, original geometry/GT array, val reference NPZ, solver,
  model, training or real selection run was opened/executed for this review.
- This is not an end-to-end acceptance of A's future seen-val reference
  package, which must be delivered and independently admitted first.

## Population and provenance

The builder admits exactly the 55 manifest objects marked `split=val` and
`seen=true`, using the hard-coded original manifest hash. It requires C's
complete seen-val reference-acceptance record for those same IDs, binds the
reference registration and output-manifest hashes, rejects producer outputs
outside `objects/<approved-id>/<file>`, and checks the confirmed revision-4
commit, decision snapshot, original solver hash and exact drag metadata.
Original input metadata is then checked again for seen-val identity and category.
A train-only 290-object package is not a substitute for this gate.

All admitted original and reference files are bound before NumPy array loading.
The run stage verifies bindings, reconstructs the plan independently from the
same admitted artifacts, and requires exact agreement. This prevents changes
to object/category/target populations or paths hidden inside a newly self-hashed
plan. Array bytes are checked again immediately before loading. The strict
worker accepts original `(2048,3)` points, matching binary target masks, float32
repair probabilities with finite values in `[0,1]`, and reference float64
`(16,2048,3)` positions with exact drags and controls.

## Actual B02 metadata compatibility checked

I read `audit.json`, `results.json`, and `val/identity/config.json` for all three
original click8000/main_dino runs, without reading any `.npy` predictions.
The actual files have the keys used by this parser, including `val_ids`,
`val_files_sha256`, `test_arrays_read`, `pca.pca_sha256`, `pca.feature_scale`,
per-object target identity/shape and prediction SHA. Each has 55 val IDs and
386 original val input-hash entries, including `../status.json`.

The exact metadata values agree with the selector constants: frozen B02
checkpoint identities, PCA `4cb6a3d6...a913`, feature scale
`10.693102285014964`, thresholds `0.4/0.3/0.2`, 8,000 updates, raw/real click,
PointNet++/DINO/direct head, target order `meta.json/instance_targets`, and point
order `points.npy`. The metadata parser does not appear to contain a mock-only
key assumption that would reject these existing real JSON files.

## Comparator and metric API compatibility

`prepare_graph(points)` and `prepare_soft_arap(graph, probabilities, controls,
lambda_h, lambda_a)` match the implemented comparator API. The context returns
`EditResult.positions` and `.diagnostics`, which the worker uses correctly.
It prepares one context per object/target/repair-seed/grid pair and reuses the
LU across the 16 drags, while each solve independently restarts from original
positions with controls clamped and performs the fixed 20 local/global rounds.
It does not load checkpoints for new model inference or regenerate references.

`evaluate_drag` receives absolute reference/predicted positions, the original
GT target, exact drag, graph edges, controls and original Y extent. It reports
balanced regional RMS normalized by drag length, rather than silently using
MSE or raw point-weighted error. Any invalid candidate raises; the worker does
not drop a method-specific target and continue.

## Grid, aggregation and freeze

All nine `(lambda_h,lambda_a)` pairs and all three original repair-input seeds
are enumerated for every common-valid target and all 16 drags. Coverage checks
reject missing/duplicate or unexpected object/seed/target/drag rows. Averaging
is drags within targets, targets and repair seeds within an object, objects
within category, then equal category weight. Invalid-only objects are not
fabricated as zero-error objects; a category with no eligible object fails the
selection rather than disappearing silently.

Selection uses the global primary mean. Every pair within inclusive `1e-4`
of the minimum is tied, and ascending lexicographic order chooses one pair.
This matches the confirmed rule; there is no per-target/per-seed lambda or
quality-guard rescue selection. The output records every candidate and the
selected pair, with no bootstrap or held-out access.

## Failure/resume review and fixes verified

Three small issues noted during the initial source read were corrected by the
owner before this final snapshot:

1. Reference metadata now checks the exact eight direction vectors, not merely
   that eight vectors are present.
2. Resumed object outputs reject any off-grid rows and require the complete
   `valid_targets * 3 * 16 * 9` row count before per-pair aggregation, so
   filtering cannot silently ignore extra grid observations.
3. The full plan/input/source binding is revalidated before writing the final
   immutable `FREEZE.json`, catching source/input changes during a long run.

Object and final files are written through exclusive temporary files plus
atomic replacement. Existing completed selection cannot be overwritten;
identical-plan resume verifies saved object means against saved rows. A solver
or metric exception produces a failure receipt and never writes a successful
lambda freeze on a reduced population. A retained temporary file or lock after
an abrupt interruption requires inspection rather than automatic guessed
recovery. This is conservative failure behavior, not a numerical success claim.

## Boundaries for root acceptance

Synthetic execution tests are the owner's responsibility and should be retained
with the final code hash. Actual A seen-val reference admission and a metadata
preparation smoke remain necessary once that package exists. This static PASS
does not authorize running original test objects, the new holdout, training
networks or changing frozen pipeline artifacts. No additional protocol or
experiment is requested by this review.
