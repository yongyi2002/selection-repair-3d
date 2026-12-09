# Final integration and execution source

Canonical branch: **`yunxiang/c-final-integration-20261126`**.

Execution update: the immutable tag was created on the official integration
merge, both from-tag rehearsals passed, and the single production batch is
complete. Actual tag/commit identity is in the execution log and
[final results](results/final-test-20261126/README.md), not backfilled into the
decision record. Subsequent branch commits publish results/documents only.

The final tag is named **`freeze-2026-11-28`**. It points to the integration
merge commit on this branch that includes B's official frozen-status commit and
the completed execution settings. The tagged tree must contain the frozen
decision entry, model/baseline registry and required execution bindings. A
training commit remains separate provenance for each original checkpoint.

## Current state — 2026-11-26

B's `ca5b32b` is integrated by `690644a`. It names the future tag and restricts
the cached demo loader to metadata with `split=val`. Registered model source
and `predict.py` are unchanged. The previous demo wording issue is resolved.

C has accepted the 57-checkpoint/249-condition inventory, six baseline settings
and E5 contract. B's official frozen-status commit `a26fa62` now records all
three roles' explicit confirmation of the complete configuration/arm list on
2026-11-26. This supersedes the earlier pending-confirmation state. Required
execution bindings and controllers are included before the final integration
merge/tag; neither model parameters nor registered evaluation settings change.

## Execution order

1. A explicitly confirms the complete final configurations and test arm list.
   Completed and recorded in `a26fa62`.
2. B separately commits the agreed official status/title change. Completed as
   `a26fa62`; method settings are unchanged.
3. C completes the execution bindings and preflight checks on the canonical
   branch, integrates B's confirmation, and creates `freeze-2026-11-28` on that
   integration merge commit. No pending execution dependency is silently left
   outside the tagged tree.
4. C runs the complete approved synthetic and seen-validation rehearsals from
   that exact tag. The synthetic route uses validation copies only.
5. After both pass, C starts the single approved production test batch with the
   existing weights, original thresholds/PCA/scales, and registered conditions.

Before opening production test inputs, resolve the tag to its commit and verify
that execution `HEAD` and registered source hashes agree with it. The existing
append-only logger records full `HEAD` and dirty state; the execution controller
must additionally supply the tag name and resolved commit SHA explicitly. For
an annotated tag, record its tag-object SHA separately as well. No test log is
created by this documentation update.

The tag's commit SHA belongs in execution provenance, **not** backfilled into
`decisions.md`. Do not move, force-update or delete an existing freeze tag. A
necessary correction requires a new tag and a new decision record; this does
not permit new method/threshold choices after viewing test results.

## Older references and reviews

`yunxiang/e6-integration` and `yunxiang/e6-results-20261125` remain historical
delivery references. They are no longer synchronized as competing execution
sources. Subsequent integration work, current review links, final tag creation
and test execution use the canonical branch above.

PR #2 has the older `yunxiang/e6-results-20261125` head and remains a historical
draft. It must not be mistaken for the final merge source. The eventual PR into
`main` must use the canonical branch and its verified post-test history; no main
merge or PR lifecycle change is made here.

The demo can be integrated in parallel using cached validation inputs. It uses
a fixed registered seed, with timings and examples separate from three-seed
experiment means. It does not open the production test split or alter the
frozen research protocol.

The post-merge 344-test suite passes, including the four demo tests and the
test/train/missing-split rejection cases. C's source check confirms that the
inference class itself and registered model files are unchanged; no fresh
scientific inference or test-split run was needed here. See
[branch-alignment evidence](evidence/c_freeze_branch_alignment_20261126/verification.json).
