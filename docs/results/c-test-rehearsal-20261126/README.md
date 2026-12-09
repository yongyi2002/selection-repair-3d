# Test-entry preparation and synthetic rehearsal — 26 November 2026

These are interface checks using copies of previously inspected seen-validation
objects. No actual held-out test object arrays were opened. Relabeling one copy
as unseen tests grouping code, not unseen-category generalization. The formal
test batch still waits for the complete registered model set, including E7.

## Test-entry contract

B's original `srepair.model.predict` implementation is unchanged. It already
requires a descriptive `--test-reason`, retains unseen objects and logs before
opening test object arrays. No files under `src/srepair/model/` were modified.

C's `srepair.eval.evaluate` and `srepair.baselines.pointsam_predict` now support
`--split test --test-reason REASON`. They durably append a run record before
object metadata discovery and array reads. Test outputs retain separate seen
and unseen groups; the existing train/val behavior remains supported.

Point-SAM test additionally requires `--manifest PATH` and runs the complete
registered test population. It verifies object IDs, categories and seen flags,
binds manifest/checkpoint hashes and rejects nonzero `--limit`. Its default
test limit is zero (all objects); the old train/val pilot default remains ten.
This prevents a formal run silently evaluating only the first ten objects.

Synthetic C execution requires `--synthetic-test --run-log ISOLATED_LOG`.
Synthetic object metadata is accepted only in a synthetic context, and a
synthetic context rejects unmarked objects. The marker is checked in both
directions so rehearsal data cannot accidentally become formal test evidence.
The default production log remains `docs/test_run_log.jsonl`.

This logging records intent and provenance; it does not itself authorize opening
the sealed test split. The team still freezes its configurations, checkpoint
hashes, thresholds, PCA/scaling, metrics, operators and execution list first.

## B-to-C rehearsal

The driver chooses two seen-validation objects by fixed category/ID ordering
(Bookcase and Chair), copies only the required files, and marks the copies as
test. Chair is artificially labeled unseen. Original source files are hashed
before and after execution and remain unchanged.

Text uses a small+DINO seed-0 checkpoint; click uses PointNet+++DINO seed 0.
Temporary checkpoint derivatives change only the top-level manifest binding
required to accept the synthetic manifest. Original model tensors, config,
thresholds and PCA files are preserved. These derivatives must never be
registered or reported as original-checkpoint formal test results.

The unchanged B argparse CLI is executed through `runpy` in separate processes.
A temporary logger wrapper directs records to an isolated shared synthetic log
and adds explicit synthetic provenance. C receives prediction bundles and runs
segmentation, paired baseline comparison, E5 edits and seen/unseen aggregation.
All four B/C log entries are synthetic; the production log is unchanged.

The completed run checks 27 source files and 19 frozen model Python files.
The 20 bootstrap draws are a smoke check, not a statistical evaluation. No
rehearsal performance values belong in the course project's final test table.

## Point-SAM actual-backend rehearsal

A separate run adds the original camera, RGB, visibility and click assets of
the same two seen-validation objects to independently marked copies. The
official 311,042,348-parameter checkpoint is strictly loaded, without copying
or modifying its 1.244 GB weight file.

Actual CPU inference completes for both copies: ten text targets and seventeen
click targets, 5.080 seconds of model-reported time (6.958 seconds including CLI
startup). Text uses the frozen mask adaptation; clicks keep their original
coordinates. No neutral RGB override, new prompt adaptation or threshold search
is introduced. C uses the frozen Point-SAM thresholds (text 0.5, click 0.7) and
the corresponding original raw/smoothing thresholds.

Both protocols retain both synthetic groups, and all stretch/bend × soft/hard
E5 cells run. The four imported prediction arrays are elementwise identical to
the Point-SAM exports. Three additional isolated shared-log entries are marked
synthetic. The original rehearsal, source assets, model code, weights and
production log remain unchanged. CPU portability and external-pretraining
overlap limitations remain as documented in the Point-SAM source audit.

## Reproduction

From the integrated repository, with the original team data/weights available:

```bash
PYTHONPATH=src python scripts/run_synthetic_test_rehearsal.py \
  --source-objects /path/to/simulator_v21/objects \
  --source-manifest /path/to/simulator_v21/bulk500.json \
  --text-checkpoint /path/to/original/text_small_seed0/checkpoint.pt \
  --click-checkpoint /path/to/original/click_pointnet2_seed0/checkpoint.pt \
  --output /path/to/new/b_c_synthetic_rehearsal
```

The additional `run_pointsam_synthetic_test_rehearsal.py` driver records exact
commands and source hashes for the real-backend extension; run its `--help` for
the local source, official checkpoint and dependency paths. All output roots
must be new. Neither driver needs actual test object arrays.

Production commands use the same entry implementations with the genuine frozen
manifest and no synthetic flag. Do not execute those commands before the team
freeze. Every actual test run, including recovery from an engineering failure,
must retain its original reason, configuration and source/checkpoint hashes.

## Evidence

- [B/C synthetic summary](b_c_SUMMARY.json) and [execution note](b_c_README.md).
- [Actual Point-SAM backend report](pointsam_REPORT.md), [summary](pointsam_SUMMARY.json), and [independent verification](pointsam_INDEPENDENT_VERIFICATION.json).
- [Independent interface review](PEER_REVIEW.md).

The final integrated suite passes 253 tests. These files contain synthetic smoke results only; they are excluded from formal test reporting.

## Strict import and batch-statistics follow-up

The production identity adapter now verifies the supplied frozen checkpoint SHA, strict state loading, original seed, PCA/scale, saved threshold, complete manifest membership, point/target order and input/export hashes before writing C bundles. Actual text/click import CLI runs reproduced the earlier synthetic evaluation exactly. [Import verification](test_import_README.md).

A second actual rehearsal evaluated the common synthetic objects with the frozen E4 thresholds, then aggregated **eight identity tasks (two protocols × raw, smoothing, Point-SAM, main model)**. Only the real seed-0 models were used; 20 bootstrap draws are a software smoke check. No additional seeds were fabricated. The completed trial covers mask metrics, paired comparisons, both seen/unseen groups, four edit cells and the shared synthetic log. [Reproduction and scope](batch_REPRODUCE.md) · [Batch report](batch_REPORT.md) · [Independent importer review](importer_PEER_REVIEW.md).

This is not an all-registered-model rehearsal. E1 non-identity conditions and the newly supplied 8,000-update models require their own admitted exports/checkpoints. The original 4,000-update snapshots remain unchanged. Full integrated validation at this stage: **277 unit tests passed**. Production test data, the production test log and the formal seed registry remain untouched.
