# Independent review of the explicit C test entry points

2026-11-26. Scope: read-only source review, temporary-fixture tests, and inspection of the existing synthetic rehearsal. No sealed test object arrays, training, cloud resources, or real Point-SAM inference were used in this review. No execution source or previous rehearsal artifact was modified by the reviewer.

## Decision

The current entry points pass the reviewed access, grouping, and backward-compatibility checks. A separate real-backend Point-SAM rehearsal is feasible with existing local files. The existing B/C rehearsal remains valid infrastructure evidence, not a final-test result. Point-SAM's new test entry has so far been exercised with a fake backend; its real-backend rehearsal is still pending.

Two issues identified during review were fixed by the implementation owner before this final review:

1. A synthetic object could previously be passed without `--synthetic-test`, incorrectly labeling the result as real-test evidence. `test_access.py:21–26` now rejects both mismatch directions before object arrays are loaded.
2. Point-SAM previously inherited the train pilot's ten-object default. `pointsam_predict.py:147–160` now uses all objects for test and rejects any nonzero test limit. Its required manifest additionally binds the full test object IDs, categories, and seen/unseen labels.

No remaining blocker was found for the proposed isolated synthetic rehearsal. These gates record intent and provenance; they do not independently grant permission to open real held-out data.

## Checked behavior and evidence

- **Logging precedes test object access.** `evaluate.py:181–194` calls the logger before discovery; discovery checks the logged root at lines 32–48 before reading metadata. Point-SAM logs at lines 171–180, discovers at 183, validates the full object set at 184–192, and only subsequently constructs the backend and loads object arrays. It reads split-manifest metadata and hashes the checkpoint before logging to bind those values; neither operation opens a test object array. The logger uses append mode, a file lock, flush, and fsync (`run_log.py:28–57`). Logging failure propagates.
- **Unseen objects remain included.** Test discovery in both CLIs bypasses the old seen-only filter. C mask and edit summaries explicitly separate seen/unseen (`evaluate.py:282–304`); absent groups are null. Point-SAM reports both groups and complete registered split status (`pointsam_predict.py:221–230`). The prior synthetic B/C rehearsal contains one object in each group for both protocols.
- **Validation behavior remains compatible.** Train/val retain their previous seen-only selection and ungrouped summary schema. Existing fixed-threshold, external prediction, point-order, and corrupt-test-array isolation tests pass. The new test-only flags are rejected for other splits.
- **Synthetic records are distinguishable.** C's status has `test_split_executed=true`, `synthetic_test=true`, and `test_evaluated=false`; Point-SAM has `real_test_inputs_read=false`. Logs include `extra.synthetic_test=true`, and synthetic operation requires an explicit log path. The actual prior rehearsal used an isolated log and verified the production log unchanged. Consumers must retain these flags; a synthetic group labeled unseen is only an interface fixture, not unseen-category generalization evidence.
- **Point-SAM does not load GT arrays.** It loads point coordinates, provided clicks, raw text prompt scores, visibility and render-derived RGB. GT-assisted click construction is upstream and remains a limitation; `GT_read=false` refers only to this inference process. Candidate selection uses predicted quality, not GT.

Independent targeted rerun: **43 tests passed, 0 failures/errors/skips** from `test_c_test_entries.py`, `test_prediction_handoff.py`, `test_pointsam_adapter.py`, and `test_eval_metrics_stats.py`. See `peer_review_tests.log`. Reviewed source hashes and the independently rehashed official checkpoint are in `peer_review_source_hashes.json`. The fake-backend test is not represented as a weight-loading test.

The old `docs/pointsam_runtime_notes.md` records the original development-only entry and still says test is unsupported. That historical note should be accompanied by a new explicit-entry note before publishing a real-test command, rather than treated as current CLI documentation.

## Real Point-SAM backend rehearsal: exact available inputs

Use a **new sibling directory**, for example `outputs/c_pointsam_synthetic_test_rehearsal_20261126/`. Copy the existing synthetic dataset there unchanged, then add only the following files from the two already-selected, verified seen-val source folders. Do not add files to the old rehearsal tree.

Original source root:

`/Users/twentee/Documents/Codex/2026-11-20/genj/work/selection-repair-yunxiang-e6/data/v21_release/simulator_v21/objects`

Object IDs (both source metadata are `split=val, seen=true`):

- `0f59fe0c3bf04ba98bc7d2224417bff6` — Bookcase; synthetic seen=true.
- `22be1a9e8b774af2b2ef1845ace1a81c` — Chair; synthetic seen=false.

Missing-file allowlist, confirmed present for both objects:

- `clicks.json`
- `cameras.json`
- `visibility_by_view.npy`
- `rgb/view_00.png` through `rgb/view_07.png`

The existing synthetic copy already contains points, text/click raw probabilities, feature and prompt visibility, labels for C evaluation, and marked metadata. Its `synthetic_data/manifest.json` is the required two-object synthetic manifest. Copy bytes without changing the point order, clicks, RGB, cameras, or visibility. Hash each added source and copied file and record the originals' `val/seen` metadata before copying. No checkpoint derivative is needed for Point-SAM because this official checkpoint is not bound to the project's manifest.

Available runtime:

- Python: `/Users/twentee/Documents/Codex/2026-11-20/genj/work/dog_motion_pilot/.venv/bin/python`
- Additional dependencies: `/Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/deps`
- Official source: `/Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/Point-SAM`, verified commit `25f4fd9675479f3c951e830771595855ff7ed466`.
- Official weights: `/Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/model.safetensors`, 1,244,245,632 bytes; independently verified SHA256 `bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2`.
- Resolved installed versions: torch 2.15.0, torchvision 0.29.2, timm 1.0.22, safetensors 0.8.0, numpy 2.3.5, Pillow 13.0.0, scipy 1.18.1. No installation is needed.

After the separate dataset has been prepared, the real CLI is:

```bash
PYTHONPATH=src:/Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/deps \
/Users/twentee/Documents/Codex/2026-11-20/genj/work/dog_motion_pilot/.venv/bin/python \
  -m srepair.baselines.pointsam_predict \
  --data outputs/c_pointsam_synthetic_test_rehearsal_20261126/synthetic_data/objects \
  --manifest outputs/c_pointsam_synthetic_test_rehearsal_20261126/synthetic_data/manifest.json \
  --out outputs/c_pointsam_synthetic_test_rehearsal_20261126/pointsam \
  --source /Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/Point-SAM \
  --checkpoint /Users/twentee/Documents/Codex/2026-11-20/genj/work/pointsam/model.safetensors \
  --portable --device cpu --threads 4 --num-groups 512 --group-size 64 \
  --split test --limit 0 --top-k 4 --synthetic-test \
  --run-log outputs/c_pointsam_synthetic_test_rehearsal_20261126/synthetic_test_run_log.jsonl \
  --test-reason 'SYNTHETIC interface rehearsal: copied seen-val objects only; not final-test evidence'
```

Do not pass `--neutral-rgb`: the actual rendered RGB inputs are available and are required for the established adapter. Follow with C evaluation using `pointsam/predictions/mask`, the same synthetic dataset and isolated log, and the already-frozen protocol thresholds; do not select a new threshold from these fixture results. Both mask and top-k bundles are emitted by the unchanged adapter, but only the preregistered text-mask route belongs in the main comparison. Verify both groups and bundle hashes and retain `synthetic_test=true` in any subsequent manifest or table. Existing CPU-portable numerical limitations and unknown pretraining object overlap still apply.
