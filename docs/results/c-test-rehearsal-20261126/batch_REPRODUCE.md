# Identity test-batch aggregation bridge

This is a **synthetic interface smoke**, not a production test registry or a final-test result. It uses only the two previously copied seen-validation objects and the original **4,000-update checkpoint snapshot**. The learned model is the actual available seed 0: small network for text and PointNet++ for click. No extra learned seeds were invented. Multi-seed statistical behavior is tested separately with synthetic toy records. A later 8,000-update handoff must be imported and evaluated in a separate output; it is not substituted into this historical smoke.

The demonstrated chain is: existing native B test-shaped export → strict checkpoint-bound C importer → common C E4/E5 evaluator → record-only batch aggregation. The Point-SAM branch uses the completed official-weight synthetic inference. No model was trained or rerun for this statistics rehearsal.

## Why a new aggregator was needed

The existing `main_comparison.py` is tied to development-only tables, a fixed method set, three specific folders, and the old flat summaries. The new `srepair.eval.summarize_test_batch` reuses the existing `stats.summarize_runs` and `stats.paired_comparison`; it supplies the missing input/provenance checks and seen/unseen grouping rather than introducing new statistical formulas.

## Actual smoke execution

The prior click B/C smoke used raw/smoothing thresholds 0.5/0.5, while the Point-SAM smoke used the frozen development-selected thresholds 0.1/0.3. Those old artifacts remain unchanged. New C evaluations apply the common frozen policy to all methods:

| Protocol | Raw | Smooth16 | Point-SAM | Main seed 0 |
|---|---:|---:|---:|---:|
| Text | 0.5 | 0.5 | 0.5 | 0.2 |
| Click | 0.1 | 0.3 | 0.7 | 0.5 |

`evaluation_commands.json` contains the actual C commands. `synthetic_batch.json` binds eight completed tasks, the complete two-object manifest, thresholds, point/target order, input and evaluation hashes, source log entries, and the original learned seed/checkpoint identity. The receipt is created for this synthetic smoke; it is not represented as a preregistration of production results.

Actual aggregation command (run from the publication repository):

```bash
PYTHONPATH=src /Users/twentee/Documents/Codex/2026-11-20/genj/work/dog_motion_pilot/.venv/bin/python \
  -m srepair.eval.summarize_test_batch \
  --batch outputs/c_test_batch_rehearsal_20261126/synthetic_batch.json \
  --output outputs/c_test_batch_rehearsal_20261126/aggregate \
  --reason 'SYNTHETIC identity E4/E5 statistics smoke; real seed0 only; no production test arrays' \
  --run-log outputs/c_test_batch_rehearsal_20261126/synthetic_test_run_log.jsonl \
  --synthetic-test --bootstrap 20
```

The output directory must not already exist. For a repeat, use a new directory and preserve the existing output/log.

Both protocols contain seen and unseen groups; each group has four methods, the four stretch/bend × soft/hard edit cells, and three main-minus-baseline comparisons. Each actual learned result has one seed. Synthetic unseen is an artificial label; none of these values may enter a production performance table.

## Frozen receipt contract for a future authorized production batch

The module never chooses or freezes the official test method/seed list. A caller must supply an approved receipt of schema `srepair_identity_test_batch_v1` with:

- `condition: "identity"` and an explicit Boolean `synthetic_test`.
- `manifest.path` and `manifest.sha256` identifying the complete registered test split.
- `protocols`: explicit methods, method kind (`learned` or `deterministic`), required seed labels, one frozen threshold per method/seed, pairwise comparisons, and raw/smoothing reference thresholds.
- A full object contract per protocol: category, seen/unseen, number of targets and points, target-order hash, point hash, prompt/visibility identity, and the original evaluator's GT/input hashes.
- Exactly one task per declared protocol/method/seed, with `source_method` mapping to its C record label, completed C output directory, summary hash, all required JSON hashes, and its original evaluation log entry hash/path.
- Every learned task: `learned_binding.kind="c_import_metadata"`, metadata path/hash, and `expected_checkpoint_sha256`. The aggregator checks the metadata's original checkpoint-derived training seed, identity transform, threshold and manifest; it then verifies every source importer sidecar against the actual C-evaluated sidecar. A seed-1 task pointing at seed-0 evidence is rejected. Checkpoint strict loading belongs to the importer stage and is not repeated by this statistics module.

A full receipt example is the local `synthetic_batch.json`; its object names, methods, single seed and hashes are fixture-specific and must not become the official registry. Production learned methods require registered seeds 0/1/2, complete task coverage, non-synthetic evidence, and 5,000 bootstrap resamples. Missing tasks, duplicated seeds, changed hashes, mixed thresholds, inconsistent object/target populations, or synthetic/production mismatches fail before output is created.

Future production command shape, **not executed here**:

```bash
PYTHONPATH=src python -m srepair.eval.summarize_test_batch \
  --batch APPROVED_COMPLETED_IDENTITY_RECEIPT.json \
  --output NEW_IDENTITY_TEST_SUMMARY_DIRECTORY \
  --reason 'Authorized frozen identity E4/E5 batch statistics' \
  --run-log docs/test_run_log.jsonl --bootstrap 5000
```

## Statistical and scope guarantees

Targets are averaged within each object; the registered training seeds are averaged per object; objects are bootstrapped within each fixed category; category means receive equal weight. Deterministic baseline observations must be exactly equal and are collapsed to one run. Object confidence intervals and seed standard deviation remain separate. Pairwise comparisons use the same object/target population. Invalid geometric edit cases are counted and excluded consistently; empty valid selections remain failures.

This module reads JSON records, manifests, import proofs and sidecars only. It does not reopen original test arrays, recompute masks from scores, load model weights, change thresholds, or conduct training. Its shared-log entry explicitly records a statistics-only stage.

**Not covered:** non-identity E1 transformations and their condition-matched baselines; the full 78/81-configuration production task list; real unseen-category or real held-out performance. Non-identity conditions are explicitly rejected. Point-SAM pretraining overlap and E5's geometric-proxy limitations remain unchanged.

Six unit tests passed; they cover missing/duplicated tasks, unsupported transformations, synthetic/production mismatches, baseline disagreement, three-seed collapse before bootstrap, seen/unseen grouping, source-seed/checkpoint mislabeling, target-order errors, empty-edit failure, and logging failures. See `tests.log` and `VALIDATION.json`.
