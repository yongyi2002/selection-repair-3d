# A-side prompt rerun implementation

Status: threshold rules are frozen; query mapping, selected threshold and data-v2 are
not frozen. No real-model regression or new-model inference has run yet.
Review this branch against handoff commit `2d9fa4f`. B/C changes inherited from
that handoff are not part of this patch and must not be implicitly merged.

## Entry points

- `scripts/build_development_data.py`: existing full preprocessing with optional
  `--detector-path`, `--detector-id`, `--detector-revision`, `--sam-type`,
  `--sam-checkpoint`, and `--threshold`. Legacy defaults remain. Model provenance
  is written to metadata; resume rejects missing/different provenance.
- `scripts/rerun_prompts_v2.py`: prompt-only replay. Modes: `v1-regression`,
  `v2-pilot`, `v2-bulk`. All modes preserve source files and use separate output.
- `scripts/verify_prompt_rerun.py`: intermediate identity, split and all-file
  checksum verification, without semantic test evaluation.
- `scripts/check_prompt_regression.py`: four-array comparison, max probability
  difference and per-target IoU difference, restricted to seen-train records.
- `scripts/diagnose_text_candidates.py`: historical 12-policy ablation; now accepts
  explicit model/threshold arguments. It is NOT a new threshold selection runner.

Use `--help` to inspect required arguments. No script downloads weights or starts
cloud machines. Install the existing preprocessing dependencies separately.

## Query input contract for team review

A list of rows, or an object with `queries` containing that list:

```json
[{"category":"Chair","annotation_name":"leg","query":"legs","note":"plural only"}]
```

Lookup keys are category and exact annotation name. Missing entries, repeated keys,
empty queries, unresolved review flags and within-object duplicate normalized text
are rejected. This input contract does not modify `io/schema.py`. The CLI requires
an expected query file SHA-256 and a separate approved run record.

## Run approval record

The team supplies a JSON record, after review, with these fields:

- `query_frozen: true`, `query_sha256`.
- `text_policy: "context__non_enclosing__quality"`.
- `threshold_candidates: [0.25, 0.30, 0.35]`.
- `box_filter: {"containment": 0.9, "area_ratio": 0.5}`.
- `pilot_ids`: exactly the original 30 seen-train IDs.
- `selection_rule`, `near_collision_rule`, `decision_record_sha256`: reviewed rules
  and decision-record identity. Selection is not automatically performed here.
- For bulk only: `bulk_approved: true`, `threshold_confirmation_passed: true`,
  `selected_threshold` matching the CLI value.

This file is an auditable execution gate, not a substitute for team agreement.
Do not manufacture a passing record to bypass failed pilot gates.

For v2, supply a local Hugging Face snapshot downloaded at an explicit full commit
revision. Supply the same revision to the script. All snapshot files are hashed;
when the path resolves to an HF `snapshots/<revision>` directory it must match.
For `local_dir` downloads, each model/processor/config file must have matching
`.cache/huggingface/download/<relative-name>.metadata`. The first line must equal
the registered commit. The second-line ETag is checked against the file (SHA-256
for LFS weights, Git blob SHA-1 for ordinary files). Missing/mixed/stale records
are rejected. `.cache` and `.git` are excluded from portable model file hashes.
These checks validate trusted local HF download provenance; metadata is not a
remote cryptographic signature.
Both tiny and base need pinned revisions. SAM checkpoints are checked against the
expected hashes supplied by the team; no claim of independent official verification
is made by this patch.

## Output and recovery

The output contains `run_config.json`, `environment.json`, `status.json`, and
`objects/<id>/`. Each completed object has a `complete.json` listing output hashes
and a configuration/source fingerprint. A crash leaves `<id>.partial`; matching
`--resume` reruns that object. Different inputs/configuration or damaged completed
files are rejected. The CLI uses an exclusive lock to prevent duplicate workers.

Points, GT, cameras, visibility, RGB/depth, DINO, preview and clicks are copied as
bytes. Texts in metadata, prompt arrays and detections are updated. Stale v1
`quality.json` is not copied as a v2 quality result. `source_files_sha256` still
records its source hash. New SAM click choices/scores are stored separately.
Canonical simulator arrays are absent, so formal schema validation is expected to
fail until simulator v2 is fitted and installed. Do not train from intermediates.

Verify an intermediate without reading held-out quality:

```bash
python scripts/verify_prompt_rerun.py --root /path/to/new-run \
  --source /path/to/v1/objects --manifest /path/to/bulk500.json \
  --write-hashes /path/to/intermediate-hashes.json
```

## Regression and later release

First replay v1 settings on fixed seen-train examples using their original query
text. Preserve the original source GPU environment (`torch==2.10.0+cu128`,
`transformers==5.3.0`) for strict regression. Register probability/IoU tolerances
before the run, then call `check_prompt_regression.py` with both directories,
`--probability-atol`, `--iou-atol`, `--reference-environment`, and
`--environment-differences`, `--reference-device`, and `--mode`. Strict mode
requires the same device/backend and matching torch/transformers versions from
the reference freeze file, plus a declaration of no other environment differences.
Descriptive mode reports max/mean/p99 absolute error, fraction above 0.1, and
per-target IoU differences without a pass/fail gate. Both all-point and visible-only
statistics are included; this avoids hiding differences behind invisible zeros.

Only after regression, frozen queries and approved pilot rules should GPU v2
smoke/timing checks run. Pilot confirmation precedes any authorized bulk run.
Simulator v2 is calibrated on train afterward; val is a check, not a new fitting
loop. Once canonical simulator arrays are added, run the unchanged full schema
validator and create a NEW complete-package hash inventory. Intermediate hashes
will no longer apply. Package/release data-v2 only then. All quality comparisons
are train/val-only; test receives structural checks only.


## Threshold selection audit (review follow-up)

`scripts/select_threshold_v2.py` consumes all three pilot runs. It requires a frozen
rules file with its expected SHA-256, the hashed decision record, the hashed
original six/24 pilot plan, and a content-hash-bound reference objects directory.
Inference must already record that rules hash; retrospective rule registration is
rejected. The team-approved numerical rules are now frozen in
`configs/threshold_rules_v2.json`, with `configs/threshold_rules_v2.sha256`.
Use the immutable `docs/decisions/threshold_v2_20261124.md` as the decision record
and `docs/decisions/threshold_v2_original_pilot_plan.json` as the original plan.
Reference files are the released v1 GPU bulk500 objects; their hashes are archived
in `docs/decisions/threshold_v2_reference_hashes.json`.

Selection uses six tuning objects: IoU may drop by at most 0.01 and hard collision
count may not increase. Score = object-macro IoU minus hard collision fraction;
a gap strictly below 0.005 is a tie, resolved toward the lower threshold.
Confirmation uses exactly 24 objects and 95 targets: IoU may drop by 0.01,
hard and near collision counts may each increase by at most two targets.
B requires at most one empty target, only on confirmation, and is formal.
A allows at most two additional empty targets relative to v1, only on
confirmation, and is explicitly non-decision-making supplementary analysis.
No eligible candidate or any formal failure retains complete original v1,
including original queries. No second-choice candidate is tested for acceptance.
Query-table approval is still pending and is not implied by frozen rules.

Hard collision counts targets participating in identical binary masks for distinct
GTs. Near collision uses mask IoU >= 0.95 AND visible-point MAE <= 0.01. Empty/empty
masks have IoU 1, and empty targets are counted separately. Selection uses only the
six tuning objects. Confirmation failure never triggers fallback to a runner-up.
The chosen threshold must also pass the original 30-object engineering gates.
The audit includes input/config hashes and per-object collision pairs. It never
launches bulk inference or grants budget approval.

```bash
python scripts/select_threshold_v2.py --rules /path/to/frozen-rules.json \
  --rules-sha256 FULL_SHA256 --decision-record /path/to/decisions.md \
  --original-pilot-plan /path/to/original-plan.json \
  --reference /path/to/registered-reference/objects \
  --run-025 /path/to/run025 --run-030 /path/to/run030 --run-035 /path/to/run035 \
  --output /path/to/new-threshold-audit.json
```

The run approval now also requires `selection_rules_sha256`; pass
`--selection-rules` to inference. Bulk additionally requires `--threshold-audit`
and its `threshold_audit_sha256` in the approval record. Selected model hashes,
query hash and manifest must match the pilot. Earlier intermediates lacking these
provenance/timing fields cannot be retroactively treated as approved pilot runs.

## Compatibility and storage

The current local B/C source trees (`model/`, `eval/`, `baselines/`) contain no
`quality.json` readers. This check does not cover teammates' unpushed changes.
Intermediate objects intentionally omit stale v1 quality records. Any future
consumer should use current prompt arrays or separately versioned quality reports.
Each object is fully copied: reserve approximately 8 GB additional space for a
500-object run, in addition to source data, models, archives and temporary files.
