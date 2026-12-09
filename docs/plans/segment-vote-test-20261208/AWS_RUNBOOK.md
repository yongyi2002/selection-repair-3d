# Current direct-user execution command

The user explicitly directed "别演练了直接跑啊！" on 2026-12-08.
The confirmed REGISTRATION.json therefore uses user_direct authorization and
skips AWS seen-val rehearsal. USER_DIRECT_RELEASE.json binds the actual plan
hash and clean execution commit, with the same user instruction. No A/B
confirmation is claimed. The older proposed sequence below is retained as
historical team-flow documentation; it does not govern this direct batch.

Run once from the exact clean source checkout:

```bash
timeout --signal=INT 1800 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src /home/cloudshell-user/segvote_supplement_20261208/env/bin/python scripts/run_segment_vote_supplement.py --mode test --plan docs/plans/segment-vote-test-20261208/REGISTRATION.json --release /home/cloudshell-user/segvote_supplement_20261208/USER_DIRECT_RELEASE.json --objects /home/cloudshell-user/segvote_supplement_20261208/inputs/objects --output /home/cloudshell-user/segvote_supplement_20261208/outputs/test-user-direct-v1 --batch-log /home/cloudshell-user/segvote_supplement_20261208/logs/test-user-direct-v1.jsonl --references docs/plans/segment-vote-test-20261208/frozen-references.json.gz
```

Preserve any failure and do not retry. Environment, source/data identities,
unique paths, fixed settings and output audits remain required.

---

# AWS runbook: proposed segment-vote supplementary batch

These commands are fixed in advance. **Do not execute test from a proposed
registration or infer release from a coordination message.** The registration
and release JSON gates enforce this distinction.

## 1. Prepare and inspect (no test generation)

Use the user's AWS account, CloudShell, region `us-east-2`. Save the output of
`aws sts get-caller-identity`, `uname -a`, `python3.12 --version`, `df -h`,
`git rev-parse HEAD`, and `git status --porcelain` in a new preflight file.
The execution checkout must be the released commit, clean, and its registered
source hashes must match. Do not copy credentials, keys or unrelated cloud data.

Use a shallow local Git clone/archive containing the original commit object,
tree and checkout to transfer the exact execution code. No GitHub token is
needed in the package. Require adequate disk space before staging. Only the
eight registered files per requested object are needed, not RGB, depth, DINO,
simulator arrays, models, or meshes. At preparation time stage **val only**;
test files wait for the specific release.

The root paths are fixed as `/home/cloudshell-user/segvote_supplement_20261208`.
If the AWS home path, Python 3.12 or package wheels are unavailable, stop before
test and resolve the environment; do not change settings or substitute a host.

```bash
python3.12 -m venv /home/cloudshell-user/segvote_supplement_20261208/env
/home/cloudshell-user/segvote_supplement_20261208/env/bin/python -m pip install -r docs/plans/segment-vote-test-20261208/requirements-aws.txt
```

The following commands are run from the clean repository root. Test paths must
not exist. Batch logs live outside the checkout/output tree, so appending them
does not dirty scientific source. Do not use `tee` for the unique batch log;
the runner writes and fsyncs it itself.

## 2. Complete AWS seen-val rehearsal

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src /home/cloudshell-user/segvote_supplement_20261208/env/bin/python scripts/run_segment_vote_supplement.py --mode rehearse --plan docs/plans/segment-vote-test-20261208/REGISTRATION.json --objects /home/cloudshell-user/segvote_supplement_20261208/inputs/objects --output /home/cloudshell-user/segvote_supplement_20261208/outputs/val-rehearsal-v1 --batch-log /home/cloudshell-user/segvote_supplement_20261208/logs/val-rehearsal-v1.jsonl
```

Require 55 objects, 239 text / 460 click targets, and exact hashes for all 220
prediction NPY files. Capture `receipt.json` SHA-256. A must name this receipt
in the separate test release. An AWS rehearsal discrepancy blocks test;
keep the discrepancy and do not adjust the method to make it pass.

## 3. One new-baseline test batch, only after the separate release

`TEST_RELEASE.json` must say `released`, bind the exact confirmed plan hash,
clean execution commit, A/C confirmation sources, and the passing AWS rehearsal
receipt. It is external to the checkout. Read the actual values from files;
do not copy placeholder identifiers from this runbook.

After verifying/staging the registered test inputs, run this command **once**:

```bash
timeout --signal=INT 1800 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src /home/cloudshell-user/segvote_supplement_20261208/env/bin/python scripts/run_segment_vote_supplement.py --mode test --plan docs/plans/segment-vote-test-20261208/REGISTRATION.json --release /home/cloudshell-user/segvote_supplement_20261208/TEST_RELEASE.json --objects /home/cloudshell-user/segvote_supplement_20261208/inputs/objects --output /home/cloudshell-user/segvote_supplement_20261208/outputs/test-v1 --batch-log /home/cloudshell-user/segvote_supplement_20261208/logs/test-v1.jsonl --references docs/plans/segment-vote-test-20261208/frozen-references.json.gz
```

Expected new work: 155 geometric + 155 oracle partitions, 620 probability files,
3,644 scored method-target records, both protocols and both seen/unseen groups.
The runner does not run an old model, smoothing or old prediction pipeline.
It reuses frozen per-target comparison records for paired statistics.

Keep the CloudShell session supervised. If the 30-minute wall limit is reached,
record interruption and preserve the batch; do not restart. A different attempt
requires a new decision, output path and log, retaining this attempt.

## 4. Delivery and saved-output audit

Archive the complete output directory, unique log, preflight and release evidence.
Check every `FILES_SHA256.json` entry before and after download. Confirm:

- `started` then `finished`, or retained `failed`, never multiple starts;
- source identity, environment, original input hashes and fixed thresholds;
- 155 objects and expected target counts, without per-method row exclusions;
- 620 new probability arrays, correct point and target order, finite float32;
- mean/category/object statistics and saved paired intervals are consistent;
- oracle clearly labelled; Point-SAM comparison limited to means;
- no new threshold, geometry, seed, comparison or reporting selection.

Publish a separate supplementary result record. Do not overwrite the original
test logs, tag, outputs or main result table.
