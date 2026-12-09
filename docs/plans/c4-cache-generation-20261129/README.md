# Confirmed registration: C4-only held-out cache generation

**Status: A separately released the confirmed C4-only batch on 2026-11-29. Final editing evaluation remains unreleased.**
A confirmed `cb07676` and accepted B's review at `b228ed9`. C explicitly confirms
the same reviewed registration. `C4_GENERATION_CONFIRMED.json` records these
confirmations; all numerical, source, input, environment and path bindings are
unchanged from the reviewed proposal. `A_separate_release` remains null.
The historical proposed JSON is retained unchanged. This confirms C4 generation
registration only, not permission to start it or final editing evaluation.

## Frozen execution and computation

- Generator execution commit: **`87b90dfea2ec9f880e9b5f65cd713da72e32da76`**.
  Module: `src/srepair/edit/c_fixed_cache.py`. Its SHA-256 and all four imported
  local package/numerical source hashes are in `C4_GENERATION_PROPOSED.json`.
  Execute from a clean checkout of this exact commit. The registration commit
  is separate from the execution commit.
- FREEZE SHA-256: `e66e32f2795c139fc0c5c03b7d720034226ca0192b0071ea7a7c8bd6e53ae382`;
  selected **lambda_h=100, lambda_a=1**. No lambda selection is performed.
- Fixed **20 requested iterations**, original **8-NN graph** and unchanged
  `prepare_soft_arap` energy: `.5 * symmetric oriented-edge ARAP squared
  residual sum + lambda_h*p squared dragged-position penalty +
  lambda_a*(1-p) squared rest-position penalty`. No early-convergence rule,
  reinitialization policy or normalization is changed. Native fully constrained
  cases retain the existing solver policy.
- Exactly **60 objects**, **496 shared-valid targets × 3 repair seeds × 16 drags**
  = **23,808 conditions**, **1,488 position NPZ files**. Use every frozen B02
  seed. Probabilities remain continuous; no hard threshold, clipping or ranking.
- Geometry is the delivered float32 `points.npy` promoted to float64; never
  substitute acquisition float64 geometry. Each solve starts from original
  points and fixed controls, as in the frozen solver.

## Bound inputs and read scope

The executable JSON binds all exact paths and full hashes:

- Accepted B02 v3 probability archive `48e44edf5d7e7bc63aae33d2ddf01f3457326d91a4aee03411cd558fdeb525ea`,
  receipt `b48fab2d60513a89a3c2db46ca4e287096b3a076633ccab6f80c50cb91c6dc41`,
  file manifest `3c17ee7f69ee57a784a75911abfcabac58cdd2fe9fd8e9eda31b968a382e5b44`.
  First-layer completion/acceptance is recorded by B at `3c3c202`, by C at
  `37113e2`; the validated real-click reader/rehearsal is frozen at `699dee3`.
- A's input and reference archives, their indexes, unchanged frozen 60-object
  list, `db45187` point-identity mapping, and this folder's exact common-valid
  population. Input/archive bytes were already authenticated during intake;
  preparation only materialized authenticated bytes, without decoding new
  held-out arrays or solving anything.
- Cache numerical inputs are **only** points, the three probability arrays,
  `drags` and `control_indices`. Metadata, audit flags, hash indexes and point
  identities admit these inputs. The cache requires no raw prompt, GT mask,
  DINO features, PCA, simulator file or model checkpoint.
- The reference NPZ is indexed lazily for **`drags` and `control_indices` only**.
  Teacher `positions` are neither loaded/decompressed as an array, used for
  generation, nor scored. Whole-file hashing authenticates reference bytes,
  including the opaque teacher-position member; this is not numeric access to
  that member. The synthetic test includes a deliberately undecodable
  `positions.npy` and still successfully reads constraints.
- All registered file hashes, row/point identity metadata and all 496
  constraint sets are checked before any worker solve. The producer keeps the
  original target indices; no method-specific exclusion or target compaction.

## Complete seen-val rehearsal: current admission evidence

This full rehearsal supersedes the earlier two-object smoke as the required
cache-registration evidence. The unchanged generator at `87b90df` ran on the
same host, pinned environment, six workers and thread settings. It covers all
**55 objects, 459 valid targets, three repair seeds, 1,377 cache NPZ files and
22,032 drag conditions**. Every file was compared by both SHA-256 and direct
whole-file byte equality; **1,377/1,377 are identical**, with maximum
drag-normalized coordinate difference **0**. Admission is strict file-byte
equality, not acceptance within a numerical tolerance.

The comparison reference is **C's previously reconstructed and independently
accepted local seen-val cache**. All 1,377 baseline body hashes and its accepted
metadata hash were authenticated again. The original AWS `soft_val` delivery
contains hashes but no file bodies; no direct AWS byte or coordinate comparison
is claimed. See `evidence/full_seen_val/` for the registration, complete
per-file comparisons, actual environment, logs and completeness audit.

The first full-rehearsal launch failed because its harness created the output
directory at module import; spawned children refused the existing directory.
Zero cache NPZ files were completed. That harness-only startup error was fixed
by moving directory creation into `main()`, preserving the failed log/directory
and using a new output folder. Generator and numerical source hashes did not
change. The successful full run took 607.4 seconds.
No new-held-out cache generation, scoring, training or selection occurred.

## Code tests and earlier two-object smoke

Six synthetic tests cover constraint-only access, invalid zero drags and
out-of-range controls, finite float64 fixed-solve output/exact controls,
overwrite refusal and missing-release rejection before data access.
Five changed designs (lambda, iterations, seeds, teacher access, scoring) are
rejected; attempting to run the proposed registration is rejected without
creating its output, preflight or log. See `GATE_CHECKS.json`.

The exact final generator source was also rehearsed on **two fixed original
seen-val objects, 13 valid targets, all three seeds and 16 drags**: 39 NPZ
files / 624 conditions. Against C's previously rebuilt and accepted seen-val
C4 cache, every file is byte-identical and maximum drag-normalized point L2
difference is **0** (predeclared tolerance **1e-5**). This is not comparison to
unavailable original AWS cache bodies. No teacher positions were used to
produce those new cache positions, and no quality metrics were calculated.
An earlier same-numerics check preceded adding the compatible `soft_meta.json`
output; the final-source rehearsal was repeated after that metadata addition.
Both records are retained. This is a numerical wrapper rehearsal, not another
lambda search or new-held-out run.

## Environment and startup failures retained

Use C's same local ARM64 macOS host and pinned replay Python environment as the
successful complete seen-val geometry rehearsal: Python **3.12.14**, NumPy
**1.26.4**, SciPy **1.15.3**, Torch **2.5.1**, platform
`macOS-26.5.1-arm64-arm-64bit`, **six workers**, all of
`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
`VECLIB_MAXIMUM_THREADS` set to **1** before import. Each worker sets Torch's
thread count to 1; Torch is used for thread-state consistency, not model
inference. The plan records the pinned executable and host-node hash for the
operator's host check. Shared-memory creation must pass before the batch starts;
use the same nonrestrictive execution permission as the successful rehearsal.

The prior real-click reader rehearsal had two preserved startup failures:
missing explicit VECLIB thread setting, then sandbox OpenMP shared-memory
initialization. Their actual logs, hashes and causes remain bound via
`docs/plans/c-read-adapter-20261129/REGISTRATION_NOTES.json`. They were
seen-val development attempts, not this held-out batch. Match the successful
thread/shared-memory settings; do not silently switch host, packages or threads.

## Unique batch and outputs

All three paths are new and outside earlier failed B02 batches:

- Output: `outputs/c4_holdout60_v1`
- External batch log: `outputs/c4_holdout60_v1_batch.jsonl`
- Preflight: `outputs/c4_holdout60_v1_preflight.json`

Their full absolute paths are fixed in the JSON. Preflight records exact clean
HEAD, source hashes, package/platform/thread settings, a successful
shared-memory probe, new paths and the resolved registration hash. `started`
is durably flushed before input admission/read. There is one `finished` or
`failed` event, with receipt and manifest hashes on success.

Each valid target/seed produces `<object>/seed<k>/target_<id>.npz` with exactly
float64 absolute **`positions[16,2048,3]`**. The producer checks finiteness and
exact hard controls, not method quality. It additionally emits original point
hashes and control/drag identities, compatible `soft_meta.json`, `ADMISSION.json`,
a receipt and `FILES_SHA256.json` covering every payload including the receipt
(the manifest itself is authenticated by the batch log and outer package list).
The exact accepted cache bodies will later be used by both C4 scoring and
network B's residual input, with no silent re-solve.

Failure: preserve preflight/log/partial output, mark the whole batch incomplete,
do not overwrite, resume, automatically retry, alter settings or delete cases.
No new jobs are submitted after a worker failure is observed; already-running
workers may finish their current object, and their files remain incomplete
batch evidence. Input/source hashes are rechecked before successful completion.

## Commands and remaining confirmation

Safe now, from the proposed source checkout:

```sh
PYTHONPATH=src /Users/twentee/Documents/Codex/2026-11-20/genj/work/selection-repair-c-editor-replay-20261128/.venv-replay/bin/python \
  -m srepair.edit.c_fixed_cache check-plan \
  --plan docs/plans/c4-cache-generation-20261129/C4_GENERATION_PROPOSED.json
```

Current result is `design_valid: true`, `execution_authorized: false`.
B reviews this proposal; A/C confirmation and A's separate release must be
recorded against the concrete code, inputs and paths. Only confirmation/release
fields may be completed afterward; changing numerical/input/source/path
bindings requires renewed review. Do not fill these fields automatically.
Record the hash of the resolved confirmed registration before execution.

After those records exist, use a clean detached checkout of `87b90df` at the
registered execution location. Keep the confirmed JSON outside that checkout:

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
/Users/twentee/Documents/Codex/2026-11-20/genj/work/selection-repair-c-editor-replay-20261128/.venv-replay/bin/python \
  -m srepair.edit.c_fixed_cache run \
  --plan /ABSOLUTE/PATH/TO/C4_GENERATION_CONFIRMED.json
```

This is the actual tested module interface, not the old train/val-only `b_soft`
command. The confirmed-file path is intentionally unresolved until review;
the generator refuses the present proposal. Do not run the held-out command now.

After generation, C independently verifies all 1,488 NPZ files, controls,
point/target/seed/drag identities, log/preflight and hashes without scoring.
Then register the actual accepted cache manifest in the **separate final
editing evaluation** plan for C1–C4 and six revision-4 checkpoints. This cache
proposal releases none of that evaluation and introduces no model training,
tuning, new arm or method selection. v1/v2 B02 failures remain untouched.

## Confirmation record, 2026-11-29

C confirms the complete B-reviewed text at `b228ed9`: fixed `(100,1)`, 20
iterations, 8-NN, the original 60 objects / 496 valid targets / three repair
seeds / 16 drags and 1,488 output files; the two invalid targets excluded
identically for all methods; no teacher-position input or scoring. The
rehearsal reference is C's accepted reconstructed cache, not unavailable AWS
bodies. The generator remains `87b90df`.

The actual confirmed executable plan is `C4_GENERATION_CONFIRMED.json`; its
confirmation gate is true but its separate-release field is null, so `run`
still refuses before input access or creation of batch paths. The earlier
proposal remains preserved with its original pending fields. Only A's later
explicit operational release can complete the release field, with provenance;
no numerical/input/source/environment/path bindings may be changed.

## Separate A operational release, 2026-11-29

After confirmation was published at C `10e69b5` and decisions `82cb1f0`,
A explicitly directed C to proceed. `C4_GENERATION_RELEASED.json` records the
release. Relative to the confirmed plan, only status and the separate-release
provenance change; every computational/source/input/environment/path binding
is unchanged. The proposed and confirmed files remain historical records.
The run still requires its exact clean source checkout and all preflight
checks. This release covers one C4 cache batch only, not final editing
evaluation. Failures remain incomplete with no automatic retry.
