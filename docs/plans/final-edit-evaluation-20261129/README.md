# Proposed final editing evaluation — C handoff

Status: proposed for B review, not released. C completed the full 55-object original seen-val regression, coordinate-integrity audit and saved-row statistics. No new held-out method score or editing-network forward has been computed.

## Frozen scope

Use C1 (LBS with repaired hard masks), C2 (hard ARAP with raw prompt), C3 (hard ARAP with repaired hard masks), C4 (accepted soft-ARAP cache), and the six revision-4 A/B checkpoints. No revision-5 candidate, original-test rerun, training, threshold selection, PCA fitting, lambda search or additional method is included.

The common population contains 60 objects and 496 valid targets. Each target has 16 drags. Repair seeds 0/1/2 use thresholds 0.4/0.3/0.2; raw threshold is 0.1. C2 is deterministic and is evaluated once, not replicated across repair seeds.

| Method | Conditions |
|---|---:|
| C1 | 23,808 |
| C2 | 7,936 |
| C3 | 23,808 |
| C4 | 23,808 |
| A: three editing seeds crossed with three repair seeds | 71,424 |
| B: three editing seeds crossed with three repair seeds | 71,424 |
| Total | 222,208 |

The target total already includes all 60 objects; do not multiply by 60 again.

## Inputs and coordinate contract

`FINAL_EVALUATION_PROPOSED.json` binds the accepted B02 v3 probabilities, A's list/input/reference indexes and point mapping, fixed full-train PCA and scale, accepted C4 bodies and their actual manifest/receipt hashes, six checkpoints and all consumed files. The full real-click reader needs exactly seven per-object files: meta.json, points.npy, feat_vis.npy, dino_feat.npy, gt_mask_instance.npy, raw_prompt_click_logit.npy and prompt_vis_click.npy. It does not require simulator prompts. Preparation copies and hashes these files as opaque bytes; new held-out GT and teacher positions are not decoded for scoring until the released batch.

The shared real-click loader validates all seven registered files and the PCA for each object. Their mathematical uses are separated below; baseline calculations do not use DINO or GT values to select a mask.

| Method | Generation inputs | Scoring-only inputs |
|---|---|---|
| C1 | points, repaired probabilities with frozen hard threshold, graph, control indices, drags | GT instance mask and teacher positions |
| C2 | points, real raw click probabilities with threshold 0.1, graph, controls, drags | GT instance mask and teacher positions |
| C3 | points, repaired probabilities with frozen hard threshold, graph, controls, drags | GT instance mask and teacher positions |
| C4 | exact accepted cache bodies; controls/drags and point identity checked | GT instance mask and teacher positions |
| A | points, repaired soft probabilities, 16-NN mask mean, drag direction/relative length, control indicator, feature visibility, frozen PCA64 DINO | GT instance mask and teacher positions |
| B | A's inputs plus the corresponding accepted C4 displacement divided by drag length | GT instance mask and teacher positions |

Every method uses the same common-valid audit population, point order and drag/control specification. No method reads simulated prompts. The geometry graph remains the frozen 8-NN graph; the feature neighborhood remains the trained 16-NN neighborhood.

C4 is read verbatim from the accepted 1,488 caches. No C4 solve occurs in this caller. The exact same bodies supply B's residual feature. GT/teacher positions are used for scoring only, not as network features or geometric-method inputs. Reference drags/control indices define the same fixed edit for every method.

A/B raw and control-clamped float64 absolute coordinates are saved during each original forward, with target, repair seed, editing seed and drag order. C1–C3 public geometry APIs expose clamped positions only; unavailable raw positions are explicitly not claimed. C4 coordinates remain in their original accepted files, linked by per-case hashes. All coordinates retain delivered points.npy order.

## Analysis

Aggregate drags → targets → repair seeds → editing seeds for networks → objects within category → equally weighted categories. Use 5,000 paired category-stratified object bootstrap draws, PCG64(0), percentile 95% intervals with linear quantiles. Primary comparison is B minus C4, secondary A minus C4; A minus B and C1–C3 are descriptive. Success requires a balanced-error interval wholly below zero and no guard interval wholly above zero. Guards remain target error, far-background displacement, absolute completion deviation and local distortion. No noninferiority claim or new selection is made. Statistical analysis reads saved rows only and performs no second forward.

## Execution identity and failure policy

Rehearsal requires exact same-host coordinate equality and metric differences at most 1e-12 (to permit independent scalar/batched summation); no tolerance is chosen from new held-out results.

The candidate numeric caller is commit `b53f646` (full SHA in the JSON), reusing frozen numerical modules unchanged. Training and execution commits are separate identities. The final run must use a clean checkout of the registered execution commit. The plan must first acquire B review, A/C confirmation and A's separate operational release. A's cache acceptance alone is not final-evaluation permission.

Use the pinned replay Python 3.12.14 environment, torch 2.5.1, NumPy 1.26.4, SciPy 1.15.3, six worker processes, geometry torch threads 1 and network torch threads 2. All four numerical thread environment variables are 1. A shared-memory probe must pass. This final configuration is exercised by the complete current seen-val rehearsal; earlier geometry startup failures (thread configuration and sandbox shared memory) remain documented in the reader-rehearsal records and are not erased.

New output, external batch-log and preflight paths are fixed in the JSON. Preflight checks environment, source identity, clean HEAD, path absence and shared memory. The batch records started before data admission and finishes only after complete coverage and hash rechecks. Any failure preserves the batch and partial outputs, stops admission, and forbids automatic retry, resume, method-specific row removal or setting changes.

## Commands after confirmation and separate release

Use the absolute `FINAL_EVALUATION_RELEASED.json` path created from the agreed proposal, with the confirmation and release provenance added. Do not invoke `run` with this proposed file.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=src
/path/to/pinned/python -m srepair.edit.c_final_evaluation check-plan --plan /absolute/FINAL_EVALUATION_RELEASED.json
/path/to/pinned/python -m srepair.edit.c_final_evaluation run --plan /absolute/FINAL_EVALUATION_RELEASED.json
/path/to/pinned/python -m srepair.edit.c_final_statistics --plan /absolute/FINAL_EVALUATION_RELEASED.json --out /absolute/new_saved_row_analysis
```

Run `scripts/c_edit/audit_final_saved.py --plan /absolute/FINAL_EVALUATION_RELEASED.json --out /absolute/new_integrity_result.json` on the saved batch before publishing final tables. It checks every output hash, coordinate stage/shape/dtype, complete seed/target/drag crossing, point identities, exact clamped controls, and C4 reuse without any model forward or solve. Its source hash is bound separately in the proposal.

Timing is diagnostic only. The batch log measures the whole evaluation batch, not an individual method benchmark. Do not report it as network B end-to-end latency or claim a speedup; B depends on the already generated C4 cache, whose generation cost must not be omitted from any future end-to-end accounting.

## Acceptance provenance limits

C accepted cache formats, finite coordinates and exact controls; B accepted execution/delivery evidence. A's latest acceptance checked metadata/evidence/source hashes and consistency of the 1,488 cache hashes, but A did not download/open the bodies or independently compare their coordinates. These scopes remain distinct.
