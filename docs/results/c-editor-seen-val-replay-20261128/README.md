# C: seen-val editor audit and actual checkpoint replay

**Actual six-checkpoint forward replay, saved-metric agreement, all four fixed geometry comparisons and independent integrity checks are complete. Historical AWS coordinate comparison is confirmed unavailable.** Every selected checkpoint satisfies the registered absolute `1e-5` saved-metric tolerance; the overall maximum discrepancy is `9.931264468576728e-7`. The team confirmed that original AWS raw/clamped arrays were never saved, so no original-coordinate error or complete held-out admission is claimed.

The development evidence shows lower balanced error together with worse target error, completion deviation and local distortion. It does not establish overall editing improvement. The full descriptive table also retains all four geometric methods, with every fixed condition complete. Current status is machine-readable in [STATUS.json](STATUS.json).

## Fixed scope and selected models

This is the separately confirmed revision-4 post-freeze drag-editing extension. Evaluation here uses the original **55 seen-val objects**, **459 common-valid targets**, all **16 drags**, three frozen B02 repair-input seeds and three editing seeds for each network. The seeds and drags are fixed conditions, not independent objects. The teacher's one invalid target is excluded identically; no method-specific row is deleted.

- **B remains the primary method:** residual displacement over soft ARAP comparator 4.
- **A is secondary:** direct displacement prediction.
- **C4 is the primary comparator:** soft ARAP with frozen `lambda_h=100`, `lambda_a=1`, unthresholded repaired probabilities and the unchanged energy convention.
- Both networks selected learning rate **0.0003**, **20,000 updates** on seen val; editing seeds 0, 1 and 2 are all retained and fully crossed with all three repair-input seeds.

C's actual checkpoint-forward wrapper was committed as `dbc0829e3f28473da3f7a47a2dc1e6231d23173c` before execution; the separate geometric wrapper was hash-registered before its run. The verified trainer/source commit is `1a6454542c22208984288db32b73d6579edff4f5`. The archive SHA-256 is `56144385588dfb979b93d6c47f517ced4f621b83641359fc7acc4e1debcabb38`; [A's training Release](https://github.com/yongyi2002/selection-repair/releases/tag/a-edit-networks-aws-v1-20261128) remains the original delivery. C4's freeze SHA-256 is `e66e32f2795c139fc0c5c03b7d720034226ca0192b0071ea7a7c8bd6e53ae382`; its [separate completed selection record](https://github.com/yongyi2002/selection-repair/releases/tag/c-soft-arap-lambda-v4-20261127) remains unchanged.

## Evidence completed before replay

The [independent package audit](evidence/package_audit/REPORT.md) passed byte integrity, source and metadata checks. All **67 extracted files** match the delivered file manifest. There are **9 run directories** and **13 loadable, finite checkpoint states**, of which six are the selected three-seed A/B states. Loading serialized weights for metadata/finiteness inspection is not a network forward. [The six selected identities](evidence/package_audit/selected_checkpoints.json) bind exact checkpoint paths and hashes.

The audit independently reproduced the seed-0 screening grid and `continue` decision. Its extra standalone A / learning-rate `1e-3` / 10,000-update state is **bitwise identical** to that setting's 10,000-update snapshot from a 20,000-update run. This is one actual full-10k prefix check, not a claim that every network, seed and learning rate was independently retrained for equivalence.

All 12 evaluated checkpoint metric tables contain exactly 22,032 unique conditions. The selected three-seed aggregate is reconstructed independently in [the statistics receipt](evidence/statistics/RESULT.json), binding the accepted 55-object/459-target population rather than only accepting a matching row count. C4 contributes 22,032 rows; A and B each contribute 66,096 rows, for complete 3-by-3 repair/editing seed crossing. Independent global means differ from the supplied AWS summary by at most `1.11e-16`. Six analytic aggregation/bootstrap tests pass; their [log](evidence/statistics/SYNTHETIC_TESTS.log) is copied unchanged.

The package audit alone does not verify the bodies of original input/PCA/teacher/soft-cache artifacts that are absent from the archive. Actual replay requires separate input-identity checks and transparent mapping of the AWS absolute paths to separately accepted local files. The delivered soft-cache manifests contain file hashes but not their 2,483 train or 1,377 seen-val NPZ bodies.

## Saved development-set results

All means below are category-macro, with aggregation: drags within target, targets within object and seed condition, repair seeds, editing seeds, objects within category, then categories equally. Lower is better for the primary and four guard columns. Distances are normalized by drag length; local distortion is dimensionless.

| Method | Role | Balanced error | Target error | Far-background motion | Absolute completion deviation | Local distortion |
|---|---|---:|---:|---:|---:|---:|
| C4 | primary comparator | 0.20170237 | 0.09313829 | 0.30889917 | 0.05670809 | 0.02742874 |
| A | secondary: direct displacement | 0.17716643 | 0.14005323 | 0.16966439 | 0.08553632 | 0.04308174 |
| B | primary: residual over C4 | 0.17793088 | 0.13978356 | 0.17820956 | 0.08854378 | 0.04554095 |

Exact values and diagnostic completion/background-error means are in [global_means.csv](evidence/statistics/global_means.csv). [All category means](evidence/statistics/category_means.csv) and [all per-object means](evidence/statistics/object_means.csv) are retained. Signed completion is diagnostic; the guard is the absolute deviation from one.

### Paired object-bootstrap intervals

The fixed analysis uses **5,000** draws from NumPy **PCG64 seed 0**, resampling objects independently within each category. All methods, comparisons and metrics share exactly the same sampled object indices. Seeds, drags, points and targets are not resampled as independent subjects. Intervals are two-sided 95% percentile intervals, with no multiplicity adjustment. The [analysis registration](evidence/statistics/REGISTRATION.json) was written after training and after aggregate means were reported, before this independent analysis opened row-level metric values.

These intervals are **conditional development-set analyses**: the same seen-val set already selected lambda, learning rate and update budget. They do not account for that model-selection uncertainty and are not held-out evidence, non-inferiority tests or preservation guarantees.

| Comparison | Metric | Difference | Paired 95% interval | Development direction |
|---|---|---:|---|---|
| B-C4 | balanced_error | -0.02377150 | [-0.03469571, -0.01232499] | primary error lower |
| B-C4 | target_error | +0.04664527 | [+0.03368915, +0.05925325] | guard worse |
| B-C4 | far_background_displacement | -0.13068960 | [-0.15781462, -0.10385031] | guard lower |
| B-C4 | completion_deviation | +0.03183569 | [+0.02099904, +0.04245048] | guard worse |
| B-C4 | local_distortion | +0.01811221 | [+0.01562592, +0.02058392] | guard worse |
| A-C4 | balanced_error | -0.02453595 | [-0.03694836, -0.01207150] | primary error lower |
| A-C4 | target_error | +0.04691494 | [+0.03476306, +0.06006552] | guard worse |
| A-C4 | far_background_displacement | -0.13923477 | [-0.16877297, -0.11067219] | guard lower |
| A-C4 | completion_deviation | +0.02882823 | [+0.01902719, +0.03946127] | guard worse |
| A-C4 | local_distortion | +0.01565299 | [+0.01293526, +0.01850742] | guard worse |

[All paired intervals](evidence/statistics/paired_intervals.csv) also retain the signed-completion/background diagnostics and descriptive A-minus-B comparison. The latter's balanced-error difference is `-0.00076445`, interval `[-0.00562364, +0.00395768]`, crossing zero. A is not promoted to primary based on its slightly lower saved mean.

### What the reduction means

For B, the target-error change is **+0.04664527**, while the background-error change is **-0.09418827**. Their equal-weight average is the balanced-error reduction **-0.02377150**. Thus the lower primary score is a background-error reduction compensating for worse target fidelity; it is not evidence that both regions improved.

B's target error, absolute completion deviation and local distortion each worsen with a paired interval entirely above zero. A shows the same three guard degradations. Far-background motion improves for both. The saved development evidence therefore supports a measured tradeoff, not an overall editing-quality improvement or the registered multi-criterion success claim.

The predeclared seed-0 screening rule is **primary-only**, so its decision remains `continue`. These guards do not retroactively add a stop rule, change B as the primary method, reopen the model/lambda grid or justify new tuning. Final success still requires the independently gated one-time new-held-out comparison: a primary improvement with its interval below zero and no guard interval entirely on the worse side. Even there, absence of detected guard worsening would not prove non-inferiority.

## Actual six-checkpoint replay and independent final audit

All three selected A checkpoints and all three selected B checkpoints were actually loaded and forwarded on the original seen-val inputs. Each covers all 55 objects, 459 common-valid targets, three frozen repair-input seeds and 16 drags: **22,032 conditions per checkpoint; 132,192 total rows**. There was no new training or held-out forward. A and B both exited with code 0 and wrote complete receipts.

The executed replay source is `dbc0829e3f28473da3f7a47a2dc1e6231d23173c`, with Torch **2.5.1**, NumPy **1.26.4**, Python **3.12.14** on macOS ARM64 and two Torch CPU threads. The training environment declares Torch `2.5.1+cpu`, NumPy `1.26.4`, Python `3.10.12` on AWS x86-64 Linux. The complete registrations bind each checkpoint, the source/configuration, exact object/target population, original point order and tolerance before forward execution. Transparent local mapping of the original accepted inputs preserves the audited byte identities.

- [A registration](evidence/replay_A/REGISTRATION.json) and [complete A receipt](evidence/replay_A/RESULT.json).
- [B registration](evidence/replay_B/REGISTRATION.json) and [complete B receipt](evidence/replay_B/RESULT.json).
- [Synthetic parity/aggregation test log](evidence/replay_preparation/replay_statistics_tests.log).
- [Independent final audit](evidence/replay_audit/REPORT.md), [its preregistration](evidence/replay_audit/REGISTRATION.json) and [completed integrity receipt](evidence/replay_audit/completed_replay_integrity_receipt.json).

That independent audit verifies **1,148 original accepted input byte bindings**, all six checkpoint identities, **132,192 complete metric rows**, all **330 new C coordinate files** and all **1,377 locally reconstructed C4 cache body hashes**. It checks the exported array headers/shapes, target/repair indices and byte manifests without another model forward, solver, GT scoring or bootstrap. Its receipt SHA-256 is `4e56897da6e0f9c94d4892c23144fcca900fd84abb2b2e9f5b27ec1cd6a94d4c`.

### Numeric agreement with archived metrics

Every metric/checkpoint maximum absolute difference is below the originally registered **`1e-5`** threshold. The table reports the largest metric difference within each checkpoint and the RMS difference **for that same metric**. These are discrepancies in saved scalar metrics, not errors between original and replayed point coordinates.

| Checkpoint | Metric with largest discrepancy | Maximum absolute metric difference | RMS difference for that metric | Registered tolerance |
|---|---|---:|---:|---|
| A_seed0 | background_error | 6.756105357e-07 | 3.986880794e-08 | pass |
| A_seed1 | far_background_displacement | 9.931264469e-07 | 3.781686556e-08 | pass |
| A_seed2 | target_error | 9.642301855e-07 | 4.586850723e-08 | pass |
| B_seed0 | far_background_displacement | 6.750197531e-07 | 3.575433215e-08 | pass |
| B_seed1 | target_error | 3.297675395e-07 | 2.725339650e-08 | pass |
| B_seed2 | raw_control_error_max | 6.639577132e-07 | 4.764438867e-08 | pass |

All 66 checkpoint/metric entries and their row counts remain in [replay_metric_differences.csv](tables/replay_metric_differences.csv); [replay_checkpoint_summary.csv](tables/replay_checkpoint_summary.csv) also retains balanced-error max/RMS differences separately. Those tables only extract already completed receipts. New C raw and hard-clamped coordinate exports are retained locally under `outputs/c_editor_replay_20261128/replay_A/coordinates/` and `replay_B/coordinates/` (approximately 13 GB together); Git retains their hashes in the receipts, not the arrays. This report makes no promise to upload original or new coordinate arrays.

Each checkpoint's first declared val-target/repair-0 batch was repeated on the same host, with normalized maximum/RMS difference zero. This is a **same-model, same-host first-batch determinism check**, not a comparison to original AWS coordinates or an independently recovered historical reference. Feature assembly is separately checked against B's native feature constructor, and batched metric arithmetic against the unchanged scalar scorer.

### Reconstructed comparator-4 inputs and preserved recovery evidence

The AWS archive supplied `soft_val_meta.json`, not the original 1,377 coordinate NPZ bodies. C therefore regenerated comparator 4 once on seen val using the frozen **(100,1)** pair, canonical input point/probability/control bytes, unchanged registered source and 20 iterations. The successful six-worker batch took 619 seconds. It did not reselect lambda or train a network. Its [registration](evidence/replay_preparation/PRECOMPUTE_REGISTRATION.json), [local configuration](evidence/replay_preparation/replay_config.json), [complete cache validation](evidence/replay_preparation/C4_CACHE_VALIDATION.json) and [completion receipt](evidence/replay_preparation/PRECOMPUTE_COMPLETION.json) are retained.

The first sandboxed launch failed during OpenMP shared-memory initialization and produced **zero cache files**. Its [failure receipt](evidence/replay_preparation/PRECOMPUTE_ATTEMPT1_FAILURE.json) and [original log](evidence/replay_preparation/soft_val_recompute.log) are preserved. The [recovery launch](evidence/replay_preparation/PRECOMPUTE_ATTEMPT2_LAUNCH.json) changed only local sandbox permission for shared memory; source, configuration, versions, input bytes and worker count were unchanged. The [successful log](evidence/replay_preparation/soft_val_recompute_attempt2.log) and completion receipt preserve that distinction. No method/target result was silently discarded or overwritten.

All **1,377** new local NPZ bodies are complete, finite float64 absolute positions of shape `(16,2048,3)` with exact hard controls. **0/1,377 local file hashes match** the original AWS cache's declared hashes. The original AWS bodies are absent; a file-hash mismatch alone yields neither a coordinate maximum/RMS difference nor a diagnosis of its cause. No serialization-only or numerical-only explanation is assumed. This is an explicitly reconstructed same-method cache. Its use leads to archived scalar-metric agreement within the registered tolerance; that functional metric agreement does not make its bytes or coordinates historically identical to AWS. See the [cache explanation](evidence/replay_preparation/C4_CACHE_README.md).

### Original coordinate comparison — confirmed unavailable

The original `b_train.evaluate` saved per-condition metrics, not its transient raw/control-clamped coordinate arrays. Actual loaded-checkpoint forwards and scalar-metric agreement are now established; **maximum/RMS coordinate discrepancy against original AWS outputs remains unavailable**, and every replay/final-audit receipt retains `strict_original_coordinate_replay_admission=false`.

The team explicitly confirmed that these arrays were never saved and instructed C to record the comparison as unavailable, using the keyed per-drag metric rows and checkpoint hashes instead. This [reference-availability record](evidence/TEAM_REFERENCE_AVAILABILITY.json) documents that instruction; no AWS coordinate-export rerun was requested. The requested six-checkpoint scalar-metric replay is complete. The original strict-coordinate boolean remains false as an honest statement about evidence, not a promise that nonexistent historical arrays will later be recovered.

New C exports cannot replace those missing original references. The same-host repeat cannot replace them either. This is not a score-only recalculation, but neither is it full historical pointwise/bitwise verification or complete held-out admission. The current status preserves these as distinct claims. No one-time new-held-out evaluation has been opened by this audit.

### Complete fixed geometric-comparator rehearsal

All three remaining predefined geometric methods have now completed on the
same 55 objects and 459 common-valid targets, with no failed or deleted row.
C1 LBS and C3 hard ARAP use the three repaired-input seeds at their frozen
0.4/0.3/0.2 thresholds (22,032 rows each). C2 hard ARAP uses raw threshold 0.1
and one deterministic result per condition (7,344 rows); it is not replicated
as three invented seeds. There are 51,408 rows and 29,376 hard-ARAP solves in
this separate 895.3-second six-worker batch. C4 was not recomputed by this
batch, and no lambda, threshold, network setting or primary comparator changed.

| Method | Balanced error | Target error | Far-background motion | Completion deviation | Local distortion |
|---|---:|---:|---:|---:|---:|
| C1: LBS + repaired hard mask | 0.30184266 | 0.35522379 | 0.10866074 | 0.21252577 | 0.04414388 |
| C2: hard ARAP + raw prompt | 0.29698352 | 0.27056084 | 0.25303596 | 0.17451932 | 0.01492371 |
| C3: hard ARAP + repaired hard mask | 0.19589488 | 0.18013583 | 0.16890139 | 0.11559069 | 0.01825379 |
| C4: soft ARAP + repaired probabilities | 0.20170237 | 0.09313829 | 0.30889917 | 0.05670809 | 0.02742874 |
| Network A (secondary) | 0.17716643 | 0.14005323 | 0.16966439 | 0.08553632 | 0.04308174 |
| Network B (primary) | 0.17793088 | 0.13978356 | 0.17820956 | 0.08854378 | 0.04554095 |

[All-method exact table](tables/all_methods_descriptive.csv). A/B/C4 entries
retain the original independently verified development means; C1–C3 are the
new complete fixed-method rehearsal means. These additional comparisons are
**descriptive only**: no new confidence intervals, model ranking rule or
post-hoc success criterion was introduced. C3's observed balanced mean is lower
than C4's; C4 remains the preregistered primary comparator because it is the
base for residual network B. Beating C4 must not be described as dominating
every geometry method on every metric. In particular, C3 has lower observed
local distortion than either network.

The [fixed-method receipt](evidence/geometric/RESULT.json), [registration](evidence/geometric/REGISTRATION.json),
[six synthetic smoke checks](evidence/geometric/GEOMETRIC_SYNTHETIC_SMOKE.json),
[completed object/condition arithmetic check](evidence/geometric/INDEPENDENT_ARITHMETIC_AUDIT.json)
and a [separate independent integrity/arithmetic audit](evidence/geometric_audit/completed_geometric_integrity_receipt.json)
are retained. The separate audit verifies all 51,408 conditions, hashes,
thresholds and hierarchy-weighted means without another solver/model run.
The scalar frozen-score parity discrepancy is at most 1.98e-14, below 1e-12.

C2's no-anchor whole-translation fallback occurs in 11 target cases (176 drags).
C3 has two whole-translation cases (32 drags) and three identity-gauge cases
(48 drags). All remain in the results; these are fixed API policies, not
method-specific exclusions. Post-override control error is zero by construction.

Saved network forward timing excludes C4 solving and preprocessing. The cache-generation and replay batch durations likewise are not interactive end-to-end latency or a speedup claim.

## Provenance and limits

All small evidence here is copied byte-for-byte; [COPIED_EVIDENCE_SHA256.json](COPIED_EVIDENCE_SHA256.json) records original paths and file hashes. No checkpoint, prediction-coordinate array or raw object/GT/feature/reference/cache array is duplicated in Git by this report. Actual forwards and the single local C4 reconstruction are established by their separate execution receipts above. Updating this page only reads completed JSON/log/documentation receipts and extracts existing numbers; it does not rerun a model, solver, bootstrap or data-array scoring.

The original 155-object test, original results and immutable `freeze-2026-11-28` remain unchanged. The new held-out set remains unevaluated by this work. Package integrity, development statistics, actual checkpoint forwards and historical coordinate equality are distinct evidence and must be reported separately.
