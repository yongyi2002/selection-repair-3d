# Decision log

Record every frozen parameter and every protocol change: date, decision, reason, owner, and whether it affects existing results.
After freezing, a change is accepted only if it would change the answer to a research question (rule at the top of the spec).

| Date | Decision | Reason | Owner | Affects existing results? |
|---|---|---|---|---|
| 2026-11-24 | Adopt spec revision 2 as the execution version | Group review finished | All | No |
| 2026-11-24 | Multi-target arrays use shapes (S, N) / (I, N); row order follows set_targets / instance_targets in meta.json | Spec section 5 lists (N,) arrays, but one object has several part names and several instances | To be confirmed by all | No |
| 2026-11-24 | Split the legacy simulator into sim_prompt_legacy_text and sim_prompt_legacy_click (both optional) | The two protocols have different targets | To be confirmed by all | No |
| | Granularity level = ? | | A | |
| | K = ?, view elevations = ? | | A | |
| | τ = ? | Tuned on 10 objects on Day 1 | A | |
| | V = ?, C = ?, d = ? | | A | |
| | Renderer = ? | | A | |
| | Unseen categories = ? | | All | |
| | Protocol-matched simulator rules frozen | Day 2 | A | |
| | Point-SAM adaptation for the text protocol | Chosen on seen val on Day 3 | C | |

## 2026-11-24 — A development pipeline implementation

Status: development-only, not a freeze of `configs/protocol.yaml` or research splits.
The ten-object manifest lives in `data/development/manifest.json`; these assets
were inspected in earlier work and are excluded from an independent final test.
The schema's `split=train` value is used for these development assets, with
`development_only=true` and `excluded_from_final_test=true` in metadata.

- Preserve the schema's `_logit.npy` names and `logit_mean` tag for compatibility.
  Their actual values are **mean(sigmoid(logit))**, never mean logits.
- Use official Grounding DINO tiny, official SAM ViT-B, and DINOv2 ViT-S/14.
  These are explicit development checkpoint choices; base/huge were TODOs in
  the existing protocol config and were not silently treated as confirmed.
- Render 8 views (4 azimuths at +25 and -20 degrees), 448 pixels, canonical
  bbox-center / longest-extent normalization, sphere-fit camera radius.
- Replace nearest-pixel depth comparison with camera-z evaluated at the exact
  projected point using the source mesh. This requires mesh geometry and is an
  implementation refinement to spec 3.2. Subpixel z-buffer visibility matched
  independent ray tests on three development assets; analytic occlusion tests
  are included. It is not a claim that image interpolation has no error.
- The target granularity is annotation mask-bearing leaves, retaining full
  source paths. Text targets union all same-name leaves. Click targets require
  24 to 95% of sampled points and enough interior pixels for V=1, C=2, d=2.
  Exclusion reasons are saved before foundation-model inference.
- Texts use fixed standalone part names, with explicit mappings such as
  surface panel -> tabletop, shade cover -> lampshade, leg -> legs. Earlier
  table-leg prompts and their all-object failure are retained separately.
  All detected boxes still use the specified max fusion; GT never selects boxes.
- The initial simulator uses independent target drop / background false-positive
  noise plus Gaussian noise within the exact corresponding visibility mask.
  It is a reproducible development simulator, not evidence of real-noise fidelity.
- E7 PCA and research train/val/test freezing are not performed on these ten
  development assets. No changes to schema or the shared frozen config are made.

2026-11-24 material compatibility follow-up: keep transparent geometry rejected.
The opaque Day-1 manifest replaces three pre-inference material failures with
one mug and two bookcases. Preserve original manifest/source hashes on reused
objects; include both manifests. Missing untextured PBR color factors explicitly
fall back to neutral gray. No geometry/alpha is silently rewritten and no sample
is excluded for poor segmentation. These remain development-only data.

Final pilot selection follow-up: mug 7f05713c has no eligible clickable leaf under the fixed size/click protocol, before model inference. Replace it with mug 7aa0bc6b. Preserve manifest revision 2 alongside final revision 3 and retain failed render files separately.

2026-11-24 CPU expansion authorized by user: complete a 30-object pilot, analyze
it automatically, and proceed to 500 only if predeclared engineering gates pass.
Pilot quotas: Table 6, Lamp/Mug/Bookcase/Chair 5 each, Sofa 4. Final acquisition
quotas: Table/Chair 100 each, Lamp 70, Mug/Bookcase 40 each, Sofa 50, Bed/Guitar
50 each. Bed/Guitar are reserved unseen categories and are not part of the pilot.
Pilot objects are forced into development/train, never held-out test. Frozen bulk
inference disables semantic GT diagnostics. Geometry selection and heuristic
near-duplicate rejection precede split freezing and bulk inference. CPU eligibility:
opaque single-instance geometries, <=80k faces, 2..64 masks, <=40 MiB source GLB.
This restricts the represented population and must be stated in the report.
No change to schema.py or configs/protocol.yaml. Full execution settings, stop
rules and events are saved separately in the scale output. The engineering gate
is not a claim of statistical significance or proof that large-scale training works.

2026-11-24: After 30-object text collision gate failed, user authorized further repairs without repeated permission requests. Registered a GT-free 2x2x3 text candidate ablation with fixed six-object tuning and 24-object development confirmation. Added a near-collision anti-jitter check before any completed ablation object. Default inference, original data, original gates and held-out category isolation are unchanged. See docs/text_candidate_ablation.txt.

2026-11-24: Development-only text candidate ablation selected
`context__non_enclosing__quality` on six preregistered objects; the remaining
24 confirmed the improvement and the preregistered near-collision audit passed.
This is an opt-in manifest `text_policy`; original default remains reproducible.
Queries append object category, enclosing boxes are suppressed with fixed
containment .9 and area ratio .5, retained SAM candidates use predicted quality.
No per-target GT selection, target deletion, or threshold relaxation. Shared
schema/configs unchanged. New output root scale_cpu_v2 prevents policy mixing;
all original pilot outputs retained. Materialization reuses unchanged geometry,
clicks and DINO with bytewise checks and provenance; new text arrays come from
the selected ablation. Existing preprocessing timings are historical, not a
new-policy runtime measurement. Best and worst examples reviewed; frame and
heat-ring regressions retained. Pilot objects remain train/development only.

Expansion stopped safely at 482 acquired objects after repeated source 404s.
Nine unique missing GLBs were reconfirmed at the pinned revision and recorded
in unavailable_source_audit.json before any bulk split freezing/inference.
Confirmed GET+HEAD 404 assets now receive explicit source_unavailable events
and are not retried. Transient download failures still stop after three errors.
This documents source availability exclusions, not semantic quality filtering;
no frozen test objects have been replaced and all quality gates stay unchanged.

## 2026-11-24 — A prompt-only v2 implementation (not a data freeze)

Owner: A. Scope: preprocessing adapters, prompt replay, provenance and validation.
The implementation checklist was reviewed by the full team on 2026-11-24. No query mappings,
GT, split, B/C code, or shared schema/configuration are changed by this work.
The branch is based on the published handoff; review its incremental diff against
`2d9fa4f`, not all changes relative to main. Earlier B/C experiments still need
separate owner review before any merge.

- Preserve tiny / SAM ViT-B / threshold 0.25 as legacy defaults. New model paths,
  SAM type, threshold, detector identity and full HF revision are explicit.
- V2 intends Grounding-DINO base and SAM ViT-H; DINOv2 features are copied.
  The real model run is not yet approved or performed by this implementation.
- Text policy stays `context__non_enclosing__quality`; containment 0.9 and area
  ratio 0.5 stay fixed. Detection box/text thresholds move together. Candidates
  are exactly 0.25, 0.30 and 0.35 on the original 30 seen-train pilot objects.
- Before pilot inference, the team must register the pilot IDs, selection and
  confirmation partitions, ranking/tie/empty-mask rules and near-collision
  reference. Existing audit definition is mask IoU >= 0.95 and soft MAE <= 0.01;
  previous acceptance required at least a five-percentage-point reduction on
  the 24 confirmation objects as well as the original gates. Do not silently
  choose a new reference or relax the hard collision ceiling of 50%.
- The old 12-policy diagnostic is parameterized for reproducibility, but is NOT
  the v2 fixed-policy threshold selection procedure. It cannot authorize bulk.
- Query JSON and its SHA-256 must be reviewed/frozen before v2 inference. Pending
  review rows are rejected. This implementation does not settle the eight names.
- `clicks.json` is copied byte-for-byte, including historical SAM outputs; new
  predictions are in `click_predictions_v2.json`. Its point_index is not a GT
  membership guarantee. Existing xyz/pixel coordinates are unchanged.
- Intermediate data has only `sim_prompt_legacy_text/click.npy`, never canonical
  `sim_prompt_text/click.npy`. Metadata declares simulator pending and training
  not ready. A separate intermediate verifier leaves the formal schema intact.
- Package provenance includes source/output hashes, query hash, detector revision,
  detector snapshot file hashes, SAM hash, software versions, and device. Source
  data are never overwritten. Partial objects use a separate staging directory;
  only successfully validated objects get an atomic completion rename.
- Strict v1 regression needs matched backend, checkpoints, torch 2.10.0+cu128
  and transformers 5.3.0 (see the released environment snapshot). CPU-to-GPU
  comparison is not exact reproduction. Tolerances and environment differences
  must be recorded before interpreting the comparison.

Effects on existing results: none. No AWS instance, model download, full inference,
query freeze, simulator fitting, or held-out semantic evaluation is performed.
Final data-v2 publication remains conditional on simulator completion, all-object
full schema/hash validation, train/val-only quality review, and team approval.

## 2026-11-24 — Review follow-up: threshold audit and reproducibility

Owner: A. No inference or shared protocol freeze is performed.
`select_threshold_v2.py` implements explicit preregistration: rules hash is bound
before inference, original six/24 partition and reference hashes are verified,
selection is tuning-only, and confirmation cannot select a second candidate.
The original hard/near collision and 30-object gates remain mandatory. Final
ranking weight, tie handling, empty-mask ceiling, baseline reference and numeric
selection requirements must be supplied by the team; missing rules block runs.

HF local-dir provenance is checked per file using download metadata commit and
ETag/content consistency. Machine-specific `.cache` files are not model content.
Regression reports include max, mean, p99, error >0.1 fraction, and per-target IoU
changes. Only matched backend and torch/transformers versions can use strict
pass/fail; cross-environment comparisons are descriptive. Complete object copies
require approximately 8 GB extra for the full run. Local B/C trees have no
quality.json readers; unpushed teammate code has not been inspected.

## 2026-11-24 — Team-approved threshold rules frozen

Owner: A. Shared configs addition approved by the team through Xinyi.
The immutable decision is `docs/decisions/threshold_v2_20261124.md`;
the frozen rules are `configs/threshold_rules_v2.json`.
SHA-256: `4af403dea97aea4bf77d30b621b4f17dcd5e09f0b886674fd9a510755645bb00`.

B is the formal empty-target gate, scoped only to 24 confirmation objects /
95 targets (at most one empty). A is supplementary and cannot change acceptance.
The former five-point improvement rule is superseded by paired v1 GPU tolerances.
Failure retains the entire original v1 configuration, with no runner-up.
Reference hashes and original pilot partition are archived beside the decision.
The eight query reviews remain pending; no GPU or pilot inference was run.

## 2026-11-24 — Accepted coordinate serialization difference before v2 pilot

The team approved this disposition before v2 pilot inference. The original strict
GPU regression remains FAILED at probability tolerance 1e-6; neither that tolerance
nor the report is changed. The maximum soft-probability difference was
5.066394805908203e-6. All target IoUs and all vote arrays were unchanged on the
six original tuning objects. Holding model probability maps fixed and recovering
the verified original float64 sampling coordinates reproduced all 24 prompt arrays
bit-for-bit. This is an explained serialization difference, not a strict pass.

V2 pilot and any subsequently authorized full rerun use the stored float32
`points.npy`, consistently with downstream B/C coordinates. V1 reference lifting
used in-memory float64 coordinates. The measured coordinate-induced probability
difference is on the order of 1e-6 (maximum 5.07e-6 in this diagnostic), with zero
observed IoU change; it is far below the 0.01 IoU tolerance. Collision gates remain
integer target counts and are evaluated independently; no conversion of probability
error into a count tolerance is implied. No broader detector/model change is
excused by this disposition.

The original failed report, float64 diagnostic, and summary are archived under
`docs/decisions/evidence/v1_coordinate_regression/` with SHA-256:

- `regression_report.json`: `3960c5061153e2cf8f478762bf18ccc030077ed61a96f536e876ebadd09a28bd`.
- `precision_all.json`: `989c58bcf83c2cbf1b5d0fd21bf3058e6b0c61b690f3c786c4cb81a4fd9d42c4`.
- `regression_summary.html`: `0b8b2713a2853ce0875e6f1e1634a4bcc58da9278bfaebcf8137d0d4df154e54`.

Query-table SHA-256 remains `2ff1d6107379dd741ed85941314983eb303019dcb1796388a74ab07cd7c2da05`.
Threshold-rules SHA-256 remains `4af403dea97aea4bf77d30b621b4f17dcd5e09f0b886674fd9a510755645bb00`.
The immutable threshold decision and formal B/supplementary A gates are unchanged.
Only the three-threshold pilot is authorized under the existing total $5 budget;
full rerun remains separately gated.

## 2026-11-24 — V2 development pilot passed; bulk approval pending

The frozen procedure selected threshold 0.25. On the six tuning objects, 0.25
and 0.30 were eligible and tied within 0.005, so the lower threshold was selected.
The selected candidate passed every formal confirmation gate, including B.
The immutable threshold rules and query hashes remain unchanged.

This is a development readiness audit, not an experimental result: all 30 objects
are seen-train objects previously used for policy development. Do not place these
numbers in the held-out experiment results table or claim generalization. On the
24 confirmation objects (95 text targets), object-macro text IoU was 0.410218 for
v1 and 0.456146 for v2; hard/near collision target counts both changed from 7 to 3,
and empty-target counts remained zero. Model and query changes were combined;
the contribution of each cannot be determined from this comparison. No additional
model/query ablation is authorized or run by this record.

Small audit records are archived in `docs/decisions/evidence/v2_pilot_20261124/`.
The threshold audit SHA-256, to bind in any future bulk run approval, is:
`a98f1b46c91a5b282d47ce79b7eea55536d0a61087d46b2b96ae4e3049d205f8`.
The archived SHA256.json enumerates the other small evidence files. Large arrays
and the 281 MB output archive are not committed to Git. The package hash was
verified after download, all 90 outputs passed local intermediate and source/hash
verification, and a local audit exactly reproduced the remote audit.

The supplementary click comparison uses the same 30 seen-train objects and 252
instance targets. Stored points, GT, clicks.json and click visibility were checked
byte-for-byte unchanged. With logit lifting and probability > 0.5, object-macro
click IoU changed from 0.303578 to 0.309038 (+0.546 percentage points), while
target-macro IoU changed from 0.294114 to 0.291381 (-0.273 percentage points).
Target-median IoU changed from 0.316704 to 0.308608. Both have zero empty targets.
Vote metrics and all per-object values are retained in click_comparison.json.
This is mixed descriptive evidence, not uniform improvement or a new selection
gate; it does not alter pilot acceptance. The reproducible script is
`scripts/compare_pilot_clicks_v2.py`.

The original strict regression failure and accepted coordinate-serialization
disposition remain recorded above and unchanged. V2 uses stored float32 points.
Future bulk execution must use the selected pilot's exact model provenance,
software versions and CUDA device, with no environment reinstall. The existing
instance is stopped; its retained EBS environment remains available and billed.

Full-500 execution still requires explicit team approval and a separately agreed
spending cap; the prepared approval remains bulk_approved=false. After any approved
bulk run: verify intermediates, calibrate simulator v2 using train only, use val
for checking only, complete full schema/hash verification, and then publish data-v2.
Do not treat simulator-pending intermediates as frozen training-ready data. Do not
inspect held-out test semantic quality during this process.

## 2026-11-24 — Bulk execution and spending authorized by Xinyi

Xinyi authorized starting the proposed full-500 prompt rerun at threshold 0.25
with a new total spending cap of USD 5, three hours for computation and no later
than 3.5 hours for shutdown. This supersedes the pending bulk approval above.
The approval is archived in `docs/decisions/evidence/v2_bulk_20261124/run_approval.json`
with SHA-256 `718e7768252ee42b43e4890f6da8f6656d1b2c57cec8b9fabf6434eeafa82921`. It binds the unchanged query/rule
hashes and the successful pilot audit. Use the same retained instance and exact
pilot environment; do not reinstall packages or alter model weights.

The controller's absolute execution cutoff is 2026-11-25T06:10:56.809668+00:00;
OS shutdown is conservatively scheduled for 2026-11-25 06:40 UTC. No extension is
authorized. Results go to a separate bulk500 directory; old data remain unchanged.
Verify prompt intermediates and all hashes, transfer and verify locally, then stop.
Simulator v2 is assigned to the teammate. No simulator fitting or held-out test
semantic evaluation is authorized in this run. Output remains training_ready=false.


## 2026-11-25 — Full-500 prompt intermediate verified

All 500 objects completed at threshold 0.25 in the selected pilot environment.
Local intermediate verification passed for 500/500 objects; all 26,500 per-file
hashes exactly match the remote verification manifest. The downloaded archive
SHA-256 is `075272a36be2b891aaa96d9702ffa78490ac9c07cf722c38c36cfcb248e40bb1`.
Evidence and English handoff instructions are in
`docs/decisions/evidence/v2_bulk_20261124/`.

This is a prompt-only intermediate, with simulator pending and training_ready=false,
not the final data-v2 release. Simulator v2 remains assigned to the teammate:
calibrate on train only, use val for checking, then perform complete schema and
hash validation before freezing training data. No test semantic metrics were
inspected. Original splits, GT, clicks, rendering, visibility and DINO files were
preserved and verified against v1. Large arrays and archives stay outside Git.

SSH shutdown succeeded after transfer. At the time of this record the console
showed stopping; final stop confirmation remains tracked separately. Retained
EBS storage continues to incur charges.


## 2026-11-25 — Handoff review and stop confirmation

The teammate reported independent verification of all six release assets,
500 objects, the complete per-file hash manifest, and unchanged clicks and
legacy simulator arrays. Simulator v2 is assigned to the teammate; A will not
start a duplicate simulator implementation.

AWS EC2 console confirmation at 2026-11-25T05:14:30.955646+00:00 showed the
instance stopped. EBS is retained, not deleted, and storage remains billable.
See `docs/decisions/evidence/v2_bulk_20261124/stop_confirmation.json`.
The repository delivery_validation.json now records this later confirmation.
The previously published release record with console_stop_confirmed=false was
an earlier snapshot; its published bytes and the data archive are not replaced.

Approval wording distinguishes research agreement from execution/spending
permission: the archived approved_by=user refers to Xinyi's authorization in
this chat. The original run_approval.json is hash-bound to the run and remains
unchanged. No separate team-vote attribution is added without confirmation.


## 2026-11-25 — A ownership restored by the updated three-person schedule

The user supplied an updated schedule assigning simulator v2 back to A (Xinyi),
alongside data delivery and E7, consistent with docs/team.md. This supersedes the
previous teammate-simulator handoff. B retains model/training ownership; C retains
evaluation and baseline ownership. A will not modify their directories.

A will preserve the prompt intermediate and legacy arrays, calibrate a separate
structured simulator on train v2 real prompts only, and use val only for a
post-calibration descriptive check. Generator rules and calibration objectives
must be recorded before fitting; this ownership entry does not freeze unfinished
simulator rules. No additional selection pilot or test semantic tuning is added.
Final data-v2 requires separate complete-schema, immutable-file and hash checks.
E7 uses B's unified training interface once available, with train-only stratified
nested subsets, subset-specific PCA and matched total optimizer updates.


## 2026-11-25 — Simulator v2 rules recorded before calibration

A implements spatial-empirical-v2.0 separately from the legacy simulator.
The pre-calibration rules are in docs/simulator_v2_rules.txt: train-only empirical
error-rate, spatial-concentration and conditional-confidence fitting; independent
object-weighted donors with recipient exclusion; spatial patches and nearby
background spill; unchanged visibility. Whole-view failure is not identifiable
from lifted arrays and is not claimed as a fitted mechanism. This is an explicit
modeling limitation. Val distributions are inspected once after calibration and
generation freeze, without tuning or invented acceptance gates. Schema readiness
is distinct from demonstrated real/synthetic distribution fidelity.


## 2026-11-25 — First simulator v2 candidate generated

One fixed train-only calibration was materialized for all 500 frozen objects.
Calibration SHA-256: 079891d71ffa860e69e9a360a5bfeb22c519fe62af04fdae15aace6f2cb3afec.
All source arrays/files except intentionally extended metadata were verified
unchanged; original complete.json is retained as prompt_intermediate_complete.json.
The new candidate passed complete schema checks. training_ready refers to data
format/integrity readiness, not a claim that synthetic and real noise are identical.

On seen val, object-macro text IoU is real 0.36227 / sim-v2 0.35213 / legacy 0.37364;
click is real 0.30449 / sim-v2 0.28332 / legacy 0.20422. The new spatial generator
better matches FP concentration, but FN concentration remains high. No parameters
were changed after viewing val; no downstream efficacy claim is made. Full
summary and limitations are in docs/decisions/evidence/simulator_v2_20261125/RESULTS.txt.
This is a local candidate, not a published final data-v2 release. Original prompt
release, frozen queries, thresholds and train/val/test membership remain unchanged.


## 2026-11-25 — User-authorized local v2 training baseline

Executed an isolated development runner without modifying B/C modules: existing
ResidualRepairNet, pure Dice inherited from v1 diagnostics, raw representation,
Adam 0.001, batch 4, 1500 fixed updates, seeds 0/1/2. Both text and click protocols
compare real/sim/mixed training (exact 50/50 per mixed batch) on 290 seen-train
objects, evaluated on real prompts of 55 seen-val objects. This is a short-budget
development baseline, not a final E3 registration or convergence claim. The
simulator parameters were not changed and no test arrays were accessed.

Category-macro IoU: text raw 35.04%, smoothing 38.53%, real-trained 38.43%,
sim-trained 37.67%, mixed 38.12%; click raw 30.37%, smoothing 44.87%, real-trained
46.80%, sim-trained 46.55%, mixed 46.32%. Real-trained minus smoothing is -0.10pp
for text (descriptive paired object CI [-0.61,+0.38]pp) and +1.93pp for click
([+1.27,+2.70]pp). Repeated-val use precludes confirmatory interpretations.
All 18 checkpoint reloads exactly reproduced val outputs. The run took 150.2s
on local CPU. The threshold convention is >=0.5, inherited from the model code;
prior simulator distribution diagnostics used >0.5, so ties can change raw scores.
Records are in docs/decisions/evidence/v2_training_baseline_20261125/.


## 2026-11-25 — Team E7 interface and size-conditioned simulator limitation

The teammate reproduced the simulator candidate and accepted it for candidate
integration. Their train-text audit reported visible targets under 100 points:
real FN 44.7%, simulated FN 30.9%; larger targets: 29.4% and 28.9%. Donor sampling
is not size-conditioned. These teammate-reported figures are recorded as a
limitation, without recalibration after val inspection. Candidate publication
status is corrected in RESULTS.txt; previously published archives remain intact.
The historical no-recalibration decision for v2 was subsequently superseded by
the explicitly authorized v2.1 revision below; v2 itself remains unchanged.

A implements the agreed E7 subset/PCA interface. Seed 20261125; each category
gets its own SHA256-derived shuffle seed, shuffled once, with half-up rounding
and at least one object. Sorted nested subsets contain 74/145/290 seen-train IDs.
The frozen manifest hash is 70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b.
Only data/splits/e7_subsets.json is excepted from Git's data exclusion rule.

PCA fits all feat_vis=1 points within the exact subset, 384 to 64, centered,
not whitened, with deterministic sign convention. NPZ keys are mean/components;
the sidecar replaces .npz with .json. train_ids_sha256 uses UTF-8 compact JSON of
sorted IDs, ensure_ascii=False, no trailing newline; the shared helper is
srepair.preprocess.e7_subsets.train_ids_sha256. No val/test features are used.
The method is ported from B's dino_smoke.pca_fit without modifying B's module.
Training awaits the E4 configuration and registered seeds; no E7 runs launched.

### 2026-11-25 — Simulator v2.1 preregistered size-conditioned donors
The user requested a final revision based on train size bias. Rules are fixed in
`docs/simulator_v21_rules.txt` before generation: visible-target bins <100,
100–399 and >=400 independently per protocol; same-bin independent train donors
only, retaining object-uniform sampling. No optional distance fitting. Prior v2
val diagnostics were viewed once; v2.1 val will be described once, without further
selection or tuning. v2 remains preserved. Cross-part confusion and whole-view
failures remain unsupported. No B/C training or shared schema changes.

Simulator v2.1 completed: 500 objects, full schema/immutable-file checks and
independent donor-bin/hash/visibility checks passed. Calibration SHA-256: `629079c179477bd4ac530475f82e9b5288151de664cb534ebc889dd487d30471`.
The single descriptive train/val report is frozen; residual discrepancies are
recorded in evidence/simulator_v21_20261125/RESULTS.txt. No post-val changes.

### 2026-11-25 — B train-only global DINO scaling and provenance repair

Following the requested code review, the unified trainer divides all 64 PCA
coordinates by one scalar: population standard deviation (ddof=0) of projected
PC1 over all visible points in the exact current training subset. Projection
uses A's existing project() helper; accumulation is float64. The same rule is
used for fitted and loaded PCAs, with a separate fit for each E7 subset. No
per-dimension normalization or whitening is introduced, and no val/test point
fits the scalar. The numeric scalar, method and count are written to pca.json
and bound to the checkpoint; inference rejects absent/mismatched scale values.

This changes DINO input amplitudes and therefore affects earlier unscaled DINO
results, including the short engineering runs. Those checkpoints are retained
as historical evidence and require retraining before use in revised E2/E7 or
DINO-dependent cross/E6 comparisons. No-DINO results are unaffected. This is a
training-input correction, not a claim that the final E2/E7 configuration has
been chosen. The review-specified 200-step real-click and p025 mixed-click runs
are engineering checks using seen val only, not formal experiment conclusions.

External PCA NPZ bytes and original SHA-256 are preserved; subset manifests
must explicitly include their training-ID hash. Simulator version and
calibration SHA-256 are recorded for both admitted train and val objects, with
inconsistent values rejected. No shared schema, frozen config or A/C source
module is edited. Owner: B; human integration review remains pending.

Review checks completed on fresh outputs (200 updates, seed 0, seen val only):
real-click DINO category IoU 0.311355, p025 mixed-click DINO 0.360642.
Train-only scale agrees with direct NumPy std: 10.6931022850 / 10.8343939217.
The p025 source and copied NPZ hashes agree (50f5812065e7d649...), and all
55 p025 validation probability arrays and metrics match checkpoint replay
exactly. Full dependency suite: 86 passed. No real test arrays were evaluated.

### 2026-11-25 — B development runs on seen val: budget, E1 to E3, crosses

Status: development results, not final. Every number below is seen-val
category-macro IoU (%) from the unified entry at commit 79dfa29 (clean working
tree), on simulator v2.1 data reproduced locally (calibration `629079c1...`;
verified_hashes.json SHA-256 `c0a28604...`, equal to A's). Training used all
290 seen-train objects; evaluation used all 55 seen-val objects. No test array
was read. CPU only. Outputs stay local under `outputs/budget_check/` and
`outputs/e123/`, which Git ignores.

Selection on val. The update budget, the output head and the output-threshold
candidates below were chosen by looking at seen val, and each run then picks its
own output threshold on seen val. These numbers are therefore optimistic for
the chosen settings. No bootstrap intervals have been computed yet; C owns them.

**Budget check.** Small network, real prompts, raw input, no DINO, batch 4,
Adam 1e-3, BCE + Dice, seeds 0 and 1, threshold candidates 0.1 to 0.7.

| Protocol | Head | 1500 | 4000 | 10000 |
|---|---|---|---|---|
| text | direct | 38.77 | 40.23 | 40.38 |
| text | residual | 37.29 | 38.41 | 38.54 |
| click | direct | 47.37 | 48.03 | 47.73 |
| click | residual | 45.58 | 48.06 | 48.32 |

Moving from 4000 to 10000 updates changes results by less than the seed spread
(0.3 to 0.8), so the base configuration is 4000 updates with the direct head.
The selected output threshold is 0.1 to 0.4 in all budget runs and usually 0.2
to 0.4 later; rank arms sometimes select 0.5 or 0.6 and legacy arms 0.7. The
candidate list therefore stays at 0.1 to 0.7.

**E1 to E3.** Base configuration as above; seeds 0, 1, 2; mean and population
standard deviation over seeds. E1 raw, E2 (a) and E3 real are the same
configuration; their results are identical for every seed, as are the three
cross arms that duplicate E1 to E3 runs.

| Experiment | Arm | Text | Click |
|---|---|---|---|
| E1 | raw | 39.74 ± 0.71 | 47.99 ± 0.05 |
| E1 | augment | 39.86 ± 0.09 | 47.86 ± 0.45 |
| E1 | binary (input threshold 0.5) | 39.39 ± 0.20 | 47.23 ± 0.40 |
| E1 | rank | 33.70 ± 0.41 | 36.69 ± 0.85 |
| E2 | (a) no DINO | 39.74 ± 0.71 | 47.99 ± 0.05 |
| E2 | (b) DINO | 42.51 ± 0.86 | 50.26 ± 0.60 |
| E2 | (c) parameter-matched, no DINO | 39.71 ± 0.27 | 48.21 ± 0.18 |
| E2 | (d) shuffled DINO | 39.33 ± 0.25 | 48.26 ± 0.26 |
| E3 | real | 39.74 ± 0.71 | 47.99 ± 0.05 |
| E3 | mixed 50/50 | 39.71 ± 0.13 | 48.11 ± 0.04 |
| E3 | sim v2.1 | 38.26 ± 0.60 | 47.91 ± 0.42 |
| E3 | legacy sim | 36.12 ± 0.39 | 46.10 ± 0.31 |

E2: DINO adds about 2.8 points (text) and 2.3 points (click). The parameter-
matched and shuffled controls do not, so the gain is not explained by capacity
or by extra input channels. E3: v2.1 training matches real training on click
and trails it by about 1.5 points on text; legacy trails by 3.6 (text) and 1.9
(click). Legacy-trained models always select threshold 0.4 to 0.7, which points
to miscalibrated outputs.

E1 robustness. Monotone changes to prompt values (center 0.8, power 0.5 and 2,
temperature 0.5 and 2) leave rank unchanged and cost raw at most 1.60 (text)
and 2.68 (click). Patch errors dominate every representation: an extra patch
costs 9 to 11 points on text and about 19.5 on click; a missed patch costs 5 to 8.
Unexplained: on text, rank gains 3.27 points under local noise. One possible
cause is broken ties among equal prompt values; this has not been checked.

**Crosses.** One seed (0) per cell; source × representation × DINO.

| Protocol | Source | Representation | No DINO | DINO |
|---|---|---|---|---|
| text | real | raw | 40.04 | 41.65 |
| text | real | rank | 33.95 | 41.67 |
| text | sim | raw | 38.54 | 41.07 |
| text | sim | rank | 27.29 | 37.17 |
| click | real | raw | 48.04 | 49.72 |
| click | real | rank | 35.95 | 45.36 |
| click | sim | raw | 47.42 | 48.90 |
| click | sim | rank | 31.93 | 43.15 |

DINO helps in all eight cells and most with rank (7.7 to 11.2 points).

**DINO robustness follow-up.** The single-seed tie between rank and raw with
DINO on text was rerun with seeds 0, 1, 2 and all E1 perturbations.

| Protocol | Arm | Identity | Worst monotone | Extra patch | Mean of 9 conditions |
|---|---|---|---|---|---|
| text | raw + DINO | 42.51 ± 0.86 | 40.72 | 31.95 | 39.95 |
| text | rank + DINO | 41.40 ± 0.25 | 41.40 | 28.11 | 39.21 |
| click | raw + DINO | 50.26 ± 0.60 | 48.28 | 30.72 | 46.92 |
| click | rank + DINO | 45.19 ± 0.14 | 45.19 | 23.71 | 41.92 |

The tie did not hold. Rank + DINO is only better under monotone value changes
and is worse on identity prompts and extra patches.

**Provisional choice for the 11/28 freeze.** Both protocols: raw representation,
DINO (pca64, train-only global scale), direct head, 4000 updates, output
threshold chosen on seen val from 0.1 to 0.7. Rank + DINO is reported as a
robustness comparison, not as the main configuration. To be confirmed with C,
since E4 and E7 reuse this configuration, and registered in seed_registry.md
before any test run.

Open items. Comparisons with C's raw-prompt, smoothing and Point-SAM numbers
need the same threshold rule on both sides; C's current baselines use a fixed
0.5. Confidence intervals wait for C's object-level bootstrap. When several
runs share the CPU, set `OMP_NUM_THREADS` and `MKL_NUM_THREADS`; without them,
one parallel batch ran about three times slower than usual.

### 2026-11-25 — B correction: the raw-input DINO gain is concentrated in Mug

Status: correction to the E2 and cross-table wording in the previous B entry.
No run was added or changed. Numbers are recomputed from the saved per-target
`val/identity/metrics.json` of the same runs. C's E6 report (commit b2f7469)
first pointed out the per-category pattern; the table below confirms it locally.

Seen val has 5 Mug objects (11 text targets, 11 click targets) out of 55.
Category-macro IoU gives Mug the same weight as Chair (14 objects, 83 text
targets), so a large gain on Mug alone moves the headline number.

E2, mean of seeds 0, 1, 2. "Without Mug" is the macro over the other five
categories. "Object" is the object-macro IoU.

| Protocol | Arm | Category-macro | Without Mug | Object | Mug, seeds 0/1/2 |
|---|---|---|---|---|---|
| text | (a) no DINO | 39.74 | 36.42 | 40.72 | 57.7 / 56.7 / 54.6 |
| text | (b) DINO | 42.51 | 35.70 | 41.89 | 78.7 / 74.6 / 76.4 |
| text | (c) parameter-matched | 39.71 | 36.35 | 40.73 | 56.4 / 58.0 / 55.2 |
| text | (d) shuffled DINO | 39.33 | 35.12 | 39.94 | 60.8 / 60.5 / 59.8 |
| click | (a) no DINO | 47.99 | 43.79 | 48.12 | 68.5 / 70.0 / 68.5 |
| click | (b) DINO | 50.26 | 44.15 | 49.35 | 81.5 / 80.3 / 80.5 |
| click | (c) parameter-matched | 48.21 | 43.22 | 48.07 | 73.8 / 73.7 / 71.9 |
| click | (d) shuffled DINO | 48.26 | 43.63 | 47.83 | 72.1 / 71.2 / 71.1 |

Per-category DINO minus no DINO, same runs:

| Protocol | Bookcase | Chair | Lamp | Mug | Sofa | Table |
|---|---|---|---|---|---|---|
| text | -0.48 | -0.73 | -0.69 | +20.20 | -1.01 | -0.72 |
| click | +3.69 | +1.15 | -2.08 | +11.80 | -1.19 | +0.24 |

Crosses, seed 0, DINO minus no DINO:

| Protocol | Source / representation | Category-macro | Without Mug | Object |
|---|---|---|---|---|
| text | real / raw | +1.62 | -2.26 | +0.02 |
| text | real / rank | +7.72 | +2.39 | +5.33 |
| text | sim / raw | +2.53 | -2.18 | +0.39 |
| text | sim / rank | +9.88 | +4.76 | +9.15 |
| click | real / raw | +1.68 | -0.58 | +0.56 |
| click | real / rank | +9.40 | +7.03 | +8.35 |
| click | sim / raw | +1.48 | -0.97 | +0.13 |
| click | sim / rank | +11.23 | +5.43 | +8.78 |

Corrected reading.

- With raw input, the DINO gain on the small network comes from Mug. On text,
  the other five categories all decline slightly (0.5 to 1.0 points). On click,
  Bookcase and Chair also gain, Lamp and Sofa decline, and the macro without
  Mug changes by only +0.36. The previous sentence "DINO adds about 2.8 points
  (text) and 2.3 points (click)" holds for category-macro IoU only and should
  be read with this table.
- The Mug gain is stable across all three seeds, and neither the
  parameter-matched nor the shuffled control reproduces it. The control result
  therefore still stands, but it shows a category-specific effect, not a broad
  one.
- "DINO helps in all eight cells" holds for category-macro IoU. Without Mug, the
  four raw cells decline (text) or change by under one point (click); the four
  rank cells still gain 2.4 to 7.0 points. DINO helps clearly when the prompt
  values carry little information (rank), and mostly on Mug when they do (raw).
- Mug has 5 val objects, so this is a small-sample observation. Category-macro
  stays the reporting metric; the per-category and object-macro views are
  reported next to it from now on.

Effect on the provisional configuration. Raw + DINO remains the best
category-macro arm on both protocols, so the provisional choice is unchanged,
but the claim attached to it is narrowed as above. For comparison, C's E6
PointNet++ click runs show a DINO gain in all six categories; the narrowing
applies to the small network. The team decides on 11/28 whether these
per-category views change the main configuration.

### Imported A/C clarification to the historical simulator-v2 record

The historical no-recalibration decision for v2 was superseded by the explicitly authorized v2.1 revision; v2 artifacts remain unchanged.


### 2026-11-25 — Teammate replication and E7 integration clarification
The teammate independently reproduced simulator v2.1 calibration 629079c1...,
500-object verification and verified_hashes.json SHA-256
c0a286042e0a509fe9498177048e9c2395593e9219e31415150301ab1061b685.
They reproduced the subset JSON byte-for-byte and p025/p100 PCA within 1e-14 of
the original implementation. These are teammate-reported replications; A's local
hash independently matches. Full-train IDs match p100, permitting E2 PCA reuse.

PCA compatibility uses actual feature/visibility input hashes, matching train IDs,
manifest and NPZ hash, not dataset_calibration_sha256 equality. The latter records
historical fit provenance; current simulator identity belongs in the run audit.

B reports a post-PCA scalar division using the current subset's first-component
standard deviation over visible training points, separately per subset. This is
not whitening, does not alter PCA files, and must be fitted without val/test points.
Actual branch implementation and numerical convention remain pending A-side review.

Frozen v2.1 limitations also include train click FP underestimation: large targets
29.0% real versus 18.9% simulated; medium 38.0% versus 31.9%. These already exist
in the frozen diagnostic report. No new diagnostics or recalibration are performed.

### 2026-11-25 — A/B E7 interface verification
B commit 79dfa29 passed 21 unit tests and 12 train-only single-update integration
checks (three subsets, two protocols, DINO on/off). PCA bytes are preserved;
subset mismatch and nontrain IDs fail. PC1 population scales agree with independent
NumPy calculation. Actual entry is srepair.model.train --config, not model.run.
No real val/test arrays or metrics, no formal E7 training. Evidence and portable
check script: docs/decisions/evidence/b_integration_20261125/.


## 2026-11-25 — C / Yunxiang development baseline execution

Owner: Yunxiang's assigned C tasks, executed with Codex assistance. This entry
records C's local implementation and selection, not a new team-wide protocol
vote. Source snapshot: `a15ef28456c7d7dce5b547dd3aeecea863338885`.

- Verified the full prompt-intermediate archive and all 26,500 input-file hashes.
  Its `training_ready=false` status is unchanged. Used only the real prompts of
  55 seen-val objects for baseline evaluation; no simulator training or test
  semantic evaluation. Simulator v2 remains A's responsibility under the latest
  division of work, superseding the older generic teammate assignment above.
- Raw and 16-neighbor visible-only smoothing share threshold `probability >= .5`.
  Neighbor sets include self; zero visible neighbors produce zero. Targets are
  averaged within objects, objects within categories, then six categories equally.
  95% intervals use 5,000 category-stratified object bootstrap samples.
- Point-SAM uses official weights with the explicitly documented portable CPU
  inference path, 512 groups / 64 points, geometry-only mean/radius normalization,
  and official train/eval RGB normalization to [-1,1]. Exact existing click xyz
  and counts are preserved. Candidate masks are selected by predicted quality.
  See `pointsam_runtime_notes.md` for deviations and possible pretraining overlap.
- The text adapter selection plan compared soft mask input against top-4 positive
  point input using seen-val category-macro IoU, tie tolerance 1e-12, mask on ties.
  Plan SHA256: `50be9ff8e603e68b1f10a7c800ba50f82865ee13eb95fe707e037f02870a530f`.
  **Select mask**: 34.7471% versus 32.5279%. This freezes C's text adaptation for
  later test execution; it is not a significant superiority claim (paired interval
  includes zero), and does not freeze B's learned configurations or seed registry.
- Earlier coordinate/RGB diagnostic outputs remain archived and marked superseded.
  The RGB correction followed official train/eval code, not validation-score choice.
  Only `outputs/yunxiang/v2_val_e4_e5_official_color` is the current comparison.
- E5 uses shared Y-up object-frame transforms: bbox-bottom pivot, stretch 1.2,
  bend 20 degrees about Z, bend span equal to object height. These parameters do
  not depend on predicted or GT selection. Soft and hard weights are both saved.
  Success requires completion in [0.8,1.2], target displacement NRMSE <= .5 and
  background RMS <= .002 times height; no thresholds were relaxed. All 1,398 GT
  correctness controls pass. These are point-displacement tests, not topology tests.
- No AWS resource was started for this work. No final-test log entry was created.
  Final evaluation remains gated on A's training-ready data and B's frozen models.

## 2026-11-25 afternoon — C scope correction and A/B integration

The previous C handoff incorrectly treated B's PointNet++ adapter delivery as a
dependency on B training PointNet++ and delivering predictions. The division of
work assigns **running E6 training to C**. Point-SAM remains the specified public
pretrained baseline; it is not the network to train from scratch for E6.

Imported A 7fb4182 and B 79dfa29 without changing B-owned model files. Downloaded
the released simulator-v2.1 and matching E7 artifacts; official verification
passed 500 objects / 27,500 files. Input identity checks confirm the previous
55-object raw/smoothing/Point-SAM baselines remain applicable. The earlier
simulator-pending statement is historical, not a present blocker.

Prepared a C development plan: both protocols, real/raw/no-DINO, small versus
PointNet++, identical B-example head/loss/optimizer/batch and 1,500 updates,
seed 0. Independent 100-update timing jobs are never used as initial weights.
This is not the final E4 selection or the final E6 E2/E3 robustness matrix; no
final seed registration is implied. B's selected output threshold is preserved;
common-.5 results and saved-threshold results must remain separately labeled.

At this record, only a CPU one-update interface check per protocol/backbone has
run, with its weights discarded. AWS authentication has expired; no new GPU job
has started. Current status and source hashes are recorded in the C integration
documents. No test semantic evaluation or repository publication has occurred.

## 2026-11-25 — C reference replay, calibrated validation and execution hold

This entry supersedes the earlier 1500-update exploratory E6 plan. The current
registered comparison is 3 PointNet++ arms, 3 seeds and 2 protocols, each trained
from scratch for exactly 4000 updates with B's default hyperparameters. Xinyi's
relayed confirmation admits full V2 real prompts plus simulator v2.1 for both
protocols; there is no approved V3. The November 28 team research freeze remains
a separate decision. Data/PCA/configuration identities are recorded in
`c_e6_registration_20261125.md`.

C independently loaded all 18 supplied B checkpoints and replayed all 55 seen-val
objects. All 990 probability arrays are byte-identical to the supplied arrays;
the six main-model runs also match the earlier 330-file handoff. This verifies
weight loading and inference, not an independent reproduction of B training.
All six supplied PCA files match SHA-256
`4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913`.
The 21 B-owned source files remain byte-identical to integration provenance.

E4 applies B's exact threshold grid and tie-breaking rule to all baselines.
Category-macro validation IoU is 35.0449/31.1539 percent for raw prompts,
38.5330/46.2480 for smoothing, 34.7471/52.2438 for Point-SAM and
42.5060/50.2589 for B's three-seed main-model mean (text/click). Point-SAM click
inference uses clicks without the raw repair mask; its pretrained status and
unresolved object-level pretraining overlap prevent an identical-input or
identical-supervision claim. The model's gain over smoothing is concentrated
in Mug. All results are development evidence, not an untouched final-test claim.

E5 retains the prior operators and success conditions; the new protocol record
predates this B-model E5 execution but does not retroactively preregister the
older baseline work. Empty selections count as failures. All 1398 GT controls
pass, while learned-selection edit success remains low. Statistics resample
objects within category after averaging seeds: 55 independent objects, not 165.
See `outputs/c_delivery_20261125/REPORT.html` for full results and limitations.

The user explicitly paused new chargeable training pending borrowing and budget
approval. No E6 full training, EC2 launch/restart or access to Xinyi's separate
account has occurred. Read-only pricing/quota queries and uploading an execution
driver to the user's own CloudShell are preparation, not training. The current
proposal requests at most 2.5 instance-hours and USD 5 incremental spending;
neither is approved. A real 100-step GPU benchmark must determine throughput.
The local 18-run plan and immutable input payload are prepared. Do not use the
new-instance bootstrap's whole-host shutdown commands on a borrowed host.

The corresponding E4 handoff and E7 dependency boundaries are summarized in
`c_handoff_status_20261125.md`. No final-test semantic evaluation or remote
repository publication has occurred.

## 2026-11-25 evening — C user-owned AWS execution authorization

The user explicitly instructed C to use the user's own AWS account and start
training, superseding the paid-execution hold for that account. No borrowing
from Xinyi is involved. The operational ceiling remains USD 5 and 2.5 instance
hours. Live checks found G/VT GPU quotas of zero in us-east-2, us-east-1 and
us-west-2, but sufficient Standard CPU quota. C disclosed the explicit CPU
execution and selected c6i.xlarge in us-east-2 at the queried USD 0.17/hour.
No change to the 18 fixed 4000-update models, seeds, data or B source is made.

CloudShell credentials are short-lived. Actual provider expiry advancement
was observed before launch. The new explicit CPU renewal mode refreshes only
task-specific private S3 input/control/output URLs, enforces a fixed absolute
deadline, exports on lease loss, and stops only the tagged job instance. It
creates no IAM credentials or roles and adds no inbound network access.
CloudShell must remain actively supervised; background processes alone do not
prevent its inactivity timeout. Fifteen offline runtime tests and independent
code review passed before submitting the launch command. This is not a claim
that all 18 runs have completed; runtime records and artifacts determine the
actual completed list and measured throughput.

## 2026-11-24 — Text query table v2 frozen

Confirmed by the whole team on PR #1 (draft at commit ca36df1).
Frozen file: `configs/query_text_v2.json`.
SHA-256: `2ff1d6107379dd741ed85941314983eb303019dcb1796388a74ab07cd7c2da05` (also in `configs/query_text_v2.sha256`).

- Scope: only the mapping from (category, annotation name) to the text query. GT, splits, renders, visibility, DINO features, the model upgrade, threshold rules and the simulator are not covered here.
- 122 annotation names; 44 get a new query (489 of 2,190 set targets); 78 keep the v1 query.
- Rule: a new query names the same part; it never widens, narrows or replaces the target. When unsure, the v1 query is kept.
- Seen categories were checked on seen-train previews only (two independent reviews for the 8 preview-checked names); unseen categories (Bed, Guitar) from annotation terms only. No val or test results were used.
- Mixed-parent sets and hidden parts are kept unchanged and reported separately.
- Checked with the rerun code's `read_queries` and `object_queries`: every set target of all 500 objects has a query, and no object has two set targets with the same normalized query.
- The table is not edited after the v2 rerun starts. Evidence: `docs/proposals/query_text_v2.md`, `docs/proposals/query_review_train_previews.json`.

## 2026-11-25 — C development result publication

C completed the registered E6 study: 18 fresh PointNet++ models, 4,000 updates
each, current V2 real prompts and simulator v2.1, B's original PCA and seeds
0/1/2. [Results](results/c-e6-20261125/README.md) report all backbone/input
comparisons and independently verified metrics. Large artifacts are Release
attachments, not Git history. This publication changes no protocol, dataset,
model implementation or team-wide final configuration. No final-test arrays
were evaluated. The final model/seed/threshold freeze remains a team decision.


## 2026-11-25 — C review follow-up: reachable source, replay and E5

Integrated C on B's 33981dc history, preserving original C commit 1dd6aba and
published results b2f7469 as ancestors; no branch was merged into main. Both
sides' historical decisions and AI-use records are retained. All 36 runs' 19
model Python-file hashes match B 79dfa29 (684 checks); all 21 tracked files
under src/srepair/model also match. Model code and frozen settings are unchanged.

Actual checkpoint replay loaded B's 18 and C's 18 weights strictly and generated
1980 new validation probability arrays. B's 990 files are byte-identical;
PointNet++ maximum absolute probability difference is 1.9073486328125e-6.
One mask bit changes at the frozen threshold (text/no-DINO/seed2), changing
category-macro IoU by -0.0000930281 percentage points. Other runs' binary-mask
metrics are unchanged. Original predictions remain untouched. This is inference
reproduction across CPU environments, not independent training reproduction.

E5 is extended to six real+DINO PointNet++ runs using the original operators,
criteria and thresholds. All 1398 GT controls agree. All eight PointNet++ minus
small-network strict-success intervals include zero; higher click IoU has not
established higher edit success. Background displacement remains the dominant
failed criterion. All continuous measures and failed/empty selections remain
in the report. This extension followed inspection of E6 and is development-only.

Three no-DINO click runs choose the threshold grid's 0.1 lower bound; the grid
is not expanded. The text -6.58 pp precision / +15.21 pp recall contrast compares
PointNet++ with small, both simulated/no-DINO. B's narrowed Mug interpretation
is preserved. PointNet++ versus Point-SAM is presently a mean ordering, without
a dedicated paired interval; pretraining/input differences remain documented.

Text remains primary. The team decides click-model selection on 11/28, records
configs/seeds/thresholds before final test, and retains A's separate E7 subset
PCA/scaling. No final test, new paid training, or final model adoption occurred.
Original Release assets/tag remain unchanged; a separately checksummed supplement
contains the new evidence. See results/c-e6-20261125/followup/README.md.


## 2026-11-25 — C E5 continuous readout and post-hoc background sensitivity

Following team review, the E5 interpretation emphasizes completion, target
NRMSE and background RMS/height with paired object intervals, alongside the
original conjunctive success endpoint. The emphasis was chosen after inspecting
validation results and is disclosed as such. Low strict success must not be
used to deny benefits in continuous metrics or claim equivalent edit quality.

The additional sensitivity analysis uses all five team-requested background
RMS tolerances [0.002, 0.005, 0.01, 0.02, 0.05] times object height, all five
methods, both protocols, both operators, and hard/soft weights. Completion
[0.8, 1.2], target NRMSE <=0.5, original masks/thresholds and edit operators
remain fixed. No best tolerance is selected, and 0.002 remains the original
criterion. The original per-target records are reused, not replaced.

Intervals average targets within each object/seed, then seeds within object,
and resample objects within category for 5000 draws. Categories receive equal
weight. Pointwise intervals are unadjusted and conditional on selected models,
seeds and these six validation categories; they do not remove selection bias.
No final-test or new training work is part of this analysis. Full numerical
results and the complete tolerance curve are in results/c-e6-20261125/e5-sensitivity/.

C also added .mailmap and configured the repository-local future author identity
as Yunxiang. The four C integration commits using Codex <codex@local.invalid>
receive a display mapping; raw commit objects/SHA references are preserved.
Imported A/B source attribution and AI-use disclosure are retained. See
c_git_attribution_20261125.md for the scope and GitHub display limitation.

### 2026-11-26 — B bounded training-budget check for the two main configurations

Status: development check on seen val, requested by A before E7. The rule was
written before any run started (`outputs/budget_main/RULE.md`, local): per
configuration, if the seed-0/1 mean at 8000 updates exceeds 4000 updates by
less than 1.0 point, 4000 is frozen and E7 reuses the existing 100% runs;
otherwise the team decides. Only `steps`, the output path and `log_every`
differ from the existing runs. No test array was read.

Seen-val category-macro IoU (%), seeds 0 and 1, selected output threshold in
brackets. All runs on the same local CPU host.

| Configuration | 2000 | 4000 | 8000 | 8000 minus 4000 |
|---|---|---|---|---|
| text, small + DINO | 41.84 [0.3], 40.38 [0.2]; mean 41.11 | 41.65 [0.2], 42.18 [0.3]; mean 41.92 | 42.64 [0.3], 41.81 [0.2]; mean 42.22 | +0.30 |
| click, PointNet++ + DINO | 51.98 [0.4], 51.81 [0.3]; mean 51.90 | 54.39 [0.3], 53.73 [0.3]; mean 54.06 | 55.60 [0.4], 54.14 [0.3]; mean 54.87 | +0.81 |

Decision under the rule: 4000 updates are frozen for both configurations. E7
reuses the existing 100% runs.

Notes.

- PointNet++ is not fully saturated at 4000 updates: the gain shrinks from
  +2.16 (2000 to 4000) to +0.81 (4000 to 8000), and per seed the second gain is
  +1.21 and +0.41. This is reported as a limitation; under the rule it does not
  change the budget.
- The existing small-network 4000-update runs were trained on this host and
  were reused. The PointNet++ 4000-update runs were retrained here because the
  E6 runs came from AWS. Cross-host check: local 54.39 and 53.73 versus AWS
  55.73 and 52.74 for seeds 0 and 1 (means 54.06 and 54.24). Per-seed results
  differ by about one point across hosts, so the same seed is not bitwise
  reproducible across CPU platforms; the means agree within 0.2.
- The logged training loss is a single batch of four samples every 500
  updates and is too noisy to read as a curve. No run produced a nonfinite loss
  or gradient; the trainer stops on either.


## 2026-11-26 — C synthetic test interfaces and E7 same-instance execution

The user confirmed that all registered models, including E7, must be ready
before the formal test batch starts. No actual test object arrays are opened.
C test entrances now log before object discovery/array access, retain separate
seen/unseen groups, and prevent synthetic/production marker mixing. Point-SAM
requires a bound manifest and the full registered population for test (limit0).
The original B model/predict source is unchanged. Actual synthetic B/C and
Point-SAM runs are recorded in results/c-test-rehearsal-20261126/; labels and
checkpoint-manifest derivatives are artificial interface smoke tests only.

For click E7 the user requested AWS matching the p100 platform, rather than
mixing local and AWS runs. Since the historical p100 instances were already
removed, C disclosed nine new runs on one new c6i.xlarge: p025/p050/p100 times
seeds 0/1/2, always 4000 updates. The new p100 runs are E7-only same-instance
controls and do not replace published E6/main-model outputs. Each subset keeps
its own verified PCA and train-only scaling; the p100 uses the original B PCA.
No pretrained weights are included or resumed.

B 68cf8af's fixed4000-update budget decision is retained in this branch. The
E7 scientific model files remain byte-identical to B 79dfa29. The payload contains
older snapshots of three non-executed helper files, documented in the independent
review; the actual worker, controller, E7 runner and model paths are bound by
separate hashes. No whole-tree training-start identity is claimed.

The execution is bounded by USD1 admission budget, 120 minutes absolute per first
session and6300 seconds training. Live pricing/24h-storage/other reserve estimate
is USD0.668904. Those are operating estimates and stop protections, not an
AWS-enforced billing cap. Cloud resources require backup and authorized cleanup.
A 100-update benchmark is discarded; all completed formal runs must have 4000
updates and 55 validation exports. First-session artifacts remain provisional
until independent audit; partial work is not called complete. Any continuation
must preserve the frozen plan, use a verified exact missing-run ledger and
retain the same EC2 instance under a new, separately bounded receipt.


### 2026-11-26 — Click PointNet++ budget raised to 8000 updates; 15 runs trained

Decision. The click main configuration (PointNet++ + DINO) and every click
PointNet++ comparison it is tested against now use 8000 updates. Under the
pre-declared rule of the previous entry, B's two-seed check (+0.81) meant
freezing 4000. A's later three-seed check on another host found +1.51, +2.09
and +1.85 (paired object interval +0.87 to +2.80, gains also at a fixed 0.5
threshold). All five seed/host pairs were positive, so the team chose 8000 on
this additional evidence. The rule outcome is kept on record; the change is a
team decision made after seeing seen-val results, not the rule's output.

Scope. Changed: click PointNet++ with DINO, without DINO, and with simulated
prompts without DINO, and E7 click (p025, p050; p100 is the main run). Not
changed: the text main configuration (small network + DINO, 4000), every
small-network run, E1 to E3, the crosses, and the 4000-versus-4000 E6 backbone
study.

Runs. Trained by B from random initialization at commit b08cbd0 (clean tree),
seeds 0, 1, 2, all 15 on one local CPU host so that host differences do not
enter the comparisons. Existing checkpoints could not be continued because
they hold no optimizer or RNG state. E7 subsets and subset PCA come from A's
handoff (`e7_click8000_handoff`); A owns E7 design and verification, B ran the
training. main_dino uses B's full-train PCA (`4cb6a3d6...`); A's p100 PCA
(`c6d90d11...`) has the same mean and components within 1.53e-14 and is not
relabeled. The main_dino seed 0 and 1 predictions are byte-identical to the
budget-check runs trained before resume support was added.

Seen-val category-macro IoU (%), threshold selected per run in brackets.

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| real + DINO (main, E7 p100) | 55.60 [0.4] | 54.14 [0.3] | 56.13 [0.2] | 55.29 |
| real, no DINO | 50.28 [0.2] | 49.79 [0.5] | 51.36 [0.2] | 50.48 |
| sim, no DINO | 47.83 [0.1] | 50.17 [0.1] | 47.66 [0.1] | 48.55 |
| E7 p025, real + DINO | 51.91 [0.3] | 52.92 [0.2] | 52.01 [0.3] | 52.28 |
| E7 p050, real + DINO | 53.99 [0.4] | 54.03 [0.3] | 52.75 [0.2] | 53.59 |

Notes.

- These are development numbers; no test array was read. Intervals and the
  downstream E5 rerun belong to C.
- All three simulated-prompt runs select threshold 0.1, the lowest candidate,
  as at 4000 updates. The grid is unchanged; this stays a reported limitation.
- At 8000 updates the click DINO gain is about 4.8 points (55.29 versus
  50.48); at 4000 it was 5.8 on another host. Cross-host values are not
  directly comparable.
- Outputs are under `outputs/click8000/` (ignored by Git) and are packaged for A
  and C as `b_click8000_runs_20261126.zip` with a per-file SHA-256 list.
  `train_state.pt` is kept locally for future `--resume-from`.

### 2026-11-26 — C strict identity test import and batch-statistics rehearsal

Development preparation only; no production test access. Added checkpoint-bound identity export import and supplied-receipt E4/E5 aggregation. Both require durable intent logs and reject synthetic/production mixing. The aggregation averages targets within objects and seeds within objects before category-stratified resampling; deterministic baseline duplicates are folded only when identical. It does not choose the formal model registry.

Actual CLI checks used only copied seen-validation objects, synthetic split=test and one artificial unseen category. The import reproduced prior E4/E5 records exactly. A unified frozen-threshold run covered eight tasks, real seed 0 only, and 20 smoke bootstrap draws; it does not claim all-model coverage or scientific unseen generalization. All 277 integrated unit tests passed. See docs/results/c-test-rehearsal-20261126.

The newly announced click 8,000-update handoff will be audited separately in an isolated B-code worktree. Ongoing pre-existing AWS 4,000-update E7 controls remain historical development evidence; they will not replace the new B 8,000-update main/E7 batch or historical E6.

### 2026-11-26 — C completes candidate-path and current-main test rehearsal

All 93 delivered distinct original checkpoint paths were exercised by original B prediction on isolated synthetic copies of two seen-validation objects: 285 original evaluation conditions and 570 probability arrays. The text E7 six runs and E1/raw six runs were appended without rerunning or replacing the original 81. E1 pairing now uses true raw-trained repair in each of the same nine conditions. The inventory is a candidate readiness list, not approval or selection of the 11/28 test arms.

A separate current-main chain runs all three real text small/DINO4000 seeds and all three click PointNet++/DINO8000 seeds through strict import, C mask/edit evaluation and twelve-task aggregation. Deterministic repeats are folded only after probability and all edit-record equality checks; the learned seeds are not duplicated. Synthetic marker, shared-log, checkpoint/threshold, source and PCA checks and independent peer reviews passed. Fake unseen metadata only tests routing, not generalization; smoke bootstrap is20 versus scientific validation5000. Production test data/log/registry remain untouched.

The independent 30-control, six-text-E7 and six-E1/raw checkpoint audits preserve original configurations, input identities and thresholds. E1 augment has condition-specific validation gains but no demonstrated identity gain; complete tables and intervals are retained. Optional/redundant controls(3) package is the same SHA and was not rerun. See docs/results/c-test-preparation-20261126.

AWS supplementary4000 job reached terminal exit0/uploaded and was observed stopped at07:43:45UTC. Artifact archive SHA/size were verified in CloudShell. Browser download failures and expired AWS sign-in currently block local retrieval and the final9/9 inventory/replay; those steps are explicitly not marked complete. Frozen79 audit source is prepared at ee1638756dc7bae136bf6bd6da8747ca31848389.

### 2026-11-26 — C independently verifies the click 8000-update handoff

Audited B's 15 fresh 8000-update click PointNet++ runs at b08cbd0. All 825 replayed probability files are byte-identical to the delivered files; original input hashes, source hashes, PCA/scale, point/target order and seven-threshold selection tables pass. Optional train_state.pt was absent and not required for forward replay; this is not independent training reproduction.

Updated click E4/E5 uses the delivered main_dino probabilities and frozen thresholds. DINO's category-macro gain is +4.82 pp [3.12,6.48], and +5.29 [3.75,6.84] without Mug. Main IoU 55.292 exceeds Point-SAM's mean by 3.048 pp, but the paired interval [-2.184,7.687] crosses zero. Historical 4000-to-new-8000 comparisons also change host, so they do not isolate update count. Hard selections improve target completion/error while increasing background RMS; soft weights reduce background RMS with roughly unchanged completion. All five post-hoc tolerance points remain, and the original strict criterion remains unchanged.

The team budget change was made after seeing validation evidence and overrides the earlier 4000-stop rule; no saturation claim is made. Text and E6's matched-4000 study remain intact. Full test access still waits for the team freeze and complete registry. See docs/results/c-click8000-20261126.

### 2026-11-26 — C retrieves and verifies the supplementary AWS4000 study

After the expired sign-in was restored, the original45,378,018-byte archive was retrieved with its pre-recorded SHA-256. All9 runs completed4000 updates; frozen79-model source at ee1638756dc7bae136bf6bd6da8747ca31848389 independently rescored all GT/threshold tables and replayed all9 checkpoints/495 arrays. Cross-platform maximum probability difference is3.4869e-6, frozen masks and every target metric are unchanged; original predictions are never overwritten. The instance was rechecked stopped. This resolves the preceding pending-retrieval entry without replacing B8000 main/E7 or historical E6. Scientific scope remains seen-validation supplementary evidence, no final test.

### 2026-11-26 — Text E7 runs (p025, p050) trained by B

Scope. Text protocol E7 with the text main configuration: small network, real
prompts, DINO, 4000 updates, seeds 0, 1, 2. Every config key equals the text
main run (`E2/text/b_dino`) except `seed`, `train_ids` and `pca`. p100 is the
existing text main run. A owns E7 design and verification; B ran the training
so that all three levels share one host with p100. A adopted these runs for
text E7 in place of any text E7 runs on another host. On 2026-11-26 A accepted
them together with the p100 main checkpoints and the click E7 runs: archive and
file hashes, train IDs, PCA, steps, seeds, thresholds and saved val predictions
were verified, and no test array was read. Checkpoint forward replay is C's
responsibility and is recorded by C.

Runs. Unified entry at commit 9cba6b6, clean tree, same local CPU host as
`E2/text/b_dino` (commit 79dfa29). The only model-code change in between is
resume support, which leaves fresh runs byte-identical (verified on real data
for the small network and PointNet++). Subsets and subset PCA come from A's
handoff unchanged: p025 (74 objects, PCA `1494ba41...`, feature scale 10.8344)
and p050 (145 objects, PCA `1e4e89bf...`, feature scale 10.5598). No test array
was read.

Seen-val category-macro IoU (%), threshold selected per run in brackets.

| Subset | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| p025 | 39.10 [0.3] | 42.36 [0.1] | 39.90 [0.2] | 40.46 |
| p050 | 41.39 [0.3] | 40.70 [0.3] | 40.49 [0.3] | 40.86 |
| p100 (`E2/text/b_dino`) | 41.65 [0.2] | 42.18 [0.3] | 43.68 [0.3] | 42.51 |

Notes.

- The text trend is weaker than the click trend (52.28, 53.59, 55.29): p025 to
  p050 is nearly flat, and only p100 is clearly higher. p025 varies more across
  seeds (39.10 to 42.36), and its seed 1 selects the lowest threshold, 0.1.
- Intervals and the final E7 summary belong to A.
- Outputs are under `outputs/text_e7/` (ignored by Git) and are packaged as
  `b_text_e7_20261126.zip` with a per-file SHA-256 list. `train_state.pt` is
  kept locally.

### 2026-11-26 — C review of the proposed 57-checkpoint final inventory

C verified the inventory arithmetic: 24 E1 checkpoints times nine conditions,
plus 33 identity-only checkpoints, yields 249 learned checkpoint-condition
cells. The six deterministic baseline settings are additional. Text E1/raw is
the canonical original checkpoint for both E1 and the text no-DINO control;
its file SHA must not be replaced by the tensor-equivalent E2/a_no_dino SHA.
Formal model rows and team signoff remain pending; this entry is not a freeze.

C independently rechecked all six baseline threshold scans against saved seen-val
probabilities and GT. Every selected threshold is a unique grid maximum. Text
raw/smooth16/Point-SAM select 0.5 because their continuous-score IoUs are highest
there, not because binary scores tie. Click Point-SAM selects the upper boundary
0.7; click raw selects the lower boundary 0.1. These boundary choices will be
reported without extending the grid. No test arrays were read.

Six baseline candidate settings and the E5 candidate contract are linked from
seed_registry.md. B's append-only text E7 decision commit 6920d41 is merged with
the C history retained. The final exact-tag synthetic rehearsal, full validation
replay and single production test batch still depend on B's final registration,
A's acceptance and all three teammates' freeze confirmation. Existing AWS
storage backups remain retained by explicit request.

C also added a separate records-only E5 sensitivity adapter, preserving existing
geometry, metric defaults, strict tolerance and statistical core. The original
55-object click validation JSON matches exactly for 748 means, 1496 CI endpoints
and all 52388 numerical entries. A separate twelve-task synthetic current-main
receipt covers both protocols/groups, four edit cells and all five tolerances.
The integrated 340-test suite passes. Production execution requires final signed
main-checkpoint/threshold and baseline-config bindings, not just a changed status
label. These are preparation checks, not the pending final57 exact-tag replay.

### 2026-11-28 — Final configurations and test arm list (frozen)

Status. Frozen on 2026-11-26, ahead of the November 28 deadline. Written by B
and committed for review in a6d6b0f, with later edits in 1d35750 and ca5b32b.
Confirmed by all three roles:

- A, in the team chat on 2026-11-26: confirms the configurations, arm list and
  execution order below, keeps the accepted E7, click 8000 and text p100
  materials unchanged, and requests no further training or test arms.
- C, in 1b7dfd3 (`docs/c_b_handoff_integration_20261126.md`): accepts all 57
  checkpoints, 19 arms and 249 condition cells and the single-object wrapper.
- B, by this commit.

From this commit on no arm, seed, threshold, PCA, scale or perturbation setting
below may change, and no arm may be added after any test result is seen. A's
live prompt and correction exploration on six seen-val cases is development
analysis only; it does not change the main configuration, is not in the test,
and supports no claim of reliable multi-round interaction.

Supersedes. The provisional choice in the 2026-11-25 entry "B development runs
on seen val: budget, E1 to E3, crosses" (raw + DINO, direct head, 4000 updates
for both protocols). Text keeps that configuration. The click main
configuration changes to PointNet++ + DINO at 8000 updates, as recorded in the
2026-11-26 entry "Click PointNet++ budget raised to 8000 updates; 15 runs
trained". That change was a team decision based on additional seen-val
evidence, not the output of the pre-declared budget rule. The text 4000 versus
8000 budget comparison checked seeds 0 and 1 only (gain +0.30); the text
4000-update main runs have all three seeds. Whether 8000 updates saturate
training was not tested for either protocol.

Main configurations. Both use raw prompt representation, DINO pca64 with the
train-only global feature scale, a direct head, seeds 0, 1, 2, and an output
threshold selected per run on seen val from 0.1 to 0.7.

- Text: small network, 4000 updates.
- Click: PointNet++, 8000 updates.

Test arms. 57 model checkpoints giving 249 model-by-condition cells, plus 6
baseline configurations. The 249 cells do not include the baselines. Every
checkpoint, its training commit, PCA, manifest and threshold is listed in
`docs/seed_registry.md` (arms B01 to B19, generated from the saved run files
by `scripts/build_b_seed_registry.py`).

| Group | Arms | Checkpoints | Conditions each | Cells |
|---|---|---|---|---|
| Main | B01 text, B02 click | 6 | 1 | 6 |
| No DINO | B03 text (also E1 raw and E3 real), B04 click | 6 | 9 for B03, 1 for B04 | 30 |
| Text DINO controls | B05 parameter-matched, B06 shuffled DINO | 6 | 1 | 6 |
| Real versus sim | B07 text sim, B08 click sim | 6 | 1 | 6 |
| E7 | B09 to B12 (p025, p050; p100 is B01 or B02) | 12 | 1 | 12 |
| E1 | B13 to B19 (binary, rank, augment; click raw B16) | 21 | 9 | 189 |
| Total | 19 arms | 57 | | 249 |

Baselines: raw prompt, smooth16 and Point-SAM for each protocol, registered by
C in `docs/seed_registry.md` with their frozen thresholds, smoothing rule,
Point-SAM weights and adapter configuration. Deterministic baselines are not
repeated per seed.

Not in test. The 4000-update PointNet++ runs of the E6 study (kept as the
seen-val 4000 versus 4000 input and backbone comparison); the supplementary
4000-update E7 runs trained on AWS; rank + DINO (`E1_dino`), reported on seen
val only; mixed and legacy prompt sources and the unregistered crosses, kept as
development results.

Scope of claims.

- Q3 is limited to the real versus sim gap, with real and sim arms differing
  only in the training prompt source.
- The parameter-matched and shuffled-DINO controls apply to the text small
  network only; they do not show that capacity is ruled out for click
  PointNet++.
- E1 compares each representation with the raw-trained repair model under the
  same condition (B03 for text, B16 for click), not with the main model.

Frozen evaluation settings. Each checkpoint keeps its saved output threshold
for every condition. E1 uses the nine conditions listed in the registry with
the perturbation rules and the `data.py` hash recorded there; `scale_0.8` is
implemented but not part of the list. The binary input threshold is 0.5 for
every registered checkpoint. PCA files and feature scales are the ones saved
with each checkpoint.

Provenance. Training commits are recorded per arm (79dfa29, b08cbd0, 9cba6b6).
The test batch runs from the final tag `freeze-2026-11-28`. C creates it on
the integration commit that merges B's frozen-status commit, so the tagged tree
contains the frozen entry. A commit cannot contain its own tag's hash, so the
tag's commit SHA is recorded in the test execution log, not in this entry. The
tag is never moved; a needed fix gets a new tag and a new decision entry.
A accepted the E7 and click 8000 packages and the text p100 checkpoints on
2026-11-26. C replayed every candidate checkpoint and recorded
the results under `docs/results/c-test-preparation-20261126/`.

Execution. One logged batch from the final tag, after the synthetic rehearsal
and the full seen-val rehearsal on that tag both pass. Seen and unseen groups
are reported separately. No threshold, PCA or scale is refit on test.

Limitations to report with the test results.

- Thresholds at the edge of the grid: click sim (B08) selects 0.1 for all three
  seeds, text E7 p025 seed 1 selects 0.1, the click raw-prompt baseline selects
  0.1 and the click Point-SAM baseline selects 0.7. The grid is not extended.
- The click 8000-update budget was chosen after seeing seen-val results, and
  training saturation was not tested for either protocol.
- The same seed differs by about one point across CPU hosts; all compared runs
  in this list were trained on one host per protocol.

### 2026-11-26 — C accepts B's complete pending registry and demo wrapper

Merged B through 1d35750, preserving both append-only histories and the exact
marked B registry block. C independently matched all 57 registered checkpoint
SHAs to original local files, safely loaded them, and rehashed 277 model/PCA/
metadata/source files. All 57 records, 19 arms and 249 condition cells agree with
the original artifacts, including the canonical text E1/raw file identities.
No new model forward or object-array access was needed for this metadata audit.

C also independently checked both original seed0 main models on one admitted
seen-val Chair: all 5 text and 8 click target probabilities, hard masks and
serialized NPY bytes equal the original batch exports. No GT or test was read.
The integrated 344-test suite passes; the model directory and predict.py are
unchanged. Timing excludes the external rendering/2D/DINO/lifting pipeline.

This is C's acceptance of the supplied artifacts/settings for the planned
freeze. B's separately committed official freeze status/tag is still pending;
the final exact-tag 57-arm synthetic/val rehearsals and production test remain
unexecuted. See docs/c_b_handoff_integration_20261126.md.

### 2026-11-26 — C fixes the canonical final integration branch

The single final execution source is yunxiang/c-final-integration-20261126.
B ca5b32b is integrated, including the immutable freeze-2026-11-28 tag rules
and val-only demo loader. Older E6 branch references and PR #2 remain historical;
they are not alternative final execution or merge sources. Subsequent C work
is published on the canonical branch rather than synchronizing those aliases.

C will create the named tag only after A explicitly confirms the entire pending
freeze entry, B separately commits its official status, and the integrated tree
contains all required execution bindings. The tag points to that integration
merge commit and is never moved. The tag name and resolved commit SHA belong in
the execution log; an annotated tag object SHA may be recorded separately.
No tag SHA is backfilled into this decision document.

The 344-test suite passes after the merge. Model source remains unchanged, and
the demo inference class is AST-identical to the previous accepted wrapper.
No final tag, actual rehearsal from that tag, production test, new scientific
training/inference, cloud operation or main merge occurred in this update.
See docs/final_execution_source.md.

### 2026-11-26 — C binds the confirmed evaluation to its final execution tree

B's official a26fa62 decision records all three confirmations. C's registry
section is promoted from pending to frozen, and the exact previous baseline/E5
parameters are bound by configs/final_test/execution.json and c_e5_frozen.json.
No model, threshold, PCA/scale, perturbation, bootstrap or arm changes occur.

New orchestration validates the original57 checkpoint files and249 conditions,
training-versus-runtime compatibility, 81 source fingerprints and all native/
downstream receipt links. The old Point-SAM CLI also ran an unregistered top-k
text adapter; the new registered-only launcher uses the unchanged mask/click
operations and never executes that extra adapter. Original model and baseline
implementation files are preserved.

The367-test suite and metadata/development interface checks pass. C commits
these materials before merging B's official status and creating the immutable
tag. Only the subsequent complete synthetic/seen-val runs from that tag can
admit the formal test batch. Tag commit identity is recorded in execution logs,
not backfilled here. See docs/final_execution_recipe.md.

### 2026-11-27 — Post-freeze extension: learning drag edits from a privileged teacher (confirmed)

Status. Confirmed, revision 4. Drafted by B on 2026-11-27. Revision 1, the same
day, followed A's review (unified control points, balanced primary metric with
guard metrics, soft-probability ARAP comparator, per-fold PCA and scale,
completed definitions, new held-out evaluation set). Revision 2 added the
control-point rules and timing from A's teacher pilot. Revision 3 recorded A's
agreement, cited the pilot evidence and stated that benchmark clicks do not
validate real user interaction. Revision 4 adopts C's review of revision 3
(`docs/reviews/edit-learning-rev3-c-20261127/README.md`, commit `2936b13` on
`yunxiang/c-final-integration-20261126`): quality guards separated from
diagnostics, a fixed seed convention and soft-ARAP selection rule, one PCA basis
for the editor, shared anchor and failure rules, and C's staged execution
contract. It takes effect only when A, B and C confirm this revision, after
which a separate commit records the confirmed status. Until then no full
reference label, cross-fitted model or editing network is produced.

Confirmation. All three roles confirmed revision 4 exactly as committed at
`b42bdb9f4adae6e9734ce35525f3694e35b4cfb6` on 2026-11-27. C recorded its
confirmation in commit `aa96b8a` on `yunxiang/c-final-integration-20261126`
(`docs/reviews/edit-learning-rev3-c-20261127/revision4_confirmation.json`),
with SHA256 `b3be8a4e…9b39f` for `docs/decisions.md` and `9c2dcd85…f9ff` for
this section from its heading to the end of the file; B recomputed both hashes
from `b42bdb9` and they match. A confirmed in the team chat after checking
`b42bdb9`, stating that the control, handle and anchor formulas match the
pilot; A has no separate Git record of that confirmation. B confirms as author.
This commit changes only the heading, the first word of the status and this
paragraph; every protocol rule below is byte-identical to `b42bdb9`. Execution
now proceeds by the staged contract below, starting with stage 1 (A fixes and
hashes the shared solver, control and anchor policies, adds the uniform
invalid-target and failure handling and edge-case checks, then generates the
full training labels). The new held-out list and its deduplication record are
frozen before any editing network is trained, without selection by prompt
quality or model performance.

Relation to the frozen study. This is a new experiment after the frozen test
results were seen. It does not change the 2026-11-28 frozen entry, the
`freeze-2026-11-28` tag, any registered checkpoint, threshold, PCA or scale, or
the frozen result tables. None of the original 155 test objects is used for
training, tuning or evaluation; their identity metadata may be read only for
the deduplication audit below. Results are reported separately and labeled as
post-freeze. The original report keeps priority.

Motivation. The project learns which points to select; editing is a fixed LBS
proxy. The seen-val exploration in
`docs/results/post-freeze-exploration-20261127/README.md` found that under an
ARAP drag, repaired click masks reduce both target and background error
relative to raw prompts, and that ARAP on 2,048 points takes tens to hundreds
of milliseconds. A network that imitates ARAP on the same mask therefore has no
speed motivation and cannot beat its teacher on the teacher's own output.

Question. Given the user's control points and drag, the point cloud and an
imperfect soft selection, can a learned model produce a deformation closer to
the GT-conditioned reference deformation than the best method of the
registered geometric family that receives the same selection, controls and
drag?

Scope and claim. Click protocol only; text is considered only if click meets
the success criterion, under a separate entry. Drag edits only. The claim is
limited to approximating the GT-conditioned reference. The comparators are the
best of the registered geometric family, not the best possible non-learned
editor. The networks also receive DINO context, so the comparison is not
matched in all information and is not an architecture-only causal test.

Uses of GT. The reference deformation and scoring use GT. Training also uses GT
for the 15% perturbed-GT input source and for the target/background split of
the loss. Inference on selection and held-out objects uses no GT. The control
points are GT-assisted benchmark clicks.

Control points and drag. Every method receives the same hard constraint: the
target's click points, taken as the `point_index` entries of that target in
`clicks.json`, move by the drag vector exactly. These are the GT-assisted
benchmark clicks of the click protocol, so they exist at inference time; they
are not human clicks. On train and val every click target has exactly two
clicks, and for 92.7% of targets both lie on the GT target. Control rules,
agreed by A and C after A's pilot:

- The control set `C` is the distinct `point_index` values. When both clicks map
  to one sampled point (4 of 123 pilot targets), the target has one control
  point and is kept.
- A control point is the nearest sampled point to the stored click, not the
  click's original `xyz`; the pilot measured snapping of up to 0.135 h, and
  snapping distances are reported. The original `xyz` is never a constraint.
- Controls outside the GT target (9 of 123 pilot targets) are kept for every
  method in training and evaluation; excluding them would filter inputs by GT.
- Results are also reported separately for targets whose distinct controls all
  lie on the GT target and for the rest. This split is descriptive only.

All methods, including LBS and both networks, clamp the control points to the
exact drag. Directions in the object frame (Y up): ±x, ±y, ±z and ±(x + z)/√2.
Lengths 0.05 h and 0.15 h, where h is the object's extent along Y. Sixteen
drags per target.

Shared geometric solver. The reference and every ARAP-based method use the same
point order, symmetric 8-nearest-neighbor graph on the 2,048 points with uniform
weights, ARAP energy convention, 20 alternating local/global iterations and
initialization from the input points with all hard constraints applied. The
solver source is hashed before full reference generation and the hash is
recorded with every run.

Hard handle and anchors. For a base mask `M` and the control set `C`:

- hard handle `H(M) = M ∪ C`, translated by the drag;
- hard anchors `A(M)`: points outside `M ∪ C` whose distance to the points of
  `M` exceeds 0.15 h; they stay fixed;
- distance to an empty `M` is infinite, so all non-control points are anchored;
- the remaining points are solved by ARAP.

Reference deformation. `M` is the GT target. The 0.15 h radius is a fixed design
choice that learned methods inherit through their supervision.

Invalid targets. A target is invalid for every method and input variant, before
any prediction is compared, if its reference has an empty anchor set, a graph
component containing no handle or anchor point, or a failed or non-finite
solve. Counts, reasons and object and target IDs are recorded. No GT-informed
anchor is added and no target is filtered on model performance.

Comparators on evaluation objects. All use the same graph, point order, control
set, drag and solver.

1. LBS: points move by the drag times their hard repaired mask; controls are
   clamped.
2. Hard ARAP with the raw prompt at the registered raw-baseline threshold 0.1,
   using `H(M)` and `A(M)` for that mask.
3. Hard ARAP with the repaired mask at each repair seed's frozen threshold,
   defined in the same way.
4. Soft ARAP with the repaired probabilities `p`, the primary comparator. It
   minimizes the ARAP energy plus `λ_h Σ p_i ||x_i − (x_i⁰ + d)||²` plus
   `λ_a Σ (1 − p_i) ||x_i − x_i⁰||²`, with the control points hard. The
   probabilities are used directly, never thresholded; the penalty diagonal is
   positive for every `p_i` in [0, 1].

For comparators 2 and 3, a mask with no anchors makes the whole object
translate with the drag; this takes precedence over the next rule. Otherwise, a
graph component containing no handle or anchor point stays at its original
pose, the zero-energy choice. Both cases are counted.

Soft-ARAP selection. One global `(λ_h, λ_a)` is selected from {1, 10, 100} ×
{1, 10, 100} on the selection set by the primary metric, pooled over the three
repair-input seeds. Candidates within 1e-4 of the minimum are resolved by
ascending lexicographic `(λ_h, λ_a)`. The pair is frozen before network B's
residual inputs are built or network B is trained, and the same pair is used in
every comparison. Nine candidates exceed each network's four in count, not
necessarily in computation.

Training data. Train split only: 290 objects, 2,484 click targets, about 39,700
target-drag pairs before invalid targets are removed. Reference labels depend
only on GT, the control points and the drag, so all input variants of a pair
share one label. For each training example the input soft mask source is drawn
with fixed probabilities from a seeded generator. The 50/20/15/15 mix is a
preselected recipe, not a claimed optimum.

- 50% cross-fitted repaired probabilities. Train objects are split into five
  category-stratified folds by SHA-256 of the object ID. For each fold, DINO
  PCA (64 components) and its feature scale are refit on the other four folds'
  train points with the existing subset tooling, and the B02 configuration
  (PointNet++, raw representation, Adam, learning rate 1e-3, batch 4, 8,000
  updates, seed 0) is trained on those folds and predicts the held-out fold.
  Fold PCA and scale are used only to produce these repair probabilities.
- 20% raw real click prompts.
- 15% simulator v2.1 click prompts.
- 15% the GT mask as 0/1 probabilities, perturbed by one of the E1 changes
  `local_noise`, `missed_patch` or `extra_patch` with the frozen parameters in
  `src/srepair/model/data.py`, chosen uniformly; the random generator is seeded
  by seed, object, target, change and drag index.

If a source is missing for a target, the draw is repeated among the available
sources and the counts are reported.

Models. Code lives in a new `src/srepair/edit/` package on a branch cut from
`freeze-2026-11-28`; nothing under `src/srepair/model/` changes. The backbone
matches B02 (PointNet++). Every editing-network example, on train, selection
and held-out objects, uses the unchanged frozen full-train DINO PCA (64
components) and feature scale for its DINO input; no held-out fitting occurs and
no frozen B02 artifact is modified. Extra per-point inputs: the soft mask, the
drag vector and a control-point indicator.

- Network A predicts each point's displacement directly.
- Network B predicts a residual displacement added to the output of comparator
  4 for the same input, with the frozen `(λ_h, λ_a)`. It predicts no constraint
  weights. The comparator 4 output is precomputed for training and not
  differentiated, so network B starts from the primary comparator.
- Loss: half the sum of the mean squared distance to the reference over
  GT-target points and over background points, each divided by the squared
  drag length. This surrogate has the same target/background weighting as the
  primary metric but is not the same objective.
- Optimizer: Adam, batch 4, no weight decay, as B02. Grid per network: learning
  rate {1e-3, 3e-4} × updates {10,000, 20,000}, training seed 0. The setting
  with the lowest primary error on the selection set is kept; ties within 1e-4
  go to fewer updates, then to learning rate 1e-3.

Seed convention. Repair inputs come from the three frozen B02 seeds; editing
networks are trained with seeds 0, 1 and 2. Every editing-network seed is
evaluated on all three repair-input seeds (full crossing). The nine
combinations are fixed conditions, not independent subjects. Comparators 3
and 4 use the same three repair inputs; comparator 2 is a single deterministic
result. No training replicate is invented for a deterministic method.

Metrics. All distances are in units of the drag length.

- Primary: balanced error, `(RMS over GT-target points of ||pred − reference||
  + RMS over background points of ||pred − reference||) / (2 × drag length)`.
- Aggregation: drags within a target, targets within an object, repair-input
  seeds and then editing-network seeds within an object, objects within a
  category, categories equally.
- Quality guards, all lower is better: target-region error; far-background
  displacement, the RMS movement of points farther than 0.15 h from the GT
  target, including any off-target controls, whose motion is common to all
  methods; absolute completion deviation `|completion − 1|`, where completion
  is the projection of GT-target displacement onto the reference displacement
  divided by its energy; and local distortion, the mean absolute relative
  change of undirected 8-NN edges whose two endpoints are background, each
  counted once, with denominator `max(original length, 1e-8 h)`, zero when that
  edge set is empty, with zero-edge counts reported. Signed completion is also
  reported.
- Diagnostics, not success gates: control-point error, zero by construction;
  runtime per edit. Network B's runtime is end to end, including the soft-ARAP
  solve and residual inference; cached preprocessing is reported separately.
  No speedup is claimed.
- Intervals: 5,000 within-category bootstrap draws over objects, with seed
  conditions fixed; drags, points and seeds are not resampled as independent
  units.

Evaluation data. Development, selection, the stop rule and the independent
replay use the 55 seen-val objects. The final evaluation runs once on a new
held-out set prepared by A:

- unused PartNeXt objects processed with the frozen pipeline and deduplicated
  against the original 500 objects using existing identity metadata;
- chosen by category and data validity only, never by prompt quality or any
  model result, and frozen by object ID with its deduplication artifact before
  any editing network is trained;
- repaired inputs come from the frozen B02 models, seeds 0 to 2, at their frozen
  thresholds where a hard mask is needed;
- A first checks availability, deduplication and processing time, then reports
  the count and delivery date; neither is promised here;
- the claim is limited to the categories and drag settings actually evaluated;
  if only seen categories are present, it covers new objects of seen
  categories only.

Success criterion. On the held-out set, network B minus comparator 4 has a
negative primary difference with a 95% interval excluding zero, and no quality
guard is detected as worse, meaning no guard difference has a 95% interval
entirely on the worse side. This is not a proof of non-inferiority or a
preservation guarantee. Network A is reported the same way as a secondary
result. A drop in the primary metric alone does not establish a better edit.

Stop rule. After seed-0 screening on the selection set, if neither network's
best setting has a lower primary error than comparator 4, the extension stops:
no further tuning, the held-out set is not opened, and the negative result is
reported. Otherwise both selected settings are completed with seeds 0, 1 and 2,
and network B remains the primary method even if only network A passed the
screen. Quality guards cannot rescue a failed primary comparison.

Failures in execution. Numerical failures outside the invalid-target rule are
preserved, not retried with tuned settings on held-out data and not dropped
for one method only; the affected batch is marked incomplete rather than
reported on a reduced population.

Execution stages.

1. Before full reference labels: this revision is confirmed, and the shared
   solver, anchor and component policies, controls and drags are fixed in
   hashed code.
2. Before training editing networks: the held-out object IDs and deduplication
   artifact, metric code, PCA and scale identities, seed convention, failure
   policy and the frozen `(λ_h, λ_a)` are fixed.
3. Comparators: C implements comparators 1 to 4 with the shared solver.
4. Development: seed-0 screening and the stop rule on the selection set, then
   seeds 0 to 2 for the selected settings.
5. Independent replay on seen-val: C loads the six selected editing checkpoints
   with their configurations and preprocessing, reruns the declared seen-val
   inputs and compares saved outputs before and after control clamping, point
   order, maximum and RMS numeric discrepancy, and saved metrics. A score-only
   recalculation does not count as replay; tolerances are reported and no
   prediction is silently replaced.
6. Held-out admission: the selected models, configurations and hashes, all
   comparators and the held-out list are frozen, the replay passes, and one
   logged evaluation batch runs on the new objects only.
7. Final audit: C audits saved artifacts and aggregation without a second
   held-out forward pass.

Teacher pilot. A ran the reference deformation under revision 1 (protocol
commit `5cec4e7`) on 18 train objects chosen by object ID before inspection:
123 targets and 1,968 solves, all successful. No target had an empty anchor set
or a graph component without a constrained point; anchors did not move and
control error was at machine precision. The median solve took 113 ms and the
95th percentile 157 ms on one CPU thread, so about 39,700 solves take roughly
79 minutes serially; parallel throughput is not yet measured and label
generation logs it. The visual audit shows the target translated and bending
concentrated near joints within the 0.15 h ring. A successful solve does not
establish naturalness or connectivity, and the pilot does not prove that the
full set has no invalid targets. Pilot outputs are diagnostics, not training
data. Evidence: `docs/evidence/edit_teacher_pilot_20261127/` on branch
`xinyi0716/edit-teacher-pilot-20261127`, commits `9db0276` and `0ba2e96` (the
visual audit image); C verified all listed hashes. The two-to-three-hour
network training estimate remains unverified until the first training runs
report actual times.

Not claimed. Unseen-category generalization unless the held-out set contains
unseen categories, text, mesh connectivity or collision, other edit types,
human preference, naturalness beyond the listed metrics, or any speedup.
Control points come from GT-assisted benchmark clicks, not real users; keeping
off-target controls makes the inputs more realistic but does not validate
reliability under real user interaction.

Owners. A: teacher, held-out set, reference labels. B: cross-fitted repair
models, both networks, this entry. C: comparators 1 to 4, the final evaluation,
the independent replay and the final audit.

### 2026-11-28 — C's completed seen-val editing audit and evidence limits

C verified the AWS delivery from training source `1a64545`, loaded all six
selected editing checkpoints and reran all declared seen-val inputs. Each
covers 55 objects, 459 common-valid targets, three repair inputs and 16 drags:
22,032 keyed rows, 132,192 total. All 11 archived per-condition metrics match
within absolute 1e-5, registered before C's forwards; maximum discrepancy is
9.931264468576728e-7. Independent completed-output audit passes. Frozen model,
preprocessing, checkpoint, threshold, lambda and numerical modules are unchanged.

The development analysis averages fixed seed/drag conditions within objects
and uses 5,000 paired object-bootstrap draws within categories (PCG64 seed 0).
B minus C4 balanced error is -0.02377150, interval [-0.03469571, -0.01232499].
Target error, absolute completion deviation and local distortion have worse
differences with intervals entirely above zero; far-background motion improves.
These conditional seen-val results show a tradeoff, not overall editing success.
The primary-only screening `continue`, B's primary role and registered held-out
success rule are not changed after these observations.

The fixed C1--C3 rehearsal completes with no new settings: LBS+repaired mask
0.30184266, hard ARAP+raw prompt 0.29698352, hard ARAP+repaired mask 0.19589488.
These are descriptive category-macro means; the last is lower than predefined
C4's 0.20170237. C4 remains primary as B's residual base; no new inferential
comparison or comparator selection is made. All methods/guards stay visible.

The team explicitly confirmed original AWS pre/post-clamp coordinates were
never exported and asked C to record inability to compare them, using the
checkpoint hashes and all keyed per-drag metrics instead. The requested actual
forward/metric verification is complete, while original pointwise maximum/RMS
errors remain unavailable, not zero. Existing strict historical-coordinate
flags are not rewritten as passed. New C exports and same-host repeats are not
substitutes for missing original arrays. No AWS export rerun was requested.
Evidence and that clarification are in
`docs/results/c-editor-seen-val-replay-20261128/README.md`.

This records evidence and limits, not new models, metrics, thresholds, seeds,
lambda or success criteria. It does not launch or authorize new-held-out
evaluation. Original test/results/freeze and new held-out data remain untouched.
Publication stays on C's branch; main integration is a later team decision.


## 2026-11-28 — C fixed-checkpoint coordinate supplement completed (seen-val only)

After the user selected the additional coordinate-export option, C accepted A's
`a-edit-coord-reexport-v1-20261128` reference at export commit `6f49c94`.
The announced SHA256SUMS self hash is
`2d4aeb86297c918c49a9addc42155848cd827ac5672b52be6fd7b4300da4eef9`.
All ten transport assets and all 348 extracted files were verified. A network
interruption was recovered against the same immutable asset hash; neither
reference generation nor a model/solver was rerun by C. Transport-only scheduling
and recovery receipts are retained in the audit package.

Execution used the registered comparison/intake code at `e6a85ff`. All six
checkpoints, 55 original seen-val objects and 459 common-valid targets are covered:
132,192 conditions, separately before/after clamping, 2,048 canonical points per
condition. There was no spatial matching, case filtering or tolerance change.
Both stages have maximum drag-normalized vector L2 difference
`2.694420992162702e-6`, below the predeclared inclusive `1e-5` threshold.
Global pooled normalized vector RMS is `1.0243747412098189e-7` before clamping
and `1.0234722188111147e-7` after clamping. Over-tolerance case-stage rows and
post-clamp constraint failures are both zero. Coordinates agree within tolerance,
not bitwise. Re-exported scalar metrics equal the archived training metrics
exactly numerically, as independently checked over all 132,192 x 11 values.

A separately implemented saved-CSV/opaque-file audit verified all 264,384 rows,
pooled RMS, maximum/worst-point identities, complete keys, source bindings and
transport hashes. Formal SUMMARY SHA-256:
`7206c35cab838037d68e7be3d96da15d42920009ef8043b4a8f605da5b3c37bf`;
final independent audit SHA-256:
`c63380cdbb0eb1e555da01d4f0d05a3d766d6d431be0494a8a2600e0510a3e69`.
[Report and complete evidence](results/c-coordinate-compare-20261128/README.md).

This is C's numerical acceptance of a **new fixed-checkpoint coordinate
re-export** against its retained replay, not recovery of training-time saved
coordinates. Historical omission flags and the original C receipt remain
unchanged. The team must record acceptance of this supplementary evidence for
stage 5 before authorizing stage 6; this C audit does not run or independently
authorize a new-held-out evaluation. Original-test/new-held-out arrays were not
opened. Frozen models, inputs, lambda, thresholds, failure/success rules and the
previously reported target/background quality tradeoff are unchanged. No main
merge, old-tag movement or AWS operation occurred.

### 2026-11-28 — C freezes revision-4 soft-ARAP weights

Status: frozen. Under confirmed revision 4 (`e8d0b5a`), C executed the exact
registered nine-pair grid on the original 55 seen-val objects, 459 common-valid
targets, three frozen B02 repair-input seeds and 16 drags per target. All
198,288 candidate solves completed with no recorded failure. The one invalid
target from A's accepted seen-val reference is excluded for every candidate.

The selected global pair is **lambda_h=100, lambda_a=1**. Its category-macro
balanced error is **0.2017023749151645**. It is the unique minimum under the
registered inclusive 1e-4 tie rule. Both values lie on the registered grid's
boundaries; the grid is not enlarged and continuous global optimality is not
claimed. Quality guards did not choose a different pair. These are selection-
set results, not held-out editing-network performance or a confidence interval.

Execution source: `e7f2bbe6ef2991765a9066c547e6e921e60968a2`.
Plan identity: `230ab9e9f7d15aa391b26a026533faeb830254a802c19785a59bef3ce02d7caf`.
Frozen file: `docs/results/c-soft-arap-lambda-v4-20261127/evidence/FREEZE.json`.
Its SHA-256 is
`e66e32f2795c139fc0c5c03b7d720034226ca0192b0071ea7a7c8bd6e53ae382`.
The complete grid, immutable source snapshots and two independent completed-
result audit receipts are linked from that directory's README. Both audits
pass: source/input/coverage integrity and separate saved-row arithmetic. The
run used eight local CPU workers, one numerical thread each, about 132.5
minutes; this batch duration is not interactive or network-B end-to-end timing.

The same pair and energy convention are fixed for comparator 4 and network B's
residual inputs. Soft probabilities are unthresholded. Comparator outputs are
absolute float64 coordinates; subtract original points once to obtain the
baseline displacement. No editing network has been trained by C. Either
editing network still requires the actual frozen held-out/deduplication
artifacts under stage 2; later held-out admission/replay rules are unchanged.

C also explicitly confirmed Clarification 1 at B commit `7d71d04` and all four
implementation choices in `docs/b_edit_networks_20261127.md` at `02c6200`,
including fixed data seed 0 shared across editing seeds. Byte-preserved C
confirmation receipts and read-only implementation reviews are in the result
directory's `handoff_notes/`. The full-point GT patches reuse E1 strengths,
not its visibility-restricted support distribution; prefix exactness was
checked by B on its 10-of-20-update smoke case, not independently on full
10,000/20,000-update runs. Network-forward timing is not end-to-end timing.

A's separately published held-out ID/deduplication metadata was reviewed
without reading its data arrays or computing any model-quality metric. This
review did not alter the already-running seen-val selection. It is not
acceptance of model-ready held-out inputs or reference arrays. The original
155-object test, results and `freeze-2026-11-28` remain unchanged; no original
test or new-held-out forward pass was run.

Clarification 1 (2026-11-27): held-out deduplication by geometry. Raised by
A, written by B. Revision 4 deduplicates new held-out candidates against the
original 500 objects "using existing identity metadata", but no geometric
near-duplicate signature exists for those objects, so a re-uploaded or renamed
copy of an original object could pass a metadata-only check. This
clarification allows reading original-object geometry for deduplication only,
under these rules:

- Identity metadata is checked first. A geometric signature is an additional
  check and never replaces it.
- Only geometry is read for the original 500 objects (point coordinates or
  source meshes). GT masks, prompts, features, predictions, metrics and run
  logs of those objects are not read, and no model is run on them.
- The signature method, its parameters and the duplicate threshold are written
  in code and hashed before any distance between a candidate and an original
  object is computed. They are not changed after match results are seen. If
  the registered rule proves unusable, A stops and the team records a revised
  rule before any freeze; a revision may never depend on prompt quality or
  model results.
- Deduplication only removes candidates. It is not used to choose, rank or add
  candidates. For every candidate the record keeps the nearest original object
  ID and its signature distance; each removal is listed with its reason.
- The registered rule, its code hash, the signature outputs, the removal record
  and the final held-out ID list are frozen together under execution stage 2,
  before any editing network is trained.
- The original 155 test objects, the freeze tag and the completed results are
  not changed, and no test forward pass is run.

This clarification changes no evaluation rule, metric or success criterion. It
takes effect when A and C confirm it; their confirmations are cited here when
received.

- A confirmed on 2026-11-27 in commit `9487bb5` on
  `xinyi0716/edit-teacher-pilot-20261127`
  (`docs/evidence/edit_holdout60_20261127/status_clarification.json`). A
  applied it in `ad09ee6`: 72 candidates audited, one Lamp rejected as a
  geometric near duplicate of an original object (signature distance 0.006),
  60 objects frozen, 10 in each of the six seen categories, with list SHA-256
  `fad4e6ce…8b4c`, bound to `audit.json` and `registration.json`. The
  per-object `geometry_near_duplicate_check: "pending"` fields in the frozen
  list are stale candidate-stage metadata; `audit.json` is authoritative and
  records all 60 as not rejected. B checked these counts and hashes.
- C confirmed on 2026-11-28 in the team chat, after checking the text at
  `7d71d04`, and asked that message to serve as the record. Clarification 1
  is therefore in effect.

### 2026-11-28 — Revision 4 stages 4 and 5: development results, replay and held-out admission (proposed)

Status: proposed by B; takes effect when A and C confirm, and their
confirmations are cited here. Until then the new held-out set stays closed.
This entry records completed evidence and proposes one decision (item 1 under
"Decision"). It changes no model, lambda, threshold, metric, seed, condition or
success criterion of revision 4.

Stage 4, development on seen val. A executed B's code at `1a64545` on branch
`yongyi/b-edit-extension` on one AWS `c7a.8xlarge` instance (Ubuntu 22.04,
torch 2.5.1 CPU, numpy 1.26.4, scipy 1.15.3), following
`docs/b_edit_aws_runbook.md`, with no code or configuration change and no
held-out or test read. Results: release `a-edit-networks-aws-v1-20261128`,
archive SHA-256 `56144385588dfb979b93d6c47f517ced4f621b83641359fc7acc4e1debcabb38`.

- Seed-0 screening selected learning rate 3e-4 and 20,000 updates for both
  networks, the smallest learning rate and the largest budget of the grid. The
  grid is not expanded, as registered; reports note that training may not have
  converged. Both selected settings are below comparator 4, so the decision is
  `continue`. A separate 10,000-update run equals the 10,000-update snapshot
  bit for bit. Editing seeds 1 and 2 were then completed for both settings.
- B checked the archive: 179 checks passed, covering file hashes, every
  configuration against `scripts/b_edit/stage.py`, the training audits (commit,
  clean tree, code, cross-fit, reference, PCA, lambda and held-out-list
  hashes, one host type, one source plan), the re-derived selection and stop
  rule, the snapshot equivalence and the re-aggregated summary.

Seen-val means over editing seeds 0 to 2, from C's independent analysis
(`docs/results/c-editor-seen-val-replay-20261128/README.md` at `d44c496` on
`yunxiang/c-editor-replay-20261128`). Distances are in drag lengths; lower is
better.

| Method | Balanced error | Target error | Far-background motion | Completion deviation | Local distortion |
| --- | ---: | ---: | ---: | ---: | ---: |
| Comparator 4 (soft ARAP) | 0.20170 | 0.09314 | 0.30890 | 0.05671 | 0.02743 |
| Network A (secondary) | 0.17717 | 0.14005 | 0.16966 | 0.08554 | 0.04308 |
| Network B (primary) | 0.17793 | 0.13978 | 0.17821 | 0.08854 | 0.04554 |

Paired object-bootstrap intervals for B minus comparator 4 (5,000 draws,
within-category, 95%): balanced error −0.0238 [−0.0347, −0.0123]; target error
+0.0466 [+0.0337, +0.0593]; far-background motion −0.1307 [−0.1578, −0.1039];
completion deviation +0.0318 [+0.0210, +0.0425]; local distortion +0.0181
[+0.0156, +0.0206]. Network A shows the same pattern. The lower primary error
comes from moving the background less while target fidelity, completion and
local distortion worsen; on this development set the registered
multi-criterion success condition is not met. These intervals are conditional
on the selection set, which also chose lambda, learning rate and budget. The
stop rule is primary-only, so `continue` stands; the guard results add no stop
rule and justify no new tuning. Descriptively, comparator 3 (hard ARAP with the
repaired hard mask) has balanced error 0.19589, below comparator 4, and lower
local distortion than either network, so beating comparator 4 is not reported
as beating every geometric method.

Stage 5, independent replay on seen val.

- Checkpoint replay. C loaded the six selected checkpoints on C's host and
  reran the declared seen-val inputs: 132,192 rows, every one of 11 metrics
  within the registered `1e-5` of the archived rows, maximum difference
  `9.93e-7` (`d44c496`; release `c-editor-val-audit-v1-20261128`). C rebuilt
  the comparator-4 val cache with the frozen lambda; its files are not
  byte-identical to the AWS cache.
- Gap. Stage 5 also requires comparing saved outputs before and after control
  clamping. `b_train.evaluate` saved metrics only, so no training-time
  coordinates exist. This is B's omission.
- Coordinate re-export. B added `scripts/b_edit/export_coordinates.py`
  (`6f49c94`; model, feature and metric code unchanged and hash-checked
  against the training audit). A ran it on the retained instance (same type,
  volume and environment). The original comparator-4 val cache matched all
  1,377 recorded hashes, and every re-computed metric of all 132,192 rows
  equals the archived `val_rows` exactly (maximum difference 0). Release
  `a-edit-coord-reexport-v1-20261128`, `SHA256SUMS` SHA-256
  `2d4aeb86297c918c49a9addc42155848cd827ac5672b52be6fd7b4300da4eef9`. B checked
  the receipt, the metric comparison and the point-order and constraint
  records (50 checks). These are coordinates re-exported from fixed
  checkpoints, not outputs saved at training time.
- Pointwise comparison. C compared C's replay coordinates with the re-export
  by canonical point index, before and after clamping, over all 132,192 edits:
  maximum error `2.69e-6` and pooled RMS `1.02e-7` drag lengths at both
  stages, below the registered `1e-5`; zero cases over tolerance and zero
  control-constraint failures (`a4dcee4` on
  `yunxiang/c-coordinate-compare-20261128`; release
  `c-coordinate-replay-v1-20261128`, archive SHA-256
  `2063fb046047da7923567c38472875384d20fae7826cfdb0712ba1d1f3a0c74a`).
- Limits kept in every report: the training-time coordinates were never saved
  (`strict_original_coordinate_replay_admission` stays false); the training
  audit records platform, machine and Python but not the CPU model; arrays
  agree numerically across hosts, not byte for byte.

Decision (proposed).

1. The team accepts the fixed-checkpoint coordinate re-export, together with
   its exact metric agreement with the archived rows and C's pointwise
   comparison, as the replacement for the missing training-time coordinates.
   On that basis stage 5 is recorded as passed, with the limits above.
2. Frozen for stage 6. Selected checkpoints (SHA-256): A seed 0
   `3d100e90…6c79e90`, A seed 1 `3df9d42c…71203e4`, A seed 2
   `ee2fc074…17405e1`, B seed 0 `02b89b0d…797e5f8`, B seed 1
   `46e3412f…f075a02`, B seed 2 `353db6eb…0c7bdf7`, with their archived
   configurations. Comparators 1 to 4 as frozen (repaired hard thresholds
   0.4/0.3/0.2, raw threshold 0.1, lambda `FREEZE.json` `e66e32f2…`), metric
   code `c_metrics.py` `6cfc5295…`, comparator code `c_comparators.py`
   `9042b743…`, and the held-out list `fad4e6ce…8b4c`.
3. The held-out batch runs once, on the 60 new objects only. Before it runs,
   its evaluation code, A's held-out reference package, the frozen B02
   repaired inputs for seeds 0 to 2 and the comparator-4 inputs built with the
   frozen lambda are hashed and recorded here. The batch saves raw and clamped
   coordinates as well as metrics. It is not rerun with other settings;
   failures follow the registered failure policy.
4. The held-out result is reported under the registered success criterion,
   whatever it shows. The seen-val guard results above do not change that
   criterion.

With this confirmation A is also asked to acknowledge the four implementation
choices in `docs/b_edit_networks_20261127.md` on `yongyi/b-edit-extension`;
C acknowledged them on 2026-11-28.

- A confirmed item 1 on 2026-11-28 in the team chat, after the timeline update
  below and after C's coordinate comparison, and asked that message to serve
  as the record: the fixed-checkpoint coordinate re-export, its exact
  agreement with the archived metrics and C's pointwise comparison replace the
  missing training-time coordinates, and revision 4 stage 5 is recorded as
  passed. The limits stay: these are not coordinates saved at training time,
  `strict_original_coordinate_replay_admission` remains false, and agreement
  across hosts is within tolerance, not byte identity. A states that this
  confirms the replay evidence only; it is not a success claim for any model
  and does not release the held-out set. Items 2 and 3 are superseded as
  recorded in the timeline update; A did not confirm them as written.
- A acknowledged the four implementation choices on 2026-11-28 in the same
  message, after the revision-4 networks had been trained on AWS; this is a
  post-training acknowledgement, not a confirmation given before training. A
  accepts the fixed data seed 0 with one source plan shared by the editing
  seeds, GT perturbation over all points, the additional input channels listed
  in the note and network B's zero-initialized head, and the 10,000-update
  snapshot of a 20,000-update run as that budget's result, with its
  equivalence check kept.
- C confirmed all four items on 2026-11-28 in the team chat, after checking
  the text at `2384f4c`, and asked that message to serve as the record. C
  found the statistics and the registered hashes of the six checkpoints,
  lambda, metric code and comparator code consistent with the accepted
  evidence. C also takes ownership of the held-out evaluation: C writes and
  registers the evaluation code, rehearses it on synthetic data and seen val,
  runs the single held-out batch and then audits only its saved artifacts. The
  held-out set stays unread until A confirms and the execution registration
  is complete.

Timeline update (2026-11-28, after C's confirmation above). A chose option (c)
in the team chat: keep revision 4, develop one improved version on seen val
under a separate revision, and evaluate both in one held-out batch. Effects on
this entry:

- Item 1 (stage 5 passed for revision 4) remains proposed and awaits A's
  confirmation; revision 4 is still evaluated.
- Items 2 and 3 (stage-6 freeze and admission) are superseded pending
  revision 5 below, which records the final frozen identities and the
  admission for the joint batch. Item 4 is unchanged.
- C's confirmation above was given before this change and is kept as given.
- C accepted B's B02 rehearsal package (`9b28154`; release
  `b-b02-rehearsal-v1-20261128`) at `61f0e26` on
  `yunxiang/c-coordinate-compare-20261128`: 165 probability arrays bitwise
  equal to the frozen exports, 11 frozen numeric modules matched, 10 synthetic
  gate tests passed. C asked that message to serve as the record.
- As A requested, the B02 held-out probabilities are not generated and sealed
  early. They are generated only after every evaluated method is frozen, under
  the stage-6 registration of revision 5.

### 2026-11-28 — Revision 5: guard-aware editing network, joint held-out evaluation with revision 4 (confirmed)

Status: proposed by B; confirmed by A and C on 2026-11-28 (cited at the end of
this entry). No revision-5 training started before those confirmations.
A has read the new held-out objects to deduplicate them, run the frozen
preprocessing (including its pretrained SAM and DINOv2 models) and generate the
GT references. No model trained in this project (B02 or an editing network)
has run on them, no method has been scored on them and nothing has been tuned
with them; no B02 held-out probability exists. That stays so until the stage-6
release below.

Why. On seen val, revision 4 network B lowers balanced error relative to
comparator 4 while target error, completion deviation and local distortion
worsen (entry above). B's reading, an inference and not a tested claim: the
loss averages target and background MSE while the input mask is uncertain, so
its optimum moves uncertain points only partly and under-moves the target, and
a free per-point displacement has no rigidity prior. Revision 5 was designed
after these development results were seen; every report says so, and revision
4 results are reported in full, never replaced.

One change. Network B's training loss gains two guard terms. Everything else is
revision 4 network B: residual over comparator 4 with the frozen lambda
(100, 1); inputs and features; source plan with data seed 0; cross-fitted
repair inputs; train split only; batch 4; Adam with learning rate 3e-4;
20,000 updates; control clamping. Network A is not retrained. More updates,
another learning rate or a wider grid are not candidates.

Loss. Per training drag, with `x` the rest points, `h` their Y extent, `d` the
drag, `u` the predicted displacement divided by `|d|` after control clamping,
`u_ref` the teacher displacement divided by `|d|`, `T` the GT target points and
`y = x + |d| u`:

`L = ½ (MSE_T + MSE_bg) + α E + β K`, averaged over the batch.

- `MSE_T`, `MSE_bg`: revision 4's `balanced_loss`, the mean of `||u − u_ref||²`
  over `T` and over all other points; unchanged.
- `E`, the local-distortion guard as `c_metrics.evaluate_drag` computes it: the
  mean over the edges of `c_comparators.prepare_graph(x)` (the teacher's
  undirected 8-NN graph) whose two endpoints are outside `T` of
  `| ||y_i − y_j|| − ||x_i − x_j|| | / max(||x_i − x_j||, 1e-8 h)`; zero when
  that edge set is empty. For differentiation only, the new length is
  `sqrt(||y_i − y_j||² + (1e-8 h)²)`.
- `K`, the completion guard squared: `(c − 1)²` with
  `c = Σ_T u · u_ref / Σ_T u_ref · u_ref`, the metric's completion (invariant
  to the `|d|` normalization). Valid train targets have a nonzero reference by
  the label audit; a zero denominator stops training as a failure.
- Only train-split GT, teacher references and rest geometry enter the loss.
  No seen-val or held-out quantity does.

Budget. `α ∈ {0.5, 2} × β ∈ {0.5, 2}`: four settings, each one 20,000-update
run with editing seed 0, scored on seen val at 20,000 updates only; then
editing seeds 1 and 2 for the selected setting. Six training runs, plus the
zero-weight regression below, on the revision-4 instance type and environment.
No other setting, no rerun with changed settings and no extra search.

Guards. Every seen-val report of every setting gives all four registered
guards (target error, far-background displacement, absolute completion
deviation, local distortion), the primary balanced error, and the diagnostics
(signed completion, background error, post- and pre-clamp control error),
with the same aggregation as revision 4.

Selection on seen val, applied by `scripts/b_edit/stage.py` from the saved
`results.json` files and re-derived by C. Thresholds are the full-precision
archived values; comparisons are exact floating-point comparisons.

1. Screen with seed 0 (all 459 targets, repair seeds 0 to 2, 16 drags). A
   setting is eligible only if all five hold:
   - balanced error `< 0.2017023749151645` (comparator 4, C's `FREEZE.json`);
   - target error `<= 0.15354713622200514`;
   - far-background displacement `<= 0.1658289740698142`;
   - absolute completion deviation `<= 0.10131755882506958`;
   - local distortion `<= 0.04456476838910231`.
   The last four are revision 4 network B, editing seed 0, at its selected
   setting (`stage1/B_lr3e-4_seed0`, 20,000 updates, in release
   `a-edit-networks-aws-v1-20261128`): no guard may be worse than the method
   revision 5 is meant to improve.
2. Score each eligible setting by the sum of its differences from comparator 4
   in the three guards that revision 4 worsened: target error minus
   `0.09313829241200633`, completion deviation minus `0.0567080884063453`,
   local distortion minus `0.02742874385665292` (C's comparator-4 means,
   `d44c496`). Far-background displacement is a gate only, because comparator
   4 is far worse there and its difference would dominate the sum. The lowest
   score is selected.
3. Ties: scores within `1e-4` of the lowest are tied; among them the smaller α
   wins, then the smaller β. This always yields one setting.
4. If no setting is eligible, revision 5 stops: it is not trained further, not
   run on held-out data, and the joint batch evaluates revision 4 and the
   comparators only. The negative development result is reported.
5. Confirm with editing seeds 0 to 2. C applies the registered success
   criterion to the selected setting on seen val, with the paired object
   bootstrap of the revision-4 analysis (5,000 draws, PCG64 seed 0,
   within-category): balanced-error difference from comparator 4 with a 95%
   interval below zero, and no guard difference with an interval entirely on
   the worse side. If it holds, revision 5 is frozen; if not, revision 5 stops
   as in item 4. Because seen val also selects, these intervals are
   conditional and not held-out evidence.

Zero-weight regression. Before any revision-5 setting runs, on the AWS
instance: the revision-4 code at `1a64545` and the revision-5 code with
`α = β = 0` each train network B (learning rate 3e-4, editing seed 0) and
network A (learning rate 3e-4, editing seed 0) for 1,000 updates with the
revision-4 data, source plan and comparator-4 cache, then score seen val.
Required for each network: the 1,000-update checkpoint state dictionaries are
bitwise equal, the training traces are equal, and all 22,032 seen-val metric
rows are bitwise equal. Any difference stops revision 5 before its settings
run and is reported to B. Locally, B first runs the same comparison as a smoke
test (a few updates, three val objects). The regression covers the training
loop, data, features, loss path with zero weights and seen-val scoring; it
does not re-establish revision 4's 20,000-update results, which are already
archived and replayed.

Compute. One `c7a.8xlarge`: about 25 minutes for the regression, 45 to 60 for
the four screening runs in parallel, 40 to 60 for the two confirmation runs;
about three instance hours in all, on the revision-4 EBS volume. A sets the
cost ceiling; exceeding it stops the run as an incomplete batch.

Code. B extends `b_train` with the two terms (both weights default to zero,
which leaves the revision-4 path unchanged) and makes seen-val scoring save raw
and clamped coordinates. `scripts/b_edit/stage.py` gains the screen and
selection above and a runbook section for A. C then replays the three selected
checkpoints on seen val and compares saved coordinates and metrics, as in
stage 5.

Joint held-out batch, one only. It evaluates comparators 1 to 4, the six frozen
revision-4 checkpoints (networks A and B) and the three revision-5 network-B
checkpoints. Roles fixed now: revision 4 network B is the primary method of
revision 4 and revision 5 network B the primary method of revision 5; each is
judged against comparator 4 by the revision-4 success criterion and reported
whatever the result; the held-out result does not choose between them; the two
comparisons are stated as two, without multiplicity adjustment. Revision 4
network A stays secondary. If revision 5 stops, the batch holds revision 4 and
the comparators only.

Order after confirmation: training on AWS; B's check of the outputs; selection;
C's replay; stage-6 registration, first layer (code commits, every checkpoint,
PCA, A's inputs, references and list hashes, and the single batch-log path;
the first-layer run only generates the three frozen B02 seeds' probabilities,
computes no held-out IoU, shows no semantic result and informs no choice);
A's explicit release; B02 probabilities (B); comparator-4 cache (C);
second-layer registration of those derived inputs; the single batch (C); the
final audit (C). A failure is kept as an incomplete batch and never rerun
automatically.

Timeline, as targets rather than promises: confirmation on 2026-11-29;
training and selection on 2026-11-29 and 2026-11-30; replay on 2026-12-01;
the held-out batch after that. If the held-out audit is not complete by the
poster deadline, the poster shows the main study and the development results
only, with the held-out evaluation marked pending.

Owners. B: code, configurations, selection script, this entry. A: held-out
data and references, the AWS execution of B's runs unless the team records
otherwise, and the release of the first layer. C: replay, comparator-4 cache,
held-out evaluation code and execution, statistics and the final audit.

Implementation. B's execution code is `e03a93c` on `yongyi/b-edit-extension`
(guard terms, coordinate saving, the zero-weight regression gate and the
screening and summary gates, runbook section 10). It replaces `f9f8c6a` and
`1b3a367` after C's review `b6bfa73` (on `yunxiang/c-coordinate-compare-20261128`)
found that the earlier gates trusted run labels instead of the completed
artifacts; all nine of C's counterexamples are now rejected by tests. Compute
ceiling for this round: USD 6 of instance time, proposed by A.

- A accepted the implementation `e03a93c` on 2026-11-28 in a written review
  sent in the team chat: 88 of 89 tests passed locally with one skipped, the
  artifact checks passed on four archived revision-4 AWS runs with re-aggregated
  means equal to the saved ones, and the formal AWS regression is still
  required.
- A confirmed the protocol at `bed446e` on 2026-11-28 in the team chat, after
  the code review above, and asked that message to serve as the record: the
  fixed loss, candidate range, screen and stop rules, with no added search;
  the formal AWS regression must still pass. With A's and C's confirmations,
  and B's as author, revision 5 is confirmed and execution may start from a
  clean checkout of `e03a93c` with the formal regression first. The new
  held-out set stays closed until revision 5's selection, replay and both
  registration layers are complete and A releases it explicitly.
- C confirmed the protocol at `bed446e` and the code at `e03a93c` on 2026-11-28
  in the team chat, and asked that message to serve as the record; C's review
  is at `b80f717` on `yunxiang/c-coordinate-compare-20261128` (88 of 89 tests
  passed with one skipped, the nine counterexamples rejected, six archived AWS
  runs re-aggregated exactly). C's earlier review `b6bfa73` confirmed the
  protocol and withheld the code confirmation until these fixes.

### 2026-11-29 — Revision 5 execution: regression passed, screening stopped (confirmed development negative result)

Status: confirmed by A and C after B's artifact check, with confirmation
messages cited below. C's independent acceptance covers the saved artifacts,
metrics and registered STOP decision; screening coordinates were not
independently accepted. Nothing here opens the new held-out set.

Execution. A ran runbook section 10 on one `c7a.8xlarge` (instance
`i-04a98236122f8198b`, the revision-4 volume and environment) from a clean
checkout of `e03a93c`, under protocol `bed446e` and the confirmation record
`1b876b1`, with a USD 6 ceiling. Times in UTC on 2026-11-29: started 01:10:35;
the batch ended normally at 02:18:29; the automatic shutdown preceded the
transfer, so A restarted the same instance at 02:45:11 only to retrieve the
existing outputs, without rerunning anything, and the stop was confirmed at
02:49:08. The volume is retained. Release `a-edit-r5-aws-v1-20261128`, target
`e03a93c`; metadata archive SHA-256
`222b0126147ff987b606c1545c08eb367bdaee4b21380cf22efbd912792aa7db`. The
screening coordinates stay on the volume and are not in the archive.

Zero-weight regression: passed. For networks A and B, the revision-4 code
(`1a64545`) and the revision-5 code with zero weights each trained 1,000
updates; the checkpoint state dictionaries are byte identical (keys, dtypes,
shapes, bytes), the traces equal, and the `val_rows.json` files byte identical,
each with 22,032 conditions over 55 objects and 459 targets.

Screening (editing seed 0, seen val, 20,000 updates): all four settings
completed and validated, none is eligible, so the registered decision is
`stop`.

| (α, β) | Balanced error | Target error | Far-background motion | Completion deviation | Local distortion | Failed gates |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Gate | < 0.201702 | ≤ 0.153547 | ≤ 0.165829 | ≤ 0.101318 | ≤ 0.044565 | |
| (0.5, 0.5) | 0.173318 | 0.141634 | 0.167195 | 0.077299 | 0.028356 | far background |
| (0.5, 2) | 0.177442 | 0.136299 | 0.183458 | 0.071435 | 0.029927 | far background |
| (2, 0.5) | 0.203134 | 0.163198 | 0.229148 | 0.101338 | 0.020332 | all but local distortion |
| (2, 2) | 0.181052 | 0.141128 | 0.197605 | 0.073958 | 0.021484 | far background |

No seed-1 or seed-2 run, no other setting and no retry was made. Revision 5 is
not evaluated on held-out data.

B's check, at a clean local checkout of `e03a93c` with the returned archive:
every file matches `SHA256SUMS`; `r5_regression_report` rerun on the returned
regression runs gives `passed: true` with no problems and the same commit and
code hashes as the saved `regression.json`; all eight configs equal what
`r5configs` writes from the archived base, and no confirmation config or run
exists; each screening run passes the artifact checks (20,000 completed
updates in checkpoint, trace and results, native hashes, commit and code
hashes from the regression, the revision-4 source plan, full coverage); the
rows re-aggregated over the accepted population equal the saved means exactly;
the re-derived gates, scores and decision equal `r5_selection.json`.
Coordinate validation ran on AWS inside `r5select` (its decision is `stop`,
not `incomplete`); B did not repeat it, since the coordinates are not in the
archive.

B's reading, an observation on the selection set and not a basis for tuning:
both guard terms moved their targets (local distortion 0.020 to 0.030 in all
four settings against 0.0446 for revision 4 network B seed 0; completion
deviation 0.071 to 0.077 against 0.101 in the three settings other than
(2, 0.5)), while far-background motion rose with the weights, so the added
terms traded one guard for another. The closest setting, (0.5, 0.5),
misses the far-background gate by 0.0014 and meets the other four. All four
settings remain far below comparator 4 in far-background motion (0.309); the
gate compares with revision 4 network B, as registered. The gate is not
relaxed and no further setting is tried.

Consequences, as registered in revision 5. Revision 5 ends as a development
negative result and is reported in full, including that it was designed after
the revision-4 development results were seen. The single joint held-out batch
evaluates comparators 1 to 4 and the six frozen revision-4 checkpoints only
(networks A and B, the identities listed in item 2 of the revision-4 stage 4/5
entry), with revision 4 network B as the primary method, judged against
comparator 4 by the registered success criterion. The registration and release
sequence of revision 5 applies with revision 5 removed: first-layer
registration (code, the six checkpoints, PCA, A's inputs, references, list and
the batch-log path; the first-layer run only generates the three frozen B02
seeds' probabilities, computes no held-out IoU, shows no semantic result and
informs no choice), A's explicit release, B02 probabilities (B), comparator-4
cache (C), second-layer registration, the single batch (C) and the final audit
(C). B may now draft the first-layer registration for C1-C4 and the six
frozen revision-4 checkpoints, for A and C to review; drafting is not release.

EBS remains retained and must not be deleted yet. The unverified screening
coordinates are not a blocker for confirming STOP. Before deleting the whole
volume, A must inventory materials not yet backed up and the team must
explicitly decide whether to preserve the screening-coordinate evidence.
This record does not authorize volume deletion.

- A confirmed the execution record at `1927f01` in the subsequent team-chat
  message and asked that message to serve as the record. A confirmed the
  formal regression passed and the four candidates failed the complete
  registered screen: STOP, full reporting as a development negative result,
  no added search and no revision-5 held-out evaluation. A checked C's
  `d7d4c37` and accepted its stated scope: saved artifacts, metrics and STOP
  independently checked, screening coordinates not independently accepted;
  no broader claim. A permits drafting the first-layer registration for
  C1-C4 and the six frozen revision-4 checkpoints, for A/C review, but does
  not release the held-out set. A also requires the EBS retention/inventory
  and explicit coordinate-evidence preservation decision stated above.
  Guard trade-offs remain descriptive observations on the selection set.
- C confirmed on 2026-11-29 in the team chat that revision 5 stops under the
  registered rule, and asked that message to serve as the record. C's
  independent review is at `d7d4c37` on `yunxiang/c-coordinate-compare-20261128`:
  byte-identical tensors, equal loss traces and equal seen-val rows in the
  formal regression (metric difference 0); the 88,128 rows of the four
  settings re-aggregate exactly to the saved means; every setting fails the
  far-background gate, the closest (0.5, 0.5) by 0.00136645. The screening
  coordinates were not delivered, so C did not independently accept them.

### 2026-11-29 — Stage 6, first layer: registration of the B02 held-out probability run (proposed)

Status: proposed by B; for A's and C's review. It takes effect only when A and
C confirm it, and B runs nothing under it until A then releases it explicitly
in a separate message. This entry does not release the held-out set.

Evaluated methods of the joint batch, fixed by the two revision-5 records
above: comparators 1 to 4 and the six frozen revision-4 checkpoints, with
revision 4 network B the primary method. Revision 5 is not evaluated.

Scope of this first-layer run, and nothing else: generate the unthresholded
probabilities of the three frozen B02 click seeds on the 60 frozen held-out
objects. It computes no held-out IoU or any other score, shows no semantic or
visual result, applies no threshold and informs no choice of method, model,
setting or threshold. `gt_mask_instance.npy` is loaded only by the unchanged
`ObjectStore.object` shape checks and is never scored. The probabilities are
handed to C for the comparator-4 cache and the second layer; B does not open
them beyond the hashes and counts written by the script.

Bound identities.

- Code: `scripts/b_edit/b02_holdout_probabilities.py`, SHA-256
  `f835b0d46f85510caf34d3b237e8b36a8e2ef6bd04dec105e65541e79c322758`,
  unchanged from the rehearsed `9b28154` to `e03a93c`; it is run from a clean
  checkout of `e03a93c` on `yongyi/b-edit-extension`. The script itself stops
  unless the 11 frozen numeric modules match `freeze-2026-11-28` and
  `srepair/model/data.py` matches the B02 registration.
- Rehearsal: release `b-b02-rehearsal-v1-20261128` (3 seeds x 55 seen-val
  objects bitwise equal to the frozen exports), accepted by C at `61f0e26`.
- B02 checkpoints (`docs/seed_registry_b_models.json`, SHA-256
  `c3e4b5d8d85b534538b20647e1405660e7c116279f9bd605e0cfcc151e48d624` at
  `e03a93c`): seed 0
  `96531e6b7230dbae0eed40758ac98863f5fc0458e879e2a6ce995072cc50f287`
  (output threshold 0.4), seed 1
  `ad0dde2fe1381056ad6ff53ef76b7e5746fb02fa302ae65d1c58482c784c3d18` (0.3),
  seed 2 `b93eaecc9f04bda0b5e6eb08db5b65af48439599c08f644f1f6dd958fa54ac2d`
  (0.2); runs `outputs/click8000/runs/main_dino/seed{0,1,2}` of B's main
  checkout `selection-repair`.
- PCA `4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913`,
  DINO feature scale `10.693102285014964`, as registered.
- A's held-out release `a-edit-holdout60-v4-20261128` (target `404c03d`):
  `holdout60_inputs.tar.gz`
  `aa6493ae68dd48370284e758d31977b0d8ec33f838bdad1f281d12778b40f7ee`;
  `INPUT_FILES_SHA256.json`
  `f340ad8aa924c7fb37a481c592ad14737b991161ce3a206bb9fc7f20f9b547a7`;
  `holdout60_references.tar.gz`
  `9713addb5a72a5a7e7cccfc1db28fec35646e2efb1c62d5ce340e18f360e408b` and
  `REFERENCE_FILES_SHA256.json`
  `d2a1fa0af3a114dd7f6bd9ef844896a0e8ace58428dbbf08bc6ede6f6b21c7e4` (bound
  here, not read by this run); `SHA256SUMS`
  `4401e429feb01963f83fe2b0eac0601eb312eead0cbae1a989085f764c7e0dc5`.
- Frozen held-out list `frozen_holdout60.json`,
  `fad4e6ce5232a58fda63024fb15e0bfbef593d6338bac9b9f3b558e0421e8b4c`.
- Revision-4 checkpoints evaluated later by C (bound here, not read by this
  run): A seed 0 `3d100e909ecc72d2b68d26e535c92e0dbc622fa34a42e019773ed29366c79e90`,
  A seed 1 `3df9d42c8b139347e1e421b3d85734ab7e08b173a0e0866fec3d086e571203e4`,
  A seed 2 `ee2fc074428351efc795a12a5b223c74fbd08590dbb121ced3bf4a27417405e1`,
  B seed 0 `02b89b0de77398bc7665213ecb5918f4ae49f7e74367a4c51b26af427797e5f8`,
  B seed 1 `46e3412ff329dc0615a148ce6ad445857192272443b4457508303b301f075a02`,
  B seed 2 `353db6eb45e36a56d0d69690585f1f06a160aac1ec6411a83af63c80e0c7bdf7`
  (release `a-edit-networks-aws-v1-20261128`).
- Host and environment: B's Mac (macOS arm64), the frozen-study environment
  with Python 3.10, torch 2.5.1, numpy 1.26.4, four torch threads; the same
  host and environment as the frozen B02 runs and the accepted rehearsal.
- Batch log, the only one for this run:
  `selection-repair/outputs/b02_holdout_v1_batch.jsonl` in the project folder;
  output folder `selection-repair/outputs/b02_holdout_v1`. Neither exists
  before the run.

Procedure after A's release, each step logged:

1. Download only `holdout60_inputs.tar.gz`, `INPUT_FILES_SHA256.json` and
   `SHA256SUMS` from A's release into a new empty folder; check them against
   `SHA256SUMS` and the digests above; extract the inputs into a new empty
   folder. No reference archive is downloaded.
2. Pre-run record, written to
   `selection-repair/outputs/b02_holdout_v1_preflight.txt` before the run and
   shipped with the package: in the execution checkout, `git rev-parse HEAD`
   (must be `e03a93c` in full) and `git status --porcelain` (must be empty);
   host platform, Python, torch and numpy versions and the thread setting;
   and a check that the batch log and the output folder do not exist. The
   script records but does not refuse a dirty working tree, so this check is
   required, and any failed item stops the run before it starts.
3. From the clean `e03a93c` checkout run once:
   `PYTHONPATH=src OMP_NUM_THREADS=4 python scripts/b_edit/b02_holdout_probabilities.py holdout --runs <seed0> <seed1> <seed2> --objects <extracted>/edit_holdout_preprocess/objects --holdout-list <frozen_holdout60.json> --input-index <INPUT_FILES_SHA256.json> --batch-log <batch log> --out <output folder>`.
   Before reading any held-out file the script flushes the `started` line;
   it checks the list and index hashes, every file it will read against the
   index and every point file against the list, and ends with `finished` or
   `failed`.
4. Package the output folder (probabilities, `index.json`, `receipt.json`,
   `FILES_SHA256.json`) with the batch log and the pre-run record, publish it as a pre-release for C,
   and send the hashes. B records the receipt and batch-log hashes here.

Failure policy: a `failed` batch or any mismatch stops the run; the outputs and
log are kept as an incomplete batch, nothing is rerun automatically, and the
team records any next step before it happens.

Second layer, for C to register before the single editing batch: the B02
probability package, the comparator-4 cache on the held-out objects built with
the frozen lambda, C's evaluation code and its hashes, and the batch plan for
comparators 1 to 4 and the six revision-4 checkpoints.

- A confirmed this registration at `0edace2` on 2026-11-29 in the team chat,
  and asked that message to serve as the record: the registered code, model
  and input identities match the existing evidence, and the scope and failure
  policy stand. At A's request the pre-run record (step 2) was added after
  that confirmation, because the script records but does not refuse a dirty
  working tree. A's message is a confirmation of the registration, not a
  release; A releases the run separately after C's confirmation is recorded.
- C confirmed this registration at `0edace2` on 2026-11-29 in the team chat,
  and asked that message to serve as the record. C's review is at `141c8ec` on
  `yunxiang/c-coordinate-compare-20261128`: 25 checks passed, covering the
  script and frozen code, the rehearsal record, the B02 weights, PCA and
  thresholds, the five digests of A's release and the six revision-4
  checkpoints. C restated the boundaries: A's separate explicit release before
  B runs once from a clean `e03a93c`, unthresholded probabilities only with no
  scoring, display or choice, and failures kept without automatic rerun. C
  reviewed `0edace2`, before the pre-run record (step 2) was added at
  `cef45ea`. In the team-chat message acknowledging A's release, C directed B
  to complete the pre-run record per `cef45ea` before running and stated what
  C will check on delivery (run identity, batch log, three-seed coverage of
  the 60 objects, probability format and all hashes); B records that as C's
  acknowledgement of the `cef45ea` procedure.
- A released this first-layer run on 2026-11-29 in the team chat, for the
  registration at `cef45ea`, and asked that message to serve as the record: B
  completes and keeps the pre-run record, and only if every item holds runs
  once from a clean `e03a93c`, generating the unthresholded probabilities of
  the three frozen B02 seeds on the 60 held-out objects, with no scoring, no
  semantic display and no choice of model or setting; a failed check means no
  run, a failed run is kept without automatic rerun; the delivery is the
  probability package, pre-run record, batch log, receipt and hashes, for C.
  The release does not cover the comparator-4 cache or the editing
  evaluation, which wait for their own registration and release.

### 2026-11-29 — Stage 6, first layer: batch v1 failed at admission; revision 1 of the registration (proposed)

Status: the failure record is B's account of the kept batch. Revision 1 of the
first-layer registration is proposed by B, for A's and C's review; it takes
effect only when A and C confirm it, and B runs nothing under it until A then
releases it in a separate message. This entry does not release the held-out set
and does not authorize a rerun of batch v1.

Batch v1 (registration `cef45ea`, release recorded at `449ba18`). The pre-run
record was written at 03:50:26 UTC on 2026-11-29 and every item held (HEAD
`e03a93c` in full, clean tree, script `f835b0d4…`, Python 3.10.19, torch
2.5.1, numpy 1.26.4, four threads, no batch log or output folder, the three
B02 checkpoint hashes). The three downloaded files matched the registered
digests. The batch log records `started` at 03:51:18.300 and `failed` at
03:51:18.304: `978f51947b6e4978a32dfa5f25be40e1/points.npy differs from the
frozen list`. For that first object the script had hashed the seven input
files, which all matched A's input index (`gt_mask_instance.npy` was hashed as
bytes, not loaded); no array was loaded, no model ran, no output folder was
created and the other 59 objects were not touched. Kept as an incomplete batch:
`outputs/b02_holdout_v1_preflight.txt`
`545654eb1f4a0edbf6dc2cf3571f2cf3c8f1c6c38a41b76b7379a07b0d09322a`,
`outputs/b02_holdout_v1_batch.jsonl`
`144b3252c7e3a6ae9c8f898b594d9fe42dbfb181b51a9c2a8d533c81f6898702`,
`outputs/b02_holdout_v1_console.log`
`4ae1254e3c671d8e99d3464bc5bc24ad59845b41b6d5cf11c5483673aad28724`. That
batch log is never reused.

Cause. The frozen list's `points_sha256` is the SHA-256 of the
acquisition-stage float64 NPY file used for deduplication; the delivered
`points.npy` is the same ordered sample cast to float32, authenticated by the
input index. They are distinct file identities. B's gate compared them
directly, which was B's design error; the rehearsal could not reveal it because
its synthetic package derived the list from the delivered files. A's review had
also missed the cross-record mismatch. A then audited all 60 objects from point
geometry and existing identity records only (no GT, prompt, feature or
prediction arrays, no model): for every object the acquisition hash equals the
frozen-list field, the float32 cast has the delivered values and order, and
re-serializing it reproduces the delivered file hash, which equals the input
index; no resampling or reordering. Evidence: A's `mapping.json`, SHA-256
`cbcfebc29ef26e93869c096266400c9211b1e73c7c54525803c736760d3d022e`, and its
`README.txt` (SHA-256
`8e13347d6568d9b95c8b606f9d1249dff6c30c73be080817d89fffd7586112e6`), sent in
the team chat and published by A at `db45187` on
`xinyi0716/edit-teacher-pilot-20261127`
(`docs/evidence/holdout_point_hash_mapping_20261128/`); B checked that both
published files have these exact bytes. B checked the mapping against the frozen list and input index metadata
only: both bound hashes, 60 objects equal to the list, every per-object field
consistent, largest cast difference 1.49e-8.

Revision 1. The frozen list and the input package are unchanged. Changes to
the registration at `cef45ea`, everything else as there:

- Code: the gate binds the two identities separately instead of comparing
  them: the list's `points_sha256` must equal the mapping's acquisition hash,
  and the delivered `points.npy` must equal the input index, the mapping's
  delivered hash and its re-serialization hash; the mapping must have the
  registered hash, be bound to the list and the input index, cover exactly the
  60 objects with `all_passed`, and state float64 to float32, shape 2048 x 3
  and unchanged order. The receipt records the mapping hash and, per object,
  the acquisition identity as a separate field next to the delivered one.
  Execution commit `7d859d7` on `yongyi/b-edit-extension` (after C's
  documentation commit `aeab769`); script SHA-256
  `05707c8f1e74496df9a7ebbc39f913d04b8c440fe329eab16a8c08ca987a9a1e`; model,
  feature and inference code unchanged and still gated against
  `freeze-2026-11-28`. Ten synthetic gate tests (`tests/test_b02_holdout_gate.py`)
  pass the real situation and reject each weakened mapping or file; an
  end-to-end synthetic held-out package with distinct identities reproduces the
  frozen seen-val probabilities; 99 tests pass.
- Rehearsal v2 on a clean checkout of `7d859d7`: 3 seeds x 55 seen-val objects
  bitwise equal to the frozen exports, full coverage, probability hashes equal
  to rehearsal v1. Package `outputs/b02_holdout_rehearsal_v2.tar.gz`
  `f60320a579db176f536d521731aa4f055cd201e9f1656c873ee8ed5717e24ca1`, receipt
  `b7d0b4824e0450d9465709f7dc7cbf863875b24f10bd37a49481d199beb46326`, file
  index `5491a80a70e5809d3a312d3e63359ac78e9125734acb323131ae191aad8e4403`;
  for C's acceptance.
- Additional bound input: A's point-identity mapping (hash above), passed as
  `--point-mapping`.
- New batch log `selection-repair/outputs/b02_holdout_v2_batch.jsonl` and
  output folder `selection-repair/outputs/b02_holdout_v2`; the pre-run record
  is `selection-repair/outputs/b02_holdout_v2_preflight.txt` and requires HEAD
  `7d859d7` in full. None of them exists before the run. The already verified
  input download is reused after re-checking its hashes; nothing else is
  downloaded.
- Procedure, scope, failure policy and the second layer are as registered at
  `cef45ea`.

- A confirmed revision 1 at `083e457` on 2026-11-29 in the team chat, and asked
  that message to serve as the record: the binding of the two point-cloud
  identities agrees with A's published evidence, with `mapping.json` and
  `README.txt` as at `db45187`. This confirms the registration only and is not
  the separate release of batch v2. A restated: batch v1 stays kept; v2 uses
  the new log and output paths and only generates the unthresholded
  probabilities of the three frozen B02 seeds, with no scoring, display or
  choice; a failure is kept without automatic rerun; the comparator-4 cache and
  the editing evaluation need their own later registration.
- C confirmed revision 1 at `083e457` and accepted rehearsal v2 at `7d859d7` on
  2026-11-29; C's acceptance is at `f4aabf2` on
  `yunxiang/c-coordinate-compare-20261128`
  (`docs/results/c-b02-v2-acceptance-20261128/`): all 165 saved probability
  arrays equal C's frozen B02 exports bit for bit (maximum difference 0) and
  the accepted v1 rehearsal hashes; release digests, checksums and 169 indexed
  payload hashes pass; the receipt binds a clean `7d859d7` and script
  `05707c8f…`; the 11 guarded modules match the freeze; A's mapping
  (`cbcfebc2…`, at `db45187`) covers exactly the frozen list and binds the
  unchanged input index; 22 synthetic and independent gate tests pass,
  including a reproduction of the original v1 rejection. C reviewed the
  mapping metadata and A's verifier source without reading held-out arrays and
  did not repeat A's geometry cast audit. C's confirmation is not A's release.
- A released batch v2 on 2026-11-29 in the team chat, for the registration as
  recorded at `7d35aa8`, and asked that message to serve as the record: start
  from a clean `7d859d7` checkout, complete the pre-run record and the input
  hash checks first and stop if any check fails; use the registered mapping,
  the new log and the new output folder; run once; only the unthresholded
  probabilities of the three frozen B02 seeds, with no scoring, display or
  choice; a failure is kept without automatic rerun and batch v1 stays
  untouched; deliver the package to C for acceptance. The release does not
  cover the comparator-4 cache or the editing evaluation.

### 2026-11-29 — Stage 6, first layer: batch v2 failed before inference; revision 2 of the registration (proposed)

Status: the failure record is B's account of the kept batch. Revision 2 is
proposed by B, for A's and C's review; it takes effect only when A and C
confirm it, and B runs nothing under it until A releases batch v3 in a separate
message. Batches v1 and v2 stay kept and are not rerun.

Batch v2 (revision 1, release recorded at `12bff60`). The pre-run record
(04:22:20 UTC) held in every item: HEAD `7d859d7` in full, clean tree, script
`05707c8f…`, the registered environment, no v2 log or output folder, the v1 log
unchanged. The input recheck passed: the three downloaded files, all 2,760
extracted input files against the index, the frozen list and the mapping taken
from `db45187`. The batch log records `started` at 04:22:55.906 and `failed` at
04:22:56.005: `Prompt version mismatch for 978f51947b6e4978a32dfa5f25be40e1;
expected v2`. The revised point-identity gate had passed for all 60 objects;
the failure came next, when B's `AdmittedStore` copied the frozen
`ObjectStore` check `meta.json prompt_version == "v2"`, while the held-out
`meta.json` has no `prompt_version` field and names its input protocol as
`input_protocol_version: "post_freeze_click_v2_cpu"`. Read so far: the hashes
of the input files of the 60 objects, their `meta.json` metadata and the B02
checkpoints; no point, mask, prompt or feature array was loaded and no forward
pass ran; the output folder `outputs/b02_holdout_v2` was created and is empty.
Kept: `outputs/b02_holdout_v2_preflight.txt`
`8a57a07ded3f0ce6189d4e9f729b2a34967e271e317e0ff8d42c5c27499563b8`,
`outputs/b02_holdout_v2_input_check.txt`
`5e6b261cbb0cb167660337761b6b43281c68f9e12e27525155e12d44c0d3ff2b`,
`outputs/b02_holdout_v2_batch.jsonl`
`eeae44b4174f2d21ceb10e4e7e4fd6c3c3d3339af7fc8f0b158b374025b19c6d`,
`outputs/b02_holdout_v2_console.log`
`914ed527e58f72b6beccf2d673b18abf1ed20a66dab5c9a8f5a2de85327dd6e8`. That log is
never reused.

Cause: B's design gap. A's release notes state that the package is not the
original all-protocol training schema, but B's rehearsals and synthetic tests
used seen-val metadata and did not compare the fields the later steps rely on
with the held-out schema.

A's statements (team chat, 2026-11-29). `post_freeze_click_v2_cpu` is the
held-out CPU click-v2 input pipeline, keeping SAM ViT-H, click coordinates,
probability lifting and visibility-count normalization, and is compatible in
meaning with B02's click-v2 inputs; it is not claimed bitwise equal to the
original GPU pipeline, nor equivalent for the text protocol. None of the 60
`meta.json` files has `prompt_version`; the check is to be adapted explicitly
in the wrapper, without changing the data or the frozen reader. A checked the
structure of all 60 objects (array shapes, finite values, binary
requirements, probability ranges, click visibility within feature
visibility, zero prompts and zero DINO features where invisible), all
passing, without running a model or computing a semantic metric. These are
exactly the input checks of the frozen `ObjectStore.object`; beyond them the
later steps use only the `object_id`, `category`, `split`, `seen` and
`instance_targets` fields, which the held-out metadata carries. A published
the structure check and protocol statement at `7c6628e` on
`xinyi0716/edit-teacher-pilot-20261127`
(`docs/evidence/holdout_input_contract_20261129/`: `README.txt`
`cde09b9bc774a302769c2df5a44bd1549fe78e1f2ba57e188623b4025141616c`,
`array_checks.json`
`975caa0c557d632b2a1bcabab357bcba009fc72a69cc33d401c2b1b38d952541`); its GT
arrays were loaded only for shape, finiteness and binary checks. B checked the
record against the frozen list and the input index, metadata only: 60 objects
equal to the list, `all_passed`, no errors, every object with
`input_protocol_version` `post_freeze_click_v2_cpu` and no `prompt_version`,
and all six inspected array hashes per object equal to the input index.

Revision 2. Changes to revision 1, everything else as there:

- Code: on held-out rows only, the wrapper requires `input_protocol_version`
  exactly `post_freeze_click_v2_cpu`, no `prompt_version` field and a click
  `v2` model; seen val keeps the `prompt_version == "v2"` check. The receipt
  records the adaptation (field, accepted value, compatible prompt version,
  scope). The frozen reader and the data are unchanged. Execution commit
  `22dba7d` on `yongyi/b-edit-extension`; script SHA-256
  `fb0462f1db01da84990313ecc64331792f07f1d9305252d9f4a28086fbe9c4b9`. Five
  protocol tests (accept the registered value; reject a wrong or missing
  value, a held-out `prompt_version` and a non-v2 model; seen val unchanged),
  15 gate tests in all; an end-to-end synthetic held-out package with the
  held-out `meta.json` key set and distinct point identities reproduces the
  frozen seen-val probabilities and records the adaptation; 104 tests pass.
- Rehearsal v3 on a clean checkout of `22dba7d`: 3 seeds x 55 seen-val
  objects bitwise equal to the frozen exports, probability hashes equal to
  rehearsals v1 and v2. Package `outputs/b02_holdout_rehearsal_v3.tar.gz`
  `863b6446d977388bed74bdb16c5d5e803798f010b31315179c60ed1613b576cd`, receipt
  `eebffdc5ebe6b271e0c4dbe5239fa1e4f0e5d8defca6f5c1c301ef4e4a61ef97`, file
  index `3f0b568a70769853b6898e7847202081154fd6457b7a9a35b2b4e2f00cf07cf0`;
  for C's acceptance.
- New paths: batch log `selection-repair/outputs/b02_holdout_v3_batch.jsonl`,
  output folder `selection-repair/outputs/b02_holdout_v3`, pre-run record
  `selection-repair/outputs/b02_holdout_v3_preflight.txt` (HEAD `22dba7d` in
  full) and input check `selection-repair/outputs/b02_holdout_v3_input_check.txt`;
  none exists before the run. The verified downloads and the mapping from
  `db45187` are reused after their hashes are rechecked.

- A confirmed revision 2 at `9b50723` on 2026-11-29 in the team chat, and asked
  that message to serve as the record, after checking code `22dba7d`: the
  version adaptation is limited to held-out click v2, the seen-val check is
  kept, the frozen reader and the data are unchanged, the script hash matches
  and the 15 gate tests pass locally. A's structure check and protocol
  statement are at `7c6628e`. This confirms the registration only; A releases
  batch v3 separately after C's acceptance and confirmation are recorded in
  the repository. Batches v1 and v2 stay kept.
- C confirmed revision 2 at `9b50723` and accepted rehearsal v3 at `22dba7d` on
  2026-11-29; C's acceptance is at `09ab6f0` on
  `yunxiang/c-coordinate-compare-20261128`
  (`docs/results/c-b02-v3-acceptance-20261128/`): all 165 saved arrays equal
  C's frozen B02 exports bit for bit (maximum difference 0) and both earlier
  accepted rehearsals; release digests, checksums and 169 payload hashes pass;
  the receipt binds a clean `22dba7d` and script `fb0462f1…`; the 11 guarded
  modules match the freeze, and only the wrapper and its gate tests changed
  from revision 1; 28 targeted tests pass, including one that passes
  synthetic held-out inputs through the unchanged `ObjectStore.object` and
  `features` path and obtains features byte-identical to those under the
  seen-val schema (synthetic arrays, no model forward); A's input contract at
  `7c6628e` is bound and checked. C's confirmation is not A's release.
- A released batch v3 on 2026-11-29 in the team chat, for revision 2, and asked
  that message to serve as the record: run from a clean `22dba7d`; complete
  the pre-run record and the input and mapping hash checks first and stop if
  any fails; use the new v3 log and output paths and run once, generating the
  unthresholded probabilities of the three frozen B02 seeds, with no scoring,
  display or choice; a failure is kept without automatic rerun, and the v1 and
  v2 batches stay untouched; deliver the package to C for acceptance. The
  release does not cover the comparator-4 cache or the editing evaluation.

Batch v3 (revision 2, release recorded at `5084fdd`): completed. The pre-run
record (04:49:39 UTC on 2026-11-29) held in every item (HEAD `22dba7d` in full,
clean tree, script `fb0462f1…`, the registered environment, no v3 log or
output folder, the v1 and v2 records unchanged and the v2 output folder still
empty, the three B02 checkpoint hashes), and the input recheck passed (the
three downloaded files, all 2,760 extracted input files against the index, the
frozen list and the mapping from `db45187`). The batch log records `started`
at 04:50:12.291 and `finished` at 04:50:27.286, with the receipt and file-index
hashes. Each of the three seeds covers the 60 objects and 498 targets, every
file read matches the input index, and the output thresholds 0.4, 0.3 and 0.2
are recorded but not applied; the receipt records the mapping, the 60 pairs of
acquisition and delivered point identities and the input-protocol adaptation,
`scored: false` and `thresholds_applied: false`. B checked only the hashes and
counts the script wrote (184 indexed files, 60 probability files and 498 rows
per seed) and did not open the probabilities. Delivery for C, in
`outputs/b02_holdout_v3_package/`: `b02_holdout_v3_probabilities.tar.gz`
`48e44edf5d7e7bc63aae33d2ddf01f3457326d91a4aee03411cd558fdeb525ea`,
`receipt.json` `b48fab2d60513a89a3c2db46ca4e287096b3a076633ccab6f80c50cb91c6dc41`,
`FILES_SHA256.json` `3c17ee7f69ee57a784a75911abfcabac58cdd2fe9fd8e9eda31b968a382e5b44`,
batch log `6c0503b0ae2ba602f75c90d17cee9eb18ee478b8c275fddf4171494d92a3c404`,
pre-run record `9255e4cbb069b17d574fdc7a1d7c6e31aae9f6e38e6efa9d421ba5528ed3ed99`,
input check `18d3d5e15354f8af7d8488219bc7b03c8168b35c148cdc81d912413fefcc0e3d`,
console log `c11aca904111706439574f2af72a8abfbdad38199215d682cf14ba23b8d6d4a9`;
`SHA256SUMS` `8b427b194ea46d0c9c6023b38a4519c234c7046ae22d6691fb4871c9df3fef2b`.
C accepted this delivery on 2026-11-29 at `37113e2` on
`yunxiang/c-coordinate-compare-20261128`
(`docs/results/c-b02-holdout-v3-acceptance-20261129/`): all 8 release digests,
7 external checksum entries and 184 indexed payload hashes pass; exactly 180
float32 arrays cover the 60 frozen objects and 498 target rows per seed, and
their 3,059,712 probabilities are finite and in [0, 1]; targets, categories
and order match the delivered `meta.json` files, and point order is bound
through the authenticated point identities; the batch log is exactly
`started` then `finished`, binds a clean `22dba7d`, script `fb0462f1…`, the
frozen modules, checkpoints, PCA, scale and thresholds, with the pre-run
record before `started`; no threshold was applied. C hashed the 2,760 input
files and decoded only metadata JSON and the delivered probabilities (for
format checks only, no quality score, display or selection). C states that
it accepts the supplied evidence chain and did not inspect B's host. The
acceptance does not release the comparator-4 cache or the editing
evaluation, which wait for the second layer's registration and release.
C's real-click reader is frozen at tag `c-real-click-reader-v1-20261129`
(`699dee3`) after a complete seen-val rehearsal.

### 2026-11-29 — Stage 6, second layer, part 1: comparator-4 cache generation on the held-out objects (confirmed and separately released for C4 only)

Status: confirmed by A and C after B's review at `b228ed9`; A has now
separately released this C4-only batch. Proposed by C at `cb07676` on
`yunxiang/c-coordinate-compare-20261128`, with the historical proposal preserved.
The confirmed executable plan is `docs/plans/c4-cache-generation-20261129/C4_GENERATION_CONFIRMED.json`
at C's confirmation commit `10e69b53762228510b26a740b996ca529dab673d`.
Only status and A/C confirmation fields changed; numerical, code, input,
environment and batch-path bindings remain as reviewed. The operational release is recorded in `C4_GENERATION_RELEASED.json` at
`5435982305aa4d19cd2a1c37a7df0fd2fb7b3ac4`, changing only status and the
release provenance. Preflight still precedes any batch execution. This confirms only the
C4 generation registration. The final editing evaluation is registered and
released separately after cache acceptance.

Registered content (C's plan). Execution commit `87b90df`
(`src/srepair/edit/c_fixed_cache.py`, SHA-256
`25ba0e745700f027807df0c6a1f66cdc08b3739c4b1d4034f42cf66c8df63a10`), from a
clean checkout; lambda (100, 1) from `FREEZE.json` `e66e32f2…`, 20 iterations,
the 8-NN graph and the unchanged `prepare_soft_arap` energy; the 60 frozen
objects, the 496 shared-valid targets, B02 seeds 0 to 2 and 16 drags: 23,808
conditions and 1,488 float64 `positions[16, 2048, 3]` files, with continuous
probabilities and no threshold; inputs are the delivered float32 points
promoted to float64, the accepted B02 v3 probabilities (`48e44edf…`, receipt
`b48fab2d…`, manifest `3c17ee7f…`) and only `drags` and `control_indices` from
the reference files; teacher positions are not loaded, nothing is scored, and
no model runs; C's host, Python 3.12.14, numpy 1.26.4, scipy 1.15.3, torch
2.5.1, six workers with one thread each and a passing shared-memory probe;
new output, batch-log and preflight paths (`outputs/c4_holdout60_v1*` on C's
host); failures kept without resume or retry.

B's review, 2026-11-29 (code and metadata only; no held-out array read):

- Source. The five bound source hashes equal the files at `87b90df`; the
  shared solver files (`c_comparators.py` `9042b743…`,
  `_frozen_drag_solver.py` `a6aff088…`, `edit/__init__.py` `1cc9b3b4…`) are
  identical to B's `22dba7d`; relative to the reader freeze `699dee3` only the
  generator and its test were added.
- Computation. The generator calls `prepare_soft_arap(prepare_graph(points),
  probabilities, controls, 100, 1)` and `context.solve(drag).positions` for each
  drag, the same solver path and `positions` serialization as B's revision-4
  `b_soft` precompute that network B was trained and scored with; it asserts
  20 iterations and 8 neighbours, finite float64 output and exact hard
  controls.
- Read scope. Reference files are opened as NPZ and only the `drags` and
  `control_indices` members are read; the whole file is hashed but the
  `positions` member is never accessed. The generator reads no GT, raw prompt,
  DINO feature, PCA or checkpoint. Admission checks every consumed file against
  its index before any solve, the 60 objects, the held-out protocol fields, both
  point identities, the probability row order and the 496 constraint sets.
- Population. `common_valid_population.json` (`c185d32b…`) has 60 objects and
  496 targets, all within the 498 B02 rows; the two excluded targets are
  target 6 of `86c8933e…` and target 15 of `3363c3f9…`, A's two invalid
  targets, excluded for every method.
- Seen-val rehearsal. With the unchanged generator on C's registered host and
  environment, all 55 objects, 459 valid targets, three seeds and 22,032 drag
  conditions: **1,377 of 1,377 cache files are byte-identical to C's previously
  reconstructed and accepted seen-val cache**, maximum drag-normalized
  difference 0. This is not a byte reproduction of the original AWS cache,
  whose bodies were not kept. The first launch failed in the harness before any
  cache file was written and is kept.
- Gates. The plan is rejected if lambda, iterations, seeds, teacher access or
  scoring change, and the unconfirmed proposal is refused before any input is
  read or any path is created. The run requires the exact clean commit, the
  registered environment, new paths, a preflight before `started` and
  `started` before admission.
- Conclusion: B finds the registration consistent with revision 4 and the
  accepted first layer and has no objection. Network B's held-out residual
  input will be this cache, computed on C's host rather than the AWS host of
  training; the seen-val replay already showed metric agreement within
  `1e-5` across that host difference.

- A confirmed `cb07676` on 2026-11-29 in the team message and accepted B's
  review at `b228ed9`: execution remains `87b90df`, 60 objects, 496 valid
  targets, three repair seeds and 1,488 files; the two invalid targets are
  excluded identically for all methods. The rehearsal reference is C's
  accepted reconstructed cache, not the unavailable AWS cache bodies.
  A stated that a separate release would follow C confirmation and the
  confirmed record; this message is not that operational release.
- C explicitly confirmed `cb07676` and the B-reviewed text at `b228ed9` on
  2026-11-29. Confirmation source: C's team message and commit
  `10e69b53762228510b26a740b996ca529dab673d` on
  `yunxiang/c-coordinate-compare-20261128`. All computation/input/source/path
  bindings were checked unchanged, and the metadata checker still reports
  execution not authorized. C4 generation has not started; final editing
  evaluation remains unreleased.

- A separately released C4 generation in the 2026-11-29 team message,
  explicitly binding `10e69b5`'s `C4_GENERATION_CONFIRMED.json`, confirmation
  record `82cb1f0` and execution code `87b90df`. C may execute one batch after
  passing preflight: 60 objects, 496 valid targets, three seeds and 1,488
  caches, with the registered new paths and external batch log. Checks that
  fail prevent startup; execution failures preserve incomplete output without
  automatic rerun. This releases cache generation only, with no scoring or
  tuning; final editing evaluation remains unreleased. C will report a
  runtime estimate based on actual observed generation progress.

C4 cache batch v1: completed. The batch log records `started` at 06:35:47
UTC on 2026-11-29, after A's release was recorded (`4e05094`, `5435982`), and
`finished` at 06:47:46, binding the clean `87b90df`, the released plan
(`344a6938…`, differing from the confirmed plan only in status and the release
field) and the preflight. Release `c4-cache-holdout-v1-20261129` (target
`87b90df`): cache archive `c4_holdout60_v1.tar.gz`
`32f0577c0ddd63c99317092eeea96518e27cb461a41498c86f421211d6e5a896`, receipt
`e5e55469d555d6f0c63c33b27857c951670a46ee805278d8208502c1fd2b2acf`, file
manifest `0ee3083bc988a6cf607ba7968f2dc4d1ae165ecbd8865ca861dc387a2739c368`,
`soft_meta.json`
`6d978e164c802d65a1a302f87854c68967d128cc140187a6419089affae75e77`. C's
intake and release evidence are at `8cbd391` on
`yunxiang/c-coordinate-compare-20261128`
(`docs/results/c4-holdout60-v1-20261129/`): 1,488 position files with finite
shapes and exact hard controls, 1,551 manifest hashes, no quality metric.

B's acceptance, 2026-11-29, from the committed evidence and the release
metadata (the cache bodies were not downloaded or opened): the batch log is
exactly `started` then `finished` and binds the execution commit, the released
plan, the preflight, the receipt and the manifest; the preflight records a
clean tree, a passing shared-memory probe, absent paths and the registered
environment; the receipt records 60 objects, 496 targets, three seeds, 16
drags, 23,808 conditions and 1,488 files, lambda (100, 1), 20 iterations, no
teacher positions, no scoring and no model, with the released source hashes;
`soft_meta.json` carries the frozen lambda, freeze hash, 20 iterations, data
seed 0 and the held-out split, and its 1,488 file hashes equal the receipt and
the manifest; the cache files are exactly the registered population of 496
targets times three seeds; the GitHub digests of all 12 hashed assets equal
`SHA256SUMS`, and the receipt, manifest, `soft_meta.json`, preflight and
released plan assets equal C's committed copies. B accepts the cache. It is
the comparator-4 input for scoring and network B's residual input in the final
editing evaluation, which still needs its own registration, A's and C's
confirmation and A's separate release.

- A's acceptance of the cache: pending.

### 2026-11-29 — Stage 6, second layer, part 2: final revision-4 editing evaluation on the held-out objects (proposed by C, reviewed by B)

Status: proposed by C at `0dd7def` on `yunxiang/c-coordinate-compare-20261128`
(`docs/plans/final-edit-evaluation-20261129/`, executable plan
`FINAL_EVALUATION_PROPOSED.json`, decision text `DECISION_PROPOSED.md`), with
C's confirmation of the proposed scope and implementation; reviewed by B
below. It takes effect when A confirms it, and C runs nothing under it until A
releases it in a separate message citing the commit. The batch is once only.

Registered content (C's plan). Methods: comparators 1 to 4 and the six frozen
revision-4 checkpoints (networks A and B, editing seeds 0 to 2); no revision-5
setting, original-test rerun, training, threshold choice, PCA fit or lambda
search. Population: the 60 objects and 496 shared-valid targets of the C4
registration, 16 drags; repair seeds 0 to 2 with thresholds 0.4, 0.3 and 0.2,
the raw prompt at 0.1 for comparator 2, evaluated once per target and drag;
222,208 records (C1 23,808, C2 7,936, C3 23,808, C4 23,808, A 71,424, B
71,424). Comparator 4 is read verbatim from the accepted 1,488 cache files and
the same files give network B its residual input; no C4 solve. GT masks and
teacher positions are used for scoring only. A and B raw and clamped float64
coordinates are saved during their single forward; C1 to C3 expose clamped
coordinates only. Analysis: drags, targets, repair seeds, editing seeds,
objects within category, equal categories; 5,000 paired category-stratified
object bootstrap draws, PCG64 seed 0, percentile 95% intervals with linear
quantiles; primary B minus C4, secondary A minus C4, A minus B and C1 to C3
descriptive; success requires the balanced-error interval wholly below zero
and no guard interval (target error, far-background displacement, absolute
completion deviation, local distortion) wholly above zero; no non-inferiority
claim, no multiplicity correction for the single primary comparison, no
method-specific exclusion. Execution commit `b53f646`, clean checkout; C's
host, Python 3.12.14, numpy 1.26.4, scipy 1.15.3, torch 2.5.1, six workers,
geometry torch threads 1 and network torch threads 2, numerical thread
variables 1, shared-memory probe; new output, batch-log and preflight paths;
preflight failure means no start, an execution failure is kept without retry,
resume, exclusion or setting change. Stage 7 verification
(`scripts/c_edit/audit_final_saved.py`) and statistics
(`c_final_statistics`) read saved outputs only.

B's review, 2026-11-29 (code, plan and committed evidence only; no held-out
array read):

- Scope and roles agree with revision 4 and the revision-5 stop: comparators 1
  to 4 and the six checkpoints `3d100e90…`, `3df9d42c…`, `ee2fc074…`,
  `02b89b0d…`, `46e3412f…`, `353db6eb…`, which the caller also hard-codes;
  revision 4 network B primary and network A secondary; the success rule is the
  registered one.
- Code identity. All 43 bound source hashes equal the files at `b53f646`; the
  network, data and training modules (`b_networks.py` `7ab0dce8…`,
  `b_data.py` `10bb6c11…`, `b_train.py` `024281c0…`) and the metric code
  (`c_metrics.py` `6cfc5295…`) are the revision-4 training versions at
  `1a64545`, and the PCA is `4cb6a3d6…` with scale 10.693102285014964.
- Computation, read from `c_final_evaluation.py`: thresholds and the raw
  prompt as registered; comparator 4 hash-checked per file and its controls
  verified before scoring; networks A and B use 75- and 78-column features
  that must equal the native `EditObjects.features` bit for bit, with B's
  residual taken from the same cache; the raw prediction is
  `points + u · |d|` and the controls are clamped exactly as in revision 4;
  every case's batched metrics are checked against C's `evaluate_drag` within
  `1e-12`; GT enters only the metric context and `evaluate_drag`; per-object
  coverage is enforced.
- Seen-val rehearsal of the unchanged caller: 205,632 records over 55 objects
  (C1 22,032, C2 7,344, C3 22,032, C4 22,032, A and B 66,096 each), every
  coordinate equal to C's earlier replay and rehearsal outputs (difference 0)
  and every metric within `1e-12` of them (largest about `4.2e-14`, in
  comparator 4). Its statistics reproduce C's accepted seen-val analysis:
  B minus C4 balanced error −0.0237715 with interval [−0.0346957, −0.0123250],
  within about `3e-10` of the values computed from the AWS rows, and the same
  three guard worsenings, so registered success is false on seen val, as
  already recorded.
- Conclusion: B finds the registration consistent with revision 4, the
  revision-5 record and the accepted first layer and C4 cache, and has no
  objection. Network forwards use two torch threads on C's host rather than
  the four threads on the AWS training host; the rehearsal on the same host
  fixes that configuration.

- A: the confirmation and release reached C as a user-conveyed message
  ("a已放行") and were recorded at `4a7b21b` before the batch; after the batch
  A confirmed in the team chat that this release was A's own decision, for
  the registration at `0dd7def` and B's review at `b13cb2f`. A's later message
  states the provenance of the existing authorization; it does not change the
  release time and authorizes no rerun.
- C: confirmed the proposed scope and implementation at `0dd7def` (C's plan
  and decision text).

### 2026-11-29 — Revision 4 held-out result: the registered success criterion is not met (confirmed)

Status: B's record of C's completed once-only batch and stage-7 audit,
confirmed by A and C on 2026-11-29 (cited at the end of this entry). This
closes the post-freeze drag-editing extension. Release and report: C's results at `8a2cfb0` on
`yunxiang/c-coordinate-compare-20261128`
(`docs/results/c-final-edit-holdout60-v1-20261129/`), delivery release
`c-final-edit-holdout-v1-20261129`.

Authorization as recorded. C's released plan (`FINAL_EVALUATION_RELEASED.json`
at `4a7b21b`, SHA-256
`555e4b946b2f0556ee6492f87be447bfc51cf9752a199f44690db1a717a73ea8`) differs
from the B-reviewed proposal at `0dd7def` only in the status, confirmation,
B-review and release fields. It records A's confirmation and release as a
message conveyed to C by the user ("a已放行"), committed at 07:50:40 UTC, after
B's review at `b13cb2f` and 16 seconds before the batch started. Unlike the
earlier stages, no message from A citing the registration commit was quoted;
A's direct confirmation of this record is requested below.

Execution. The batch log records `started` at 07:50:56 UTC and `finished` at
08:18:13 on 2026-11-29, bound to the released plan and the preflight (clean
`b53f646`, the registered environment, a passing shared-memory probe, absent
paths). Once only; no retry. 60 objects, 496 targets, 222,208 records (C1
23,808, C2 7,936, C3 23,808, C4 23,808, A 71,424, B 71,424); C4 reused without
a solve; A and B raw and clamped coordinates saved during the single forward.
Stage 7 (saved outputs only, no model or solver call): 1,081 output hashes
verified, 13,888 coordinate groups, clamped-control maximum error 0.

Category-macro means (lower is better):

| Method | Balanced error | Target error | Far-background motion | Completion deviation | Local distortion |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 | 0.326462 | 0.402108 | 0.105553 | 0.254174 | 0.046089 |
| C2 | 0.298817 | 0.267221 | 0.277299 | 0.177595 | 0.013896 |
| C3 | 0.216367 | 0.219363 | 0.162053 | 0.149101 | 0.015378 |
| C4 | 0.219612 | 0.128101 | 0.292384 | 0.083925 | 0.029805 |
| A (secondary) | 0.188699 | 0.166177 | 0.156710 | 0.104138 | 0.045084 |
| B (primary) | 0.187523 | 0.162391 | 0.163709 | 0.104675 | 0.046671 |

B minus C4, paired 95% intervals (5,000 within-category object draws, PCG64
seed 0): balanced error −0.0321 [−0.0432, −0.0213]; target error +0.0343
[+0.0172, +0.0519]; far-background motion −0.1287 [−0.1532, −0.1059];
completion deviation +0.0207 [+0.0059, +0.0357]; local distortion +0.0169
[+0.0138, +0.0198]. A minus C4 shows the same pattern (balanced error −0.0309
[−0.0429, −0.0189]; the same three guards worse). A minus B is descriptive
(balanced error +0.0012 [−0.0027, +0.0051]).

Registered decision: **not met** for network B (primary) and for network A
(secondary). The balanced-error interval is wholly below zero, but target
error, completion deviation and local distortion each have an interval wholly
on the worse side. B re-applied the registered rule to the stored intervals
and obtained the same decisions. The held-out result reproduces the
development-set trade-off: the networks lower balanced error mainly by moving
the background less, while following the target and preserving local shape
less well than comparator 4. Descriptively, comparator 3 has balanced error
0.2164, close to comparator 4, and lower local distortion than either
network; beating comparator 4 is not reported as beating every geometric
method. No non-inferiority, speedup or unseen-category claim is made. The
claim covers new objects of the six seen categories only, with drags and
controls from the frozen reference protocol. Revision 5 is reported as a
development negative result. The original 155-object test was not rerun.

- A confirmed on 2026-11-29 in the team chat, and asked that message to serve
  as the record, that the release conveyed as "a已放行" was A's own decision
  for `0dd7def` and `b13cb2f` (a statement of provenance made after the batch,
  which neither moves the release time nor authorizes a rerun), and confirmed
  this record at `76fd495`: neither network meets the registered success
  criterion, and the primary-metric improvement and the guard trade-off are
  reported in full. A also stated that the criterion is not changed and that
  nothing is tuned further on the held-out result.
- C confirmed this record and the stated provenance of A's release at
  `490f543` on 2026-11-29; C's confirmation is at `c94eaee` on
  `yunxiang/c-coordinate-compare-20261128`
  (`docs/results/c-final-edit-holdout60-v1-20261129/C_FINAL_CONFIRMATION_490f543.json`).
  C's report is at `8a2cfb0`.



### 2026-12-08 — Segment-vote supplementary test registration (proposed)

Status: **proposed, not released**. This entry registers the team's request for
a new baseline test, not a repeat of the original selection experiment. The
coordination message explicitly requested registration first; it is not the
specific batch release. B/A confirmations and A's separate release are pending.

B published `yongyi/segment-vote-baseline` at `6e4a675ae9b4f97ea03d1c1c43348d5e96e1739d`.
C independently reproduced all saved seen-val overall/category means and piece
counts on the explicit 55 objects, with no search or calibration. The geometric
and oracle vote thresholds are text/click 0.5/0.3 and 0.6/0.4. Geometric k=16,
minimum piece size=8, normal-angle=10 degrees, curvature=0.1 are unchanged.
Both selected geometric values are grid boundaries; no grid is expanded.

The concrete machine-readable proposal, code/input hashes, AWS commands, unique
paths, saved references and failure rules are in
[the registration](plans/segment-vote-test-20261208/README.md) and
[REGISTRATION.json](plans/segment-vote-test-20261208/REGISTRATION.json).
The added controlled adapter reuses B's numerical segmentation/vote code,
requires fixed settings, input/source identities, separate release and an AWS
full-val rehearsal proof, and writes one fsynced started/finished-or-failed log.
Original six plus twelve new synthetic tests pass. The complete local adapter
rehearsal reproduces all 220 C-reference probability arrays.

**New work on AWS:** actually generate 155 geometric and 155 oracle partitions,
620 new probability arrays, and 3,644 new method-target records for both text
and click, with seen55/unseen100 groups. This is not replaced by validation
numbers. **Reused work:** original scored Raw, Smooth16, Point-SAM and three-seed
main-model records only, for comparison; no old model or baseline is rerun.
Five thousand within-category paired object draws, seed20261125, average
targets/seeds within objects first. Point-SAM remains a mean comparison only.

The proposed compute target is the user's AWS CloudShell in us-east-2, CPU-only,
Python3.12/NumPy1.26.4/SciPy1.15.3 and one numerical thread. No GPU, new EC2 or
S3 resource is created. Stage val inputs and pass the complete AWS rehearsal
first; A then separately names the confirmed plan hash, exact execution commit
and rehearsal receipt for the test release. On any failure preserve the scene
and log, do not automatically retry or select a partial set of successful arms.
The original `freeze-2026-11-28` tag and outputs stay unchanged. A separate
supplementary execution tag is proposed after confirmation.

Report this as a post-hoc teacher-requested supplementary test after the original
test results were known. Oracle voting uses GT instances and is a diagnostic
reference, not a strict upper bound or deployable comparator. The geometric
pipeline uses points/raw/visibility but not DINO; the contrast does not isolate
learning alone or rule out every 3D segmenter. Seen-val intervals condition on
val-selected output thresholds. C corrected wording and the earlier50.26
model description (small/4,000updates, not1,500) without changing results.

C's registration preparation has not decoded real test arrays or started a
formal AWS test batch. C's scientific audit and execution preparation are not
a substitute for A's explicitly requested separate release.


### 2026-12-08 — Direct user execution amendment for segment voting

The user explicitly instructed, **"别演练了直接跑啊！"** (skip the rehearsal and
run directly). This supersedes the preceding proposal's team-confirmation and
AWS seen-val rehearsal prerequisites for this supplementary batch. The change
is recorded before any new test segmentation/vote/scoring. No A/B endorsement
or AWS rehearsal result is invented. The already passing full local seen-val
replay and its 220 probability-hash checks remain evidence.

The existing REGISTRATION.json is now confirmed with authorization_mode
`user_direct`, the exact instruction, and the AWS rehearsal requirement explicitly
false. The separate external USER_DIRECT_RELEASE.json must bind the plan hash,
exact clean execution commit and the same user authorization. Default team-release
behavior remains available; the adapter now accepts this explicit alternative.
The new output/log paths are `test-user-direct-v1`, distinct from the earlier
proposed paths. Fixed numerical method, four thresholds, dataset identities,
155 objects, 620 new predictions and 3,644 new target records do not change.

Execute once on the user's AWS CloudShell CPU, capture runtime/preflight, and
preserve failures without retry. Original experiment tags/results remain
unchanged. Report that the AWS rehearsal was skipped at the user's request;
this remains a post-hoc teacher-requested supplementary test.


### 2026-12-08 — Segment-vote supplementary AWS test completed

Status: **completed; saved-output audit passed**. This is the separate post-hoc,
teacher-requested supplementary test registered above. The user directly
instructed execution without the extra AWS seen-val rehearsal; that amendment
was committed before execution. It does not claim an A/B confirmation or an AWS
rehearsal. No method settings were selected after the new results.

One batch ran on the user's AWS CloudShell, us-east-2, from the clean commit
`14802663ed9a1e37dde2a9388ebfc690a598eb93`, tagged
`supplement-segvote-user-direct-2026-12-08-v1`. The scientific batch was
`started` at 2026-12-09 00:33:26 UTC and `finished` at 00:34:13 UTC
(2026-12-08 in America/New_York), 46.56 seconds, wrapper exit code 0. Python
3.12.16, NumPy 1.26.4, SciPy 1.15.3 and all four numerical thread variables=1.
Home storage was low, so the registered logical job directory resolved to
temporary CloudShell storage; outputs were downloaded and checked locally.
No EC2/GPU/S3 resource was created for this batch.

The new methods were actually computed on all 155 original test objects
(seen55/unseen100): 155 geometric and 155 oracle partitions, 620 new unthresholded
float32 probability arrays, 674 text and 1,148 click targets per method, and
3,644 new scored method-target records. Geometry and the text/click thresholds
0.5/0.3 (geometry), 0.6/0.4 (oracle) remain registered values. Raw, Smooth16,
Point-SAM and the three repair-model seeds were not rerun: only their frozen
scored records were reused. The original freeze tag and test outputs are
unchanged.

Category-macro IoU (%):

| Method | Text seen | Text unseen | Click seen | Click unseen |
|---|---:|---:|---:|---:|
| Raw prompt | 42.02 | 25.78 | 31.75 | 29.59 |
| Smooth16 | 45.54 | 28.68 | 51.63 | 39.21 |
| Geometric segment voting | 45.55 | 27.31 | 48.34 | 34.13 |
| Repair model | 52.00 | 26.17 | 59.69 | 41.63 |
| GT-instance voting (oracle diagnostic) | 58.77 | 36.13 | 69.28 | 61.41 |

Repair minus geometry IoU, percentage points, 95% paired within-category
object-bootstrap intervals (5,000 draws, seed20261125; targets and repair seeds
averaged within object first): text-seen +6.45 [2.30,10.82], text-unseen
-1.14 [-2.47,0.09], click-seen +11.34 [8.97,13.69], click-unseen
+7.50 [5.77,9.31]. Geometry improves over Raw in all four groups; relative to
Smooth16 it is nearly tied on text-seen (+0.02 [-1.11,1.24]) and lower in the
other three groups. These results concern the registered geometric segmenter,
not every 3D segmentation method. Oracle voting uses GT instance boundaries
and granularity and remains a diagnostic reference, not a strict upper bound.
Point-SAM comparisons remain descriptive means only.

C independently checked 1,244 output file hashes, eight source hashes, 1,240
input file hashes, 620 array/point/target/prompt/visibility bindings and all
7,462,912 finite float32 probability values in [0,1]. Rescoring all 3,644 saved
target records and reaggregating object/category/overall means matched exactly
(maximum difference 0). Paired mean identities differed by at most 3.06e-16.
This audit did not run segmentation/inference again, independently inspect the
AWS host, or resample the saved bootstrap intervals.

Evidence and all eight category results:
[results](results/segment-vote-test-20261208/README.md),
[audit](results/segment-vote-test-20261208/C_SAVED_OUTPUT_AUDIT.json),
[release asset identities](results/segment-vote-test-20261208/RELEASE_ASSET.json).
The complete scientific output package is published separately; AWS account
identifiers are omitted from its public preflight, with the original preflight
hash retained. The raw downloaded archive is backed up locally.
