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

### 2026-11-27 — Post-freeze extension: learning drag edits from a privileged teacher (pending)

Status. Pending, revision 1. Drafted by B on 2026-11-27; revised the same day
after A's review (unified control points, balanced primary metric with guard
metrics, soft-probability ARAP comparator, per-fold PCA and scale, completed
definitions, new held-out evaluation set). It takes effect only when A, B and C
confirm it, after which a separate commit records the confirmed status. Before
that commit, only A's teacher pilot below may run; no training label,
cross-fitted model or editing network is produced.

Relation to the frozen study. This is a new experiment after the frozen test
results were seen. It does not change the 2026-11-28 frozen entry, the
`freeze-2026-11-28` tag, any registered checkpoint, threshold, PCA or scale, or
the frozen result tables. No test object is used for training, selection or
evaluation. Its results are reported separately and labeled as post-freeze.

Motivation. The project learns which points to select; editing is a fixed LBS
proxy. The seen-val exploration in
`docs/results/post-freeze-exploration-20261127/README.md` found that under an
ARAP drag, repaired click masks reduce both target and background error
relative to raw prompts, and that ARAP on 2,048 points takes tens of
milliseconds. A network that imitates ARAP on the same mask therefore has no
speed motivation and cannot beat its teacher on the teacher's own output.

Question. Given the user's control points and drag, the point cloud and an
imperfect soft selection, can a learned model produce a deformation closer to
the GT-conditioned reference deformation than the best non-learned method that
receives the same information?

Scope. Click protocol only. Text is considered only if click meets the success
criterion, under a separate entry. Drag edits only; no stretch, bend, text
instruction or mesh claim.

Terms. GT is used only to build the reference deformation and to score. The
reference is called the GT-conditioned reference deformation, not the unique
correct deformation.

Control points and drag. Every method receives the same hard constraint: the
target's two click points, taken as the `point_index` entries of that target in
`clicks.json`, move by the drag vector exactly. These are the GT-assisted
benchmark clicks of the click protocol, so they exist at inference time;
they are not human clicks. On train and val, every click target has exactly two
clicks, and for 92.7% of targets both clicks lie on the GT target; the rest are
kept as given. Network outputs at the control points are overwritten with the
exact drag. Directions in the object frame (Y up): ±x, ±y, ±z and ±(x + z)/√2.
Lengths 0.05 h and 0.15 h, where h is the object's extent along Y. Sixteen
drags per target.

Shared geometric solver. The reference and every ARAP-based method use the same
symmetric 8-nearest-neighbor graph on the 2,048 points with uniform weights, 20
alternating local/global iterations, and initialization from the input points
with all hard constraints applied. The solver source is hashed and the hash is
recorded with every run.

Reference deformation. Hard handle: the GT target points and the control
points, translated by the drag. Hard anchors: non-target, non-control points
farther than 0.15 h from the GT target. The rest is solved by ARAP. A target
whose anchor set is empty is excluded from training and evaluation, and the
count is reported. The 0.15 h radius is a fixed design choice; learned methods
inherit it through their supervision.

Comparators on evaluation objects. All use the control points as above.

1. LBS: points move by the drag times their hard repaired mask.
2. Hard ARAP with the raw prompt at the registered raw-baseline threshold 0.1:
   hard handle is the thresholded mask plus control points; hard anchors are
   unselected points farther than 0.15 h from it. With no anchors, every point
   translates with the drag; such cases are counted.
3. Hard ARAP with the repaired mask at each seed's frozen threshold, defined as
   in 2.
4. Soft ARAP with the repaired probabilities p, the primary comparator. It
   minimizes the ARAP energy plus `λ_h Σ p_i ||x_i − (x_i⁰ + d)||²` plus
   `λ_a Σ (1 − p_i) ||x_i − x_i⁰||²`, with the control points hard. The anchor
   term keeps the problem well posed without hard anchors.
   `(λ_h, λ_a)` is selected from {1, 10, 100} × {1, 10, 100} on the selection
   set by the primary metric, a budget larger than each network's.

Training data. Train split only: 290 objects, 2,484 click targets, about 39,700
target-drag pairs before exclusions. Reference labels depend only on GT, the
control points and the drag, so all input variants of a pair share one label.
For each training example the input soft mask source is drawn with fixed
probabilities from a seeded generator. The 50/20/15/15 mix is a preselected
recipe, not a claimed optimum.

- 50% cross-fitted repaired probabilities. Train objects are split into five
  category-stratified folds by SHA-256 of the object ID. For each fold, DINO
  PCA (64 components) and its feature scale are refit on the other four folds'
  train points with the existing subset tooling, and the B02 configuration
  (PointNet++, raw representation, Adam, learning rate 1e-3, batch 4, 8,000
  updates, seed 0) is trained on those folds and predicts the held-out fold.
  The frozen full-train PCA and the frozen B02 models are unchanged and are
  still used for evaluation inputs.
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
matches B02 (PointNet++, DINO pca64 with the fold's or the frozen PCA). Extra
per-point inputs: the soft mask, the drag vector and a control-point indicator.

- Network A predicts each point's displacement directly.
- Network B predicts a residual displacement added to the output of comparator
  4 for the same input, with the selected `(λ_h, λ_a)`. It predicts no
  constraint weights. The comparator 4 output is precomputed and not
  differentiated; only the residual is learned, so network B starts from the
  primary comparator.
- Loss: the mean of squared per-point distance to the reference over GT-target
  points plus the same mean over background points, halved, in units of the
  drag length. This matches the primary metric's balance.
- Optimizer: Adam, batch 4, no weight decay, as B02. Grid per network: learning
  rate {1e-3, 3e-4} × updates {10,000, 20,000}, seed 0. The setting with the
  lowest primary error on the selection set is kept; ties within 1e-4 go to
  fewer updates, then to learning rate 1e-3. It is then trained with seeds 0,
  1 and 2.

Metrics. All distances are in units of the drag length.

- Primary: balanced error, the mean of the RMS distance to the reference over
  GT-target points and the RMS distance over background points, so that the
  more numerous background points do not dominate.
- Aggregation order: drags within a target, targets within an object, seeds
  within an object for seeded methods, objects within a category, categories
  equally.
- Guard metrics, always reported: target-region error; control-point error
  (zero by construction for every method, reported as a check); far-background
  displacement, the RMS movement of points farther than 0.15 h from the GT
  target; completion, the projection of GT-target displacement onto the
  reference displacement divided by its energy, which is 0 when nothing moves
  and 1 for the reference; local distortion, the mean absolute relative change
  of 8-NN edge lengths on background points, which is not the ARAP energy; and
  runtime per edit.
- Intervals: 5,000 within-category object bootstrap draws, trained seeds
  fixed.

Evaluation data. Selection, the stop rule and all tuning use the 55 seen-val
objects, which remain development data. The final evaluation runs once on a
new held-out set prepared by A:

- unused PartNeXt objects processed with the frozen pipeline and deduplicated
  against the original 500 objects;
- the list is chosen by category and data validity only, never by prompt
  quality or any model result, and is frozen by object ID before any editing
  network is trained;
- repaired inputs come from the frozen B02 models, seeds 0 to 2, at their
  frozen thresholds;
- A first checks availability, deduplication and processing time, then
  reports the count and delivery date; neither is promised here;
- if the set contains only seen categories, the claim is limited to new objects
  of seen categories.

Success criterion. On the held-out set, the primary difference of network B
minus comparator 4 is negative with a 95% interval excluding zero, and no guard
metric is worse with a 95% interval entirely on the worse side. Network A is
reported the same way as a secondary result. A drop in the primary metric alone
does not establish a better edit.

Stop rule. If on the selection set the best setting of both networks does not
have a lower primary error than comparator 4, the extension stops: no further
tuning, no held-out evaluation, and the negative result is reported. Guard
metrics cannot rescue a failed primary comparison.

Teacher pilot before confirmation. A runs the reference deformation on 10 to
20 fixed train objects, chosen by object ID before inspection, checks it
visually, and reports degenerate or empty-anchor cases and timing. Pilot
outputs are diagnostics, not training data. The present estimates (about
40,000 reference solves taking roughly ten minutes in parallel, and two to
three hours of network training) are unverified until this pilot and the first
training runs report actual times.

Not claimed. Unseen-category generalization unless the held-out set contains
unseen categories, text, mesh connectivity or collision, other edit types,
human preference, or naturalness beyond the listed metrics.

Owners and order. A: teacher pilot, held-out set, reference labels. B:
cross-fitted repair models, both networks, this entry. C: comparators 1 to 4,
the final evaluation and an independent replay of the reported networks. The
original report proceeds as planned and keeps priority.
