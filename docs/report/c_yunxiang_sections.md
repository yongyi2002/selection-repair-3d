# Baselines, evaluation and experimental analysis

## Baselines and evaluation protocol

We evaluate two distinct tasks: text prompts select the union of same-name
part instances, whereas clicks select one instance. Each protocol has its own
models, thresholds and results. All methods preserve the original 2,048-point
order and target order. The final test contains 55 objects from six seen
categories and 100 objects from two held-out categories, Bed and Guitar.

**Baselines.** Raw prompt thresholds the lifted probabilities without repair.
Smooth16 averages probabilities over visible members of each point's 16
Euclidean nearest neighbors, including itself; an empty visible neighborhood
returns zero. Text uses feature visibility, while click uses its target-specific
prompt visibility. These methods test whether learning improves on the input
and on local geometric propagation.

Our external system baseline uses the official pretrained Point-SAM weights,
without project fine-tuning. For text, the lifted probabilities are converted
to clipped log-odds and supplied as a mask prompt, without sparse points. For
click, Point-SAM receives exactly the stored positive 3D ray/depth coordinates,
without snapping to sampled points, adding clicks or supplying the coarse
mask. Candidates are selected by predicted mask quality, never by ground-truth
IoU. The stored views/clicks use the frozen GT-assisted user simulation, rather
than an annotation-free click-generation procedure. Coordinates are normalized
from sampled geometry alone; rendered visible
RGB is averaged per point and mapped to the model's color convention. CPU
portable operators are an explicit implementation adaptation, not a claim to
reproduce the official CUDA benchmark. Point-SAM's mask encoder cannot mark
unobserved text points as unknown, and its click conditioning differs from our
coarse-mask-conditioned repair input. Its paper reports PartNet/ShapeNet-family
pretraining, but the exact checkpoint's object overlap with our data cannot be
established. We therefore treat it as an externally pretrained system baseline,
not a verified overlap-free zero-shot experiment.

**Thresholds and statistics.** Every output threshold is chosen on seen-val
from {0.1, 0.2, ..., 0.7}, maximizing category-macro IoU; ties prefer the value
closest to 0.5, then the smaller value. Learned runs keep their individual
saved thresholds. Raw/smoothing/Point-SAM use text thresholds 0.5/0.5/0.5 and
click thresholds 0.1/0.3/0.7. Text's three choices are unique maxima, rather
than ties; click raw and Point-SAM reach opposite grid boundaries. We do not
extend the grid after seeing test results.

We average targets within objects, then the three fixed learned seeds within
objects, objects within categories, and finally categories equally. Baselines
contribute one deterministic output per setting. We use 5,000 category-stratified
object bootstrap draws, with paired objects for registered contrasts. Points,
targets and training seeds are not additional independent objects. Intervals
condition on the selected models, seeds, thresholds and observed categories;
they exclude training-seed uncertainty and are not multiplicity-adjusted.
Only two unseen categories are held out, so these intervals do not establish
generalization over a population of arbitrary unseen categories.

## E4: held-out selection repair

The frozen text main is the small network with DINO, trained for 4,000 updates;
the click main is PointNet++ with DINO, trained for 8,000 updates. Their
per-seed thresholds are 0.2/0.3/0.3 and 0.4/0.3/0.2 respectively. The
protocol-specific choices use validation evidence; comparisons across these
two main recipes are not controlled backbone or protocol-difficulty studies.

**Table C1. Final test category-macro IoU (%).** The same frozen models are
reported on both seen and unseen categories; none is reselected on test.

<!-- C_TABLE_E4_BEGIN -->
| Method | Text seen | Text unseen | Click seen | Click unseen |
|---|---:|---:|---:|---:|
| Raw prompt | 42.02 | 25.78 | 31.75 | 29.59 |
| Smooth16 | 45.54 | 28.68 | 51.63 | 39.21 |
| Point-SAM | 38.09 | 25.82 | 57.05 | 40.12 |
| Frozen main | 52.00 | 26.17 | 59.69 | 41.63 |
<!-- C_TABLE_E4_END -->

Against smoothing, the main improves seen text by 6.46 percentage points
(95% interval [2.61, 10.63]) and seen click by 8.06 [5.22, 10.82]. The unseen
results differ: text loses 2.52 points [−3.63, −1.55], and its difference from
raw is only 0.39 [−0.74, 1.40]; click improves over smoothing by 2.42
[1.21, 3.72]. Thus the evidence supports selection-IoU gains on seen categories
and unseen click, not uniformly improved unseen-category selection.

Point-SAM comparisons remain mean differences with their averaging convention
stated. Seen-click category-macro IoU favors our main, 59.69 versus 57.05%,
but object-macro means reverse that ordering, 57.28 versus 57.53%. The
object-macro views and test Mug-exclusion summaries were selected after test
inspection, are descriptive, and neither replace the primary metric nor receive
new confidence intervals. We do not claim overall superiority to Point-SAM.

## E5: does selection improvement improve editing?

We measure controlled point displacement rather than mesh quality. Every
method acts on the same fixed points and the same ground-truth-independent
object-frame transform. The pivot is the center of the object's bottom face
in canonical Y-up coordinates. Stretch scales Y displacement from that pivot
by 1.2. Bend rotates about Z by an angle increasing with normalized height,
up to 20 degrees. Neither operator uses a predicted or ground-truth mask to
choose its axis, pivot or amplitude.

For reference displacement $d_i=T(x_i)-x_i$, the actual displacement is
$a_i=w_i d_i$. Soft weights use the saved probabilities; hard weights use
each method/run's frozen threshold. The edited point is $x_i+a_i$.
Repaired scores are not masked again by input visibility. For target index
set $G$, background $\bar G$ and object height $H$, we report

$$
C=\frac{\sum_{i\in G}\langle a_i,d_i\rangle}
        {\sum_{i\in G}\|d_i\|^2},\qquad
E=\frac{\operatorname{RMS}_{i\in G}(a_i-d_i)}
        {\operatorname{RMS}_{i\in G}(d_i)},\qquad
B=\frac{\operatorname{RMS}_{i\in\bar G}(a_i)}{H}.
$$

RMS is the Euclidean-vector RMS. Ideal completion $C$ is one; target
NRMSE $E$ and background displacement $B$ should be zero. Completion
weights displacement energy, unlike unweighted point recall. Therefore an
IoU increase need not improve intended motion coverage.

**Table C2. Final test hard-stretch editing, main / Smooth16.** Completion
has ideal value one; lower target NRMSE and background displacement are better.
Background values are percentages of object height. This compact presentation
was chosen after test inspection; the complete frozen matrix retains both
operators, both weight modes and all four methods.

<!-- C_TABLE_E5_BEGIN -->
| Protocol / group | Completion | Target NRMSE | Background RMS / height (%) |
|---|---:|---:|---:|
| Text seen | 0.754 / 0.736 | 0.395 / 0.385 | 5.53 / 5.93 |
| Text unseen | 0.620 / 0.707 | 0.526 / 0.421 | 5.93 / 6.67 |
| Click seen | 0.769 / 0.807 | 0.371 / 0.350 | 2.41 / 3.58 |
| Click unseen | 0.705 / 0.792 | 0.440 / 0.362 | 3.29 / 4.21 |
<!-- C_TABLE_E5_END -->

The editing trade-off is strongest on unseen categories. Against smoothing,
unseen-click hard stretch reduces background displacement by 0.92 percentage
points of height [−1.22, −0.64], but completion falls 0.088 [−0.119, −0.056]
and target NRMSE rises 0.078 [0.041, 0.113]. Unseen text has the same trade-off:
background displacement decreases 0.74 points [−0.96, −0.54], while completion
falls 0.087 [−0.113, −0.062] and NRMSE rises 0.105 [0.080, 0.131]. The saved
bend contrasts support the same three directions. For seen click, background
improvement is supported, but the target-metric differences from smoothing
include zero. Against raw, target completion/error improve, while background
cost generally increases; unseen-text bend is an exception. Thus higher IoU
does not establish uniformly better editing or preservation.

**Strict success and sensitivity.** The original success rule requires a
nonempty selection, completion in [0.8, 1.2], target NRMSE at most 0.5 and
background RMS at most 0.002H. With weights in [0,1], completion cannot exceed
one; the original upper bound is retained. Main hard-stretch success is
6.48%/1.17% for text seen/unseen and 6.69%/2.73% for click. These low rates
are dominated by the tight background criterion and are not evidence of
equivalent method quality. We retain it and show every tolerance in
{0.002, 0.005, 0.01, 0.02, 0.05}H without selecting a better-looking value.
The sensitivity grid was originally added after validation inspection, then
frozen before the production test.

Of 3,644 unique ground-truth-mask operator/query controls, 3,640 are valid and
all pass. Four controls on one unseen Bed have zero/tiny reference displacement
and remain invalid. A valid target has a nonempty GT mask, positive object
height and target reference-displacement RMS greater than $10^{-8}H$.
Primary continuous and strict results use valid targets;
sensitivity curves include all targets, treating invalid and empty selections
as failures. Consequently their first point need not match the valid-only
strict rate. GT controls check operator/metric implementation, not learned
selection quality. These point-cloud checks establish neither mesh connectivity,
collision freedom, naturalness nor reliable multi-round editing.

## E6: backbone robustness on the development split

To test dependence on the small network, C trained 18 PointNet++ runs from
random initialization on AWS CPU instances: two protocols, three input/source
arms and three seeds. We reused B's 18 corresponding small-network runs.
All E6 runs use 4,000 updates, the same input release and individual validation
thresholds. The adapter uses PointNet++-style sampling, local grouping and
feature propagation. With DINO it has 178,689 parameters versus the small
network's 15,009, so this is not a parameter-matched comparison.

**Table C3. E6 seen-val development results only.** Category-macro IoU (%);
PointNet++ minus small-network differences and paired intervals are in
percentage points. These 4,000-update PointNet++ models were excluded from
the final test.

<!-- C_TABLE_E6_BEGIN -->
| Protocol / training arm | Small | PointNet++ | Difference [95% object interval] |
|---|---:|---:|---:|
| Text, real + DINO | 42.51 | 42.27 | −0.24 [−1.64, 1.05] |
| Text, real, no DINO | 39.74 | 42.10 | +2.36 [0.53, 4.11] |
| Text, sim, no DINO | 38.26 | 37.67 | −0.59 [−2.22, 1.08] |
| Click, real + DINO | 50.26 | 54.66 | +4.40 [3.45, 5.31] |
| Click, real, no DINO | 47.99 | 48.83 | +0.84 [−0.62, 2.31] |
| Click, sim, no DINO | 47.91 | 48.62 | +0.71 [−0.42, 1.83] |
<!-- C_TABLE_E6_END -->

PointNet++ helps the DINO-conditioned click model, while the corresponding
text interval includes zero; a zero-crossing interval is not an equivalence
test. Within PointNet++, the development DINO difference is +5.83 points
[4.36, 7.29] for click and +0.17 [−1.71, 2.14] for text. All six click
categories improve in that within-backbone DINO contrast; this is distinct
from the backbone contrast, which improves five categories and lowers
Bookcase. Three no-DINO click runs select the 0.1 grid boundary, with recall
86.18–88.85% and precision 54.03–56.88%; the grid is not retrospectively
extended. All six backbone and eight input/source contrasts remain reported.

These are repeatedly inspected development results, not independent
confirmation. They condition on validation-selected thresholds and do not
separate architecture from capacity, compute or execution environment. CPU
timers from different hosts do not establish a fair speed comparison. The
later click main uses 8,000 updates after additional validation evidence,
departing from the earlier 4,000-update stopping rule; saturation was not
tested. The historical AWS/4,000 versus B/8,000 comparison also changes host.
Its test comparison to the text small/4,000 model does not isolate
backbone effects. E6 therefore remains a separate matched-update development
study, not a curve mixed with the later main or E7.

## Frozen execution, reproducibility and limitations

All three roles confirmed the final inventory before production access.
Although named `freeze-2026-11-28`, the immutable annotated tag was created
on 2026-11-26 and resolves to `07b031e83a675adf337401a0747d82f27971b0bd`,
including the official frozen decision `a26fa62`. Complete synthetic routing
and seen-val rehearsals ran from that exact commit before the single
production batch. The 146,241 validation reference values agree exactly;
fresh Point-SAM reproduces all 110 saved validation probability hashes.

The final batch evaluates 57 original checkpoints, 249 checkpoint-condition
cells and six deterministic baseline settings on all 155 test objects.
E5 uses only the six main-seed and six baseline tasks, not every E1 condition.
Original weights, PCA, scaling, thresholds, seeds and perturbations remain
unchanged. Source fingerprints, point/target ordering and grouped outputs are
audited; the 75-line append-only log records the actual tag and execution
commit. Its first entry is clean, and the generated nonignored log itself
is sufficient to explain the following 74 dirty flags. Full per-entry Git
status paths were not saved, so we do not claim a complete historical path
inventory. All 81 registered source hashes remain unchanged. Independent
artifact checks audit completed exports without a second test inference.

The principal failure is transfer to unseen text categories: the main does
not beat smoothing. In Q2's saved unseen rows, text DINO raises recall
4.80 points but lowers precision 1.08 and IoU 0.97; click raises precision
2.28 but lowers recall 5.99, with an uncertain +0.91 IoU change. These
contrasting trade-offs occur at each run's original validation-selected
threshold, rather than matched calibration operating points. They do not
support a universal unseen-category feature benefit. Together with E5, the
results distinguish improved membership prediction from reliable downstream
editing. The project is a controlled empirical study, not a new segmentation
task or an end-to-end generative editing system.

## Figure captions for the team manuscript

**Figure C1 — Selection repair on the final test.** Category-macro IoU for
raw prompts, visible-neighbor smoothing, official-pretrained Point-SAM
adaptation and the frozen protocol-specific main. Seen and unseen groups are
reported separately. Error bars are the saved pointwise object-bootstrap
intervals and condition on the frozen settings. Point-SAM comparisons are
descriptive system comparisons. Source:
[existing E4 PDF](../results/final-test-20261126/figures/e4_iou_test.pdf).

**Figure C2 — Selection-to-editing trade-off on the final test.** Hard-stretch
completion, target NRMSE and background displacement are shown alongside
strict-success sensitivity at all five registered background tolerances.
Continuous statistics use valid targets; sensitivity uses all targets with
invalid/empty selections counted as failures. No tolerance is selected using
test performance. Bend and soft-weight panels remain in the supplement.
Source: [existing hard-stretch PDF](../results/final-test-20261126/figures/e5_stretch_hard_test.pdf).

**Figure C3 — Development backbone control, not final test.** Six matched
4,000-update PointNet++ minus small-network contrasts on the 55 seen-val
objects, with saved paired object intervals. Capacity and environments are
not matched. Source: [existing E6 figure](../figures/c_e6_20261125_backbone.png).

## Source links for manuscript assembly

- [Final E4/E5 tables and auditable interpretation](../results/final-test-20261126/README.md).
- [E6 development study and all fourteen contrasts](../results/c-e6-20261125/README.md).
- [Point-SAM adaptation conventions](../pointsam_runtime_notes.md) and
  [pretraining provenance audit with primary references](../c_pointsam_pretraining_audit_20261125.md).
- [Frozen baseline settings](../../configs/final_test/c_baselines_candidate.json),
  [formal authorization](../../configs/final_test/execution.json) and
  [E5 definitions and populations](../../configs/final_test/c_e5_frozen.json).
- [Execution and post-hoc timing clarification](../results/final-test-20261126/REVIEW_CLARIFICATIONS.md).
- [Cell-level source map for this draft](c_claim_sources.json).
