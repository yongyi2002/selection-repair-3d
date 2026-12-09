# Baselines, evaluation and results — manuscript-length version

## Evaluation protocol and baselines

Text selects a same-name part set; click selects one instance. We evaluate
them separately on the same fixed 2,048-point objects. The held-out test has
55 objects from six seen categories and 100 from Bed/Guitar, unseen during
development. Targets are averaged within each object, then the three frozen
learned seeds within objects, objects within categories, and categories
equally. Deterministic baselines contribute one result per setting. Saved
95% intervals use 5,000 category-stratified object bootstrap draws; contrasts
pair objects. These intervals condition on model/threshold choices, exclude
training-seed uncertainty, and are not multiplicity-adjusted. Two held-out
categories do not establish category-population generalization.

Raw thresholds the lifted probabilities. Smooth16 averages probabilities
over visible members of each point's 16 nearest neighbors, including itself;
no visible neighbor gives zero. Official-pretrained Point-SAM receives the
coarse mask as log-odds for text, or exactly the stored positive 3D clicks for
click, without project fine-tuning. Candidate selection uses predicted quality,
never GT IoU; the stored clicks themselves follow the GT-assisted user
simulation. Its click conditioning differs from our coarse-mask input, its
mask encoder lacks an unknown-visibility channel, and checkpoint-specific
pretraining overlap cannot be resolved. The CPU adaptation is not an official
CUDA benchmark reproduction.

All methods use validation-selected thresholds from {0.1, ..., 0.7}, with ties
resolved toward 0.5, then the smaller value. Raw/smooth/Point-SAM thresholds
are text 0.5/0.5/0.5 and click 0.1/0.3/0.7. Text's selections are unique
maxima; click raw and Point-SAM lie at grid boundaries. Learned thresholds
remain per-run. The grid is not expanded on test.

## E4: selection repair on the final test

The frozen main is small + DINO/4,000 updates for text and PointNet++ +
DINO/8,000 for click. This is not a controlled comparison across protocols
or backbones.

**Table C1. Category-macro test IoU (%).**

<!-- C_TABLE_E4_BEGIN -->
| Method | Text seen | Text unseen | Click seen | Click unseen |
|---|---:|---:|---:|---:|
| Raw prompt | 42.02 | 25.78 | 31.75 | 29.59 |
| Smooth16 | 45.54 | 28.68 | 51.63 | 39.21 |
| Point-SAM | 38.09 | 25.82 | 57.05 | 40.12 |
| Frozen main | 52.00 | 26.17 | 59.69 | 41.63 |
<!-- C_TABLE_E4_END -->

Main-minus-smoothing IoU is +6.46 pp [2.61, 10.63] for seen text and +8.06
[5.22, 10.82] for seen click. Unseen text instead loses 2.52 pp
[−3.63, −1.55], while unseen click gains 2.42 [1.21, 3.72]. Repair therefore
does not transfer uniformly. Point-SAM comparisons remain descriptive mean
differences: seen-click object-macro means reverse the category-macro ordering
(main 57.28%, Point-SAM 57.53%). Object-macro and test Mug-exclusion views
were chosen after test inspection, receive no new intervals and do not replace
the primary metric. We do not claim overall superiority to Point-SAM.

## E5: selection quality versus editing quality

All methods drive the same GT-independent object-frame transform: Y stretch
by 1.2 or a height-dependent bend up to 20 degrees around Z, about the
object's bottom-center pivot. For $d_i=T(x_i)-x_i$, displacement is
$a_i=w_i d_i$, using saved soft probabilities or frozen hard masks.
For target $G$ and height $H$, completion is
$\sum_G\langle a_i,d_i\rangle/\sum_G\|d_i\|^2$, target NRMSE is
$\operatorname{RMS}_G(a-d)/\operatorname{RMS}_G(d)$, and background
displacement is $\operatorname{RMS}_{\bar G}(a)/H$.
Completion is displacement-energy coverage, not point recall.

**Table C2. Hard-stretch test results, main / Smooth16.** Completion is ideal
at one; both errors should be zero. Background values are percentages of
height. This illustrative display was chosen after test inspection; both
operators, both weight modes and all methods remain in the complete tables.

<!-- C_TABLE_E5_BEGIN -->
| Protocol / group | Completion | Target NRMSE | Background RMS / height (%) |
|---|---:|---:|---:|
| Text seen | 0.754 / 0.736 | 0.395 / 0.385 | 5.53 / 5.93 |
| Text unseen | 0.620 / 0.707 | 0.526 / 0.421 | 5.93 / 6.67 |
| Click seen | 0.769 / 0.807 | 0.371 / 0.350 | 2.41 / 3.58 |
| Click unseen | 0.705 / 0.792 | 0.440 / 0.362 | 3.29 / 4.21 |
<!-- C_TABLE_E5_END -->

On unseen click, main reduces background displacement by 0.92 pp of height
[−1.22, −0.64], but completion falls 0.088 [−0.119, −0.056] and NRMSE rises
0.078 [0.041, 0.113]. Unseen text and bend show the same trade-off. Thus
improved membership IoU need not improve every downstream editing objective.

Original strict success requires a nonempty selection, completion in
[0.8, 1.2], target NRMSE ≤0.5 and background RMS ≤0.002H. Main hard-stretch
success is 6.48%/1.17% for text seen/unseen and 6.69%/2.73% for click. The
background criterion creates a floor; low rates do not establish equivalent
quality. All five tolerances {0.002, 0.005, 0.01, 0.02, 0.05}H are retained,
without test-based selection. This grid was explored on val before being
frozen for test. Continuous/strict statistics use valid targets; sensitivity
curves include all targets and count invalid/empty cases as failures. Of
3,644 GT controls, all 3,640 valid controls pass; four tiny-displacement
controls remain invalid. These checks do not establish mesh connectivity,
collision freedom, naturalness or reliable multi-round editing.

## E6: development backbone control

C trained 18 PointNet++ runs from scratch on AWS CPU and reused B's 18
small-network references, matching 4,000 updates and input settings. With DINO,
PointNet++ has 178,689 parameters versus 15,009; capacity and compute are not
matched. This study remains seen-val only: its PointNet++ checkpoints are not
final-test arms.

**Table C3. Matched-4,000-update seen-val IoU (%); differences/intervals in pp.**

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

The DINO-conditioned click configuration improves, while the corresponding
text contrast is uncertain; an interval crossing zero is not equivalence.
All 14 development contrasts are retained. Repeated validation inspection
limits interpretation, and cross-host CPU timings are not a speed benchmark.
The later click/8,000 main was adopted after extra validation evidence,
departing from the earlier stopping rule; saturation was not checked. It
must not be mixed into the matched-update E6 comparison.

## Execution and scope

Three-role confirmation preceded the immutable `freeze-2026-11-28` tag,
created early on November 26 at `07b031e`. Both from-tag rehearsals passed
before the single production batch: 57 checkpoints, 249 model-condition
cells, six baseline settings and 155 test objects. We kept original weights,
PCA, scaling, seeds, thresholds and perturbations. The exact tag identity is
in the 75-line log; all 81 registered runtime source hashes are unchanged.
The generated nonignored log explains the 74 dirty flags after its first
clean append; full historical status-path snapshots were not retained.
No additional test was executed for writing this report.

The evidence supports protocol-dependent repair and target/background trade-offs,
not universally better unseen-category selection or an end-to-end generative
editor. Full definitions, limitations, figure captions and cell-level sources
are in the [extended C sections](c_yunxiang_sections.md) and
[source map](c_claim_sources.json).
