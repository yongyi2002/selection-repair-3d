# Frozen final test — 2026-11-26

The complete single test batch passed execution and independent artifact/statistics
audits. The learned repair models improve seen-category selection; **DINO does
not show a stable unseen-category benefit**. The original main models are retained.
No post-test model, threshold, PCA, condition or seed selection was performed.

## Execution and provenance

- Canonical branch: `yunxiang/c-final-integration-20261126`.
- Immutable code tag: [`freeze-2026-11-28`](https://github.com/yongyi2002/selection-repair/tree/freeze-2026-11-28).
- Execution commit: `07b031e83a675adf337401a0747d82f27971b0bd`.
- Annotated tag object: `a77de1b23613db10b3157efadc2af1c6d0128739`.
- All three roles confirmed B's `a26fa62` decision. C's registry status is frozen.
- 57 original checkpoints, 249 checkpoint-condition cells, six deterministic
  baseline settings; 155 test objects: 55 seen and 100 unseen (Bed/Guitar).
- 38,595 native probability files; 12 collapsed main/baseline E5 tasks.
- Full from-tag synthetic and seen-val rehearsals passed before test admission.
  The 146,241 original validation metric values match exactly. Fresh Point-SAM's
  110 validation probability files have the original SHAs, including soft scores.
- Inference/evaluation ran on the local CPU with four threads. No new scientific
  training or cloud resource was required. Existing cloud backups remain retained.

The actual tag/commit identity is recorded in the
[append-only execution log](../../../docs/test_run_log.jsonl),
[freeze receipt](evidence/FREEZE.json) and [rehearsal gates](evidence/gates.json).
The tag was never moved. Training commits remain separately recorded per model.

**Why 74 of 75 log entries are dirty.** The logger samples `git status
--porcelain` before appending. The first identity binding is clean; writing it
creates the untracked, nonignored `docs/test_run_log.jsonl`, which is sufficient
to make all 74 later entries dirty. The controller's other generated outputs
are under ignored `outputs/`. All 81 registered source hashes and frozen
model/PCA/settings bindings were verified unchanged. Per-entry status path
lists were not retained, so the Boolean alone cannot establish that no other
uncommitted path existed at every instant. See the
[review clarification and evidence boundary](REVIEW_CLARIFICATIONS.md).

## E4: selection repair

Primary numbers are **category-macro IoU (%)**. Targets are averaged within each
object, then objects within each category, and categories equally. Three learned
seeds are averaged within objects before 5,000 within-category object bootstrap
draws. Baselines are one deterministic result per setting, not three fake seeds.
Intervals are conditional on the fixed trained seeds and validation selections.

| Method | Text seen | Text unseen | Click seen | Click unseen |
|---|---:|---:|---:|---:|
| Raw prompt | 42.02 | 25.78 | 31.75 | 29.59 |
| Smooth16 | 45.54 | 28.68 | 51.63 | 39.21 |
| Point-SAM | 38.09 | 25.82 | 57.05 | 40.12 |
| Frozen main | **52.00** | 26.17 | **59.69** | **41.63** |

Text main is small + DINO/4,000 updates; click main is PointNet++ + DINO/8,000
updates, with each original per-seed validation threshold. This table does not
compare protocol difficulty or establish a causal backbone difference.

![Category-macro held-out IoU](figures/e4_iou_test.png)

Against smoothing, unseen text is lower by **2.52 pp** [−3.63, −1.55]; unseen
click is higher by **2.42 pp** [1.21, 3.72]. Learning is not uniformly beneficial
across the two unseen-category protocols.

**Averaging matters for Point-SAM.** In descriptive object-macro seen-click
IoU, main is **57.28%** and Point-SAM **57.53%**, reversing the primary
category-macro mean ordering. This alternative weighting was selected after
inspecting the completed test results; it is a post-hoc descriptive supplement,
not a preregistered replacement. Report the mean differences with the averaging
convention; do not claim a paired advantage over Point-SAM. Its pretraining
includes potentially related PartNet/ShapeNet objects, with exact overlap
unresolved. Its click input also differs from the repair network's coarse-mask
conditioning. These results do not establish overall superiority to Point-SAM.
See [object-macro supplement](tables/supplementary/e4_object_macro_iou.csv).

## Q2: DINO benefit and generalization

Paired category-macro IoU differences, DINO minus no-DINO, in percentage points:

| Protocol/group | Difference | 95% object interval |
|---|---:|---|
| Text seen | +6.95 | [4.20, 10.45] |
| Text unseen | **−0.97** | [−1.61, −0.33] |
| Click seen | +5.85 | [3.59, 8.54] |
| Click unseen | +0.91 | [−0.43, 2.34] |

The unseen-category hypothesis is not supported: text decreases, and click's
interval includes zero. Click's descriptive category differences also vary:
Bed +5.48 pp versus Guitar −3.65 pp. This is evidence about these two held-out
categories, not an estimate over all possible unseen categories.

The precision/recall trade-off differs by protocol at the frozen per-run
validation thresholds. On unseen text, DINO changes precision by **−1.08 pp**
and recall by **+4.80 pp**, while IoU falls 0.97 pp. On unseen click, precision
increases **2.28 pp**, recall falls **5.99 pp**, and the +0.91 pp IoU interval
includes zero. Thus greater coverage does not necessarily improve text
selection, and more selective click predictions do not establish an overall
DINO benefit. These are comparisons at each model's original operating point,
not matched-threshold or calibration experiments; aggregate precision/recall
means do not algebraically determine mean IoU. This discussion was added after
test inspection using the already published [Q2 rows](tables/q2_dino.csv),
without new inference, intervals or threshold choices.

Seen text's Mug difference is +31.50 pp on five objects. Excluding Mug, the
descriptive category-macro DINO differences remain +2.04 pp for text and
+4.00 pp for click; these supplements have no newly computed intervals. The
object-macro seen differences are +4.35/+5.01 pp (text/click). Both the
object-macro views and the test Mug-exclusion subgroup were selected after
observing test results, rather than preregistered as confirmatory analyses;
see the [explicit post-hoc note](tables/supplementary/POST_HOC_NOTE.md). Full
[category differences](tables/q2_category_mean_differences.csv),
[object means](tables/supplementary/q2_object_macro_dino_gain.csv) and
[Mug sensitivity](tables/supplementary/seen_q2_excluding_mug_category_macro.csv)
are retained. Parameter-matched/shuffled controls apply only to the text small
network; see [the controls](tables/q2_text_controls.csv).

## Q1, Q3 and E7

Q1 retains all nine registered conditions and the matched **raw-trained repair**
reference for each condition (text B03, click B16). E1 click is small/4,000
updates, not the selected PointNet++/8,000 main. See
[all conditions](tables/q1_all_conditions.csv) and
[same-condition differences](tables/q1_same_condition_differences.csv).

Q3 real-minus-sim IoU differences (pp): text seen +1.63 [0.51, 2.64], text
unseen −0.67 [−1.32, −0.15]; click seen +0.46 [−0.87, 1.87], click unseen
−0.86 [−1.92, 0.22]. There is no general real-prompt advantage on unseen
categories. Text compares identity against identity even though its canonical
real checkpoint also declares E1 corruption conditions. See
[the source-gap table](tables/q3_real_minus_sim.csv).

E7 uses B's same-host models and unchanged subset PCA; p100 reuses the main.
The AWS/4,000 supplemental curve is excluded.

| Training fraction | Text seen | Text unseen | Click seen | Click unseen |
|---|---:|---:|---:|---:|
| 25% | 48.25 | 26.69 | 53.97 | 39.55 |
| 50% | 48.47 | 25.70 | 56.51 | 40.59 |
| 100% | 52.00 | 26.17 | 59.69 | 41.63 |

Click improves with the registered data fractions in both groups; text has no
monotonic unseen-category trend. These are fixed-update comparisons on the
registered subsets, not repeated random-subset experiments. See
[levels](tables/e7.csv) and [paired subset/full differences](tables/e7_subset_minus_p100.csv).

## E5: editing trade-offs

Higher IoU does not guarantee every edit metric improves. For **hard stretch**,
click seen main/smoothing completion is 0.769/0.807, target NRMSE 0.371/0.350,
and background RMS/height 2.41%/3.58%. For click unseen the corresponding
values are 0.705/0.792, 0.440/0.362 and 3.29%/4.21%. Main harms background
less in these descriptive means, while missing more intended displacement.
The complete paired intervals, both weight modes and both operators are in
[continuous results](tables/e5_continuous.csv) and
[paired descriptive results](tables/e5_paired_descriptive.csv).

The original strict tolerance remains **0.002 object height**. Main hard-stretch
success is 6.48%/1.17% for text seen/unseen and 6.69%/2.73% for click; low
strict success is not interpreted as equal editing quality. All five registered
tolerances are shown without selecting one:

![Hard-stretch sensitivity](figures/e5_stretch_hard_test.png)

[Stretch soft](figures/e5_stretch_soft_test.pdf),
[bend hard](figures/e5_bend_hard_test.pdf),
[bend soft](figures/e5_bend_soft_test.pdf) and all PNGs/PDFs are retained.
These are controlled point-displacement checks, not mesh connectivity,
collision, naturalness or reliable multi-round interaction guarantees.

There are **3,644** unique GT controls: **3,640 valid controls all pass**; four
operator/query controls on one unseen Bed have zero/tiny reference displacement.
They are retained as invalid. Primary continuous/strict tables use valid
targets, while the sensitivity curves include all targets and count invalid/
empty cases as failures. Their first point need not equal the valid-only strict
table. Both populations and counts are published in
[all tolerance rows](tables/e5_sensitivity_all_taus.csv) and
[control/count rows](tables/e5_invalid_and_gt_counts.csv).

## Audit and delivery

The frozen tree passed 367 tests. Independent checks validate all 38,595 native
NPY headers/SHAs, all original checkpoints/PCA/source bindings, complete
seen/unseen coverage, and the saved target-to-object-to-category statistics.
The native audit rechecked 498 macro means and 996 CI endpoints; no model was
rerun. Downstream checks cover 43,728 target/edit outcomes and all 81 registered
source hashes. Four rehearsal reviews and both final reviews are in
[evidence](evidence/). Auditors did not reopen original test GT/geometry/RGB.

The statistics in [all extracted tables](tables/REPORT.md) are mechanically
read from the frozen result JSON, not a new bootstrap or selected subset of
conditions. The complete probability/record archives and checksums are attached
to [the immutable-tag release](https://github.com/yongyi2002/selection-repair/releases/tag/freeze-2026-11-28).

The final source/tag/weights and registered settings are unchanged. Main has
not been merged; no cloud storage was deleted.
