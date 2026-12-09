# Final report assembly — C / Yunxiang

> **Drafting material (2026-11-27).** These are the text blocks, captions and
> provenance notes prepared while the report was written. The submitted final
> report is the authority where the two differ.

Prepared on 2026-11-27 from saved, already published results only. This delivery
contains report text, captions, provenance and a static demo integration review.
It does not execute experiments, reopen original test objects, change a setting,
or authorize another test batch.

## Text ready for B's manuscript merge

- [Manuscript-length C sections](c_yunxiang_main_text.md): baselines, statistics,
  E4, E5, E6 and frozen execution. Table labels C1–C3 are local labels to rename
  during final manuscript assembly.
- [Extended C sections and figure captions](c_yunxiang_sections.md): fuller
  adaptation details, equations, failure interpretation and reproducibility.
  Use this for methods/appendix detail rather than pasting both versions.
- [Cell-level sources and unchanged-file checks](c_claim_sources.json): exact
  rows, units and input-document hashes; no newly computed inference/statistics.

The final results remain in
[the existing frozen-test report](../results/final-test-20261126/README.md).
The writing package reorganizes those results; it is not a replacement dataset,
evaluation, model choice or new scientific result.

## Assembly guidance

Use the manuscript-length text for the main paper and move implementation
details to the appendix as space permits. A owns data/simulator/E7 and demo
instructions; B owns the model and E1–E3/Q1–Q3. This package supplies C's
baseline/evaluation, E4–E6, failure analysis and execution sections. It does
not replace A's or B's contributions.

Recommended existing figures, without rendering new test examples:

| Figure | Existing file | Purpose |
|---|---|---|
| C1 | [Final E4 PDF](../results/final-test-20261126/figures/e4_iou_test.pdf) | Seen/unseen selection, category-macro weighting |
| C2 | [Hard-stretch E5 PDF](../results/final-test-20261126/figures/e5_stretch_hard_test.pdf) | Continuous trade-offs and all fixed tolerances |
| Appendix | [Bend hard](../results/final-test-20261126/figures/e5_bend_hard_test.pdf), [stretch soft](../results/final-test-20261126/figures/e5_stretch_soft_test.pdf), [bend soft](../results/final-test-20261126/figures/e5_bend_soft_test.pdf) | Preserve every frozen operator/weight mode |
| C3 | [E6 development figure](../figures/c_e6_20261125_backbone.png) | Matched-4,000-update backbone control, explicitly seen-val |

Point-SAM should be cited through the primary references linked in the
[pretraining audit](../c_pointsam_pretraining_audit_20261125.md). The
[runtime conventions](../pointsam_runtime_notes.md) identify implementation
adaptations; do not describe these as official CUDA benchmark reproduction.

## Claims to preserve during editing

- Keep category-macro as primary. The post-hoc object-macro/Mug views do not
  replace it; their choice after test inspection must remain explicit.
- Do not claim overall superiority over Point-SAM, an overlap-free zero-shot
  comparison, universal unseen-category DINO benefit or uniformly better edits.
- E6 is development-only, 4,000 versus 4,000 updates. The later click/8,000
  choice changed after extra validation evidence; saturation is untested.
- Preserve original strict E5 success and all five tolerances. Valid-only
  primary statistics and all-target sensitivity have different denominators.
- Reported confidence intervals condition on fixed models/seeds and two
  held-out categories; three seeds are not three independent object datasets.
- Do not add experiments or rerun test to improve the narrative. The tag,
  production log, saved tables/archives and model settings remain immutable.

## C contribution and AI disclosure text

Yunxiang implemented and audited the non-learned and Point-SAM adapters, shared
evaluation/statistics, controlled editing evaluation and execution provenance;
ran the 18 PointNet++ E6 trainings using B's adapter; integrated the registered
artifacts and executed the frozen rehearsals/final batch; and prepared C's
tables, figures and report sections. B supplied repair architectures/training
interfaces and reference models; A supplied data, prompts, features and subset
artifacts. These roles do not imply independent retraining by every reviewer.

## Remaining non-experimental decisions

The reviewed demo head does not yet contain the raw-threshold corrections;
hold its integration until that exact correction is pushed and reviewed.
The click raw hard mask must use 0.1 (text 0.5), with raw and repair thresholds
distinguished in the visible UI and exported record. All demo examples must
remain seen-val and separate from formal results. A's existing parity evidence
is not a new independent replay by C in this review.

`main` merging and retained EBS/S3 cleanup remain team decisions after the
report is accepted. This writing task does not merge `main`, change the freeze
tag, run a demo/model or delete any resource. The group deadline remains 11/30.
