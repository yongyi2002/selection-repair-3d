# Follow-up interpretation checks — 25 November 2026

Read-only review of existing outputs. No retraining, new inference, threshold-grid expansion, new confidence intervals or final-test evaluation was performed. Existing reports and result snapshots were not changed.

The source is `outputs/c_e6_review_20261125/comparison.json`, SHA-256 `25fbfa15820c4eb97f910acca518493f00d00fe83f4da6b359cf91b1ff9adab1`, checked against the three relevant runs' original `results.json`, `config.json` and `val/identity/metrics.json`. Their result-file hashes match the analysis provenance. B's correction was read directly from local Git commit `33981dc23966c8699da837ffc5f9f03278e7fb1e`, `docs/decisions.md`, lines 562–632.

## 1. Lower-bound thresholds and the observed operating point

All three runs below are PointNet++, click protocol, raw inputs, no DINO, evaluated on the same real validation prompts. Values are category-macro percentages at each run's frozen threshold.

| Training arm | Seed | Threshold | IoU % | Precision % | Recall % | IoU advantage over threshold 0.2, pp |
|---|---:|---:|---:|---:|---:|---:|
| Simulated prompts | 0 | 0.1 | 47.580268 | 54.032567 | 88.847597 | 0.316020 |
| Simulated prompts | 1 | 0.1 | 49.474223 | 56.881627 | 86.177436 | 0.053609 |
| Real prompts | 1 | 0.1 | 49.213796 | 54.800010 | 88.458471 | 0.181234 |

The saved grids are exactly `{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7}`. In each case 0.1 is the unique best observed candidate; it is also the grid's lower boundary. This is not evidence that an untested threshold below 0.1 would improve IoU. The small differences from 0.2, particularly 0.054 pp for simulated seed 1, also caution against assigning a strong substantive meaning to the exact selected value.

High recall alongside more moderate precision is consistent with a coverage-heavy operating point and greater false-positive inclusion. It does not establish a probability-calibration defect, an exact mask-area increase, or the same behavior on every object. Category-macro precision and recall cannot be converted into an average area ratio by dividing their aggregate means. Keep the original grid and frozen thresholds; any broader search would be a separately registered development experiment rather than a retrospective replacement of this result.

Report-ready paragraph:

> Three no-DINO PointNet++ click runs selected the lowest permitted threshold, 0.1, with category-macro recall of 86.18–88.85% and precision of 54.03–56.88%. These operating points favor coverage over selectivity, but the boundary optimum only identifies the best tested candidate; it does not establish that lower thresholds would improve IoU. We retain the preregistered grid and report this limitation without extending the search after observing validation results.

## 2. The text expansion comparison must identify both models

The often-quoted precision decrease of approximately 6.6 pp and recall increase of 15.2 pp compares **PointNet++ with B's small network, both trained on simulated prompts without DINO**. It does not compare simulated training with real training.

| Text model, simulated training, no DINO | IoU % | Precision % | Recall % |
|---|---:|---:|---:|
| B small network | 38.257339 | 48.961393 | 65.125191 |
| PointNet++ | 37.671984 | 42.384610 | 80.335736 |
| PointNet++ minus B, pp | -0.585355 | -6.576783 | +15.210545 |

These are three-seed means with each run's own frozen validation-selected threshold. The pattern suggests increased coverage accompanied by more false positives, not improved IoU. It is an operating-point comparison between different-capacity networks, not an isolated causal claim about architecture.

For the distinct **within-PointNet++ source comparison**, simulated minus real training, both without DINO, the text differences are **-4.428214 pp IoU, -9.043854 pp precision and +11.876782 pp recall**. Do not substitute the 6.6/15.2 numbers for this comparison.

Report-ready paragraph:

> Under simulated-prompt training without DINO, PointNet++ has 6.58 pp lower precision and 15.21 pp higher recall than B's small network on real text prompts, while IoU decreases by 0.59 pp. This is consistent with broader but less selective predictions. The separate within-PointNet++ comparison of simulated versus real training gives -9.04 pp precision and +11.88 pp recall; these are different contrasts and should not be conflated.

## 3. DINO without Mug: the recomputation agrees with B's narrowed claim

For each B small-network arm, first average the three seeds within each category, then average the five remaining categories equally. This is a descriptive sensitivity analysis over Bookcase, Chair, Lamp, Sofa and Table, comprising 50 objects. It is not an object-weighted mean, a new primary metric or a new held-out evaluation.

| Protocol | Real/raw/DINO IoU %, excluding Mug | Real/raw/no-DINO IoU %, excluding Mug | DINO minus no DINO, pp |
|---|---:|---:|---:|
| Text | 35.697133 | 36.423162 | -0.726029 |
| Click | 44.154022 | 43.794332 | +0.359690 |

B's commit 33981dc reports rounded text cells of 35.70 and 36.42; subtracting those displayed values gives -0.72 pp. Subtracting the unrounded results gives **-0.726029 pp**, conventionally **-0.73 pp** to two decimals. This is a rounding distinction, not a conflicting experiment. The click result rounds to **+0.36 pp** under either presentation.

Report-ready paragraph:

> The small network's raw-input DINO gain is category-dependent. After excluding Mug and re-averaging the other five categories equally, DINO changes text IoU by -0.726 pp and click IoU by only +0.360 pp. This agrees with B's revised interpretation that the headline category-macro gain is concentrated in Mug; the full six-category metric remains primary, with the exclusion analysis reported only as a descriptive diagnostic.

## 4. Protocol and comparison limits

Text remains the primary protocol. The PointNet++ click result is a development finding for the team's 28 November configuration decision, not an automatic promotion to the final main method. Both model/configuration inspection and per-run threshold selection used the same 55 validation objects, so their reported intervals do not remove validation-selection optimism or establish final-test generalization.

PointNet++ with real prompts and DINO has click mean IoU **54.660630%**. The existing calibrated Point-SAM baseline has **52.243792%**, a mean difference of **+2.416838 pp**. This establishes only the observed mean ordering. The saved Point-SAM paired interval compares **B's small main model** with Point-SAM, not PointNet++ with Point-SAM; it cannot be transferred to this comparison. No new PointNet++–Point-SAM interval was computed for this note.

Report-ready paragraph:

> Text remains our primary protocol, while the PointNet++ click variant is considered at the 28 November configuration freeze. Its 54.66% mean click IoU exceeds Point-SAM's observed 52.24% mean, but we report this as a descriptive ranking, not a statistically supported paired superiority claim: the corresponding PointNet++–Point-SAM interval has not been computed. Repeated validation inspection and threshold selection remain limitations of all resulting configuration choices.
