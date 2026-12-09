# C/E6: PointNet++ selection-repair results

**Complete seen-validation development study; no final-test evaluation.**

All 18 registered PointNet++ runs completed 4,000 updates from random initialization on AWS CPU instances. The 18 corresponding B small-network runs are reused references, not newly retrained models. Every export was independently rescored against the original 55 seen-validation objects, including all frozen threshold candidates.

The main finding depends on the protocol. With real prompts and DINO, PointNet++ improves click IoU, while the corresponding text comparison shows no clear gain. These are observations on a repeatedly inspected development set, not confirmatory final-test claims.

[Review follow-up: source audit, all 36 checkpoint replays, and PointNet++ E5](followup/README.md). Text remains the primary protocol; the click main-model choice awaits the 28 November team freeze.

## Backbone comparisons

| Protocol | Training arm | B small IoU (%) | PointNet++ IoU (%) | Difference (pp) | Paired 95% object interval (pp) |
|---|---|---:|---:|---:|---|
| text | real + DINO | 42.506 | 42.269 | -0.237 | [-1.643, 1.052] |
| text | real, no DINO | 39.744 | 42.100 | +2.356 | [0.527, 4.108] |
| text | simulated, no DINO | 38.257 | 37.672 | -0.585 | [-2.222, 1.075] |
| click | real + DINO | 50.259 | 54.661 | +4.402 | [3.454, 5.307] |
| click | real, no DINO | 47.992 | 48.831 | +0.839 | [-0.616, 2.306] |
| click | simulated, no DINO | 47.910 | 48.622 | +0.712 | [-0.416, 1.833] |

![All six registered backbone comparisons.](../../figures/c_e6_20261125_backbone.png)

## DINO and training-prompt source

The complete eight within-backbone input comparisons are retained in the figure and CSV/JSON. No contrast is selected for publication based on its sign. Real-versus-simulated comparisons keep DINO absent and evaluate both models on real validation prompts.

![All eight registered feature and prompt-source comparisons.](../../figures/c_e6_20261125_inputs.png)

## Files and artifacts

- [Compact machine-readable results](results.json): twelve groups, fourteen contrasts, seed scores, category summaries and statistical scope.
- [Every model run](per_run.csv): both backbones, seeds, frozen thresholds, metrics, parameters and recorded runtime.
- [All paired contrasts](comparisons.csv): raw fractional differences and unadjusted intervals; multiply by 100 for percentage points.
- [Reproduction guide](REPRODUCE.md) and [asset/checksum index](ASSETS.json).
- [Detailed interpretation](../../c_e6_results_20261125.md) and [Point-SAM pretraining-source audit](../../c_pointsam_pretraining_audit_20261125.md).

Download the two packages and their SHA256 sidecars from the [development release](https://github.com/yongyi2002/selection-repair/releases/tag/c-yunxiang-e6-20261125). [ASSETS.json](ASSETS.json) records each expected filename, byte size, download location and checksum.

The release is split into a model ZIP and a clean report/evidence ZIP, each with a SHA256 sidecar. The report ZIP preserves a frozen implementation/delivery snapshot associated with this study at `1dd6aba3f54706c608a24605620b1c34a9d8373f`. It includes post-training reporting/audit changes: scientific model source is bound by per-run `audit.model_code_sha256`, not by a claim that the entire snapshot was the training-start commit or current remote HEAD. Original datasets and B reference weights are not redistributed.

## How to read the numbers

Metrics average targets within each object, objects within each category, and then categories equally. Seeds 0, 1 and 2 are averaged per object before 5,000 category-stratified paired-object bootstrap draws. Three seeds do not create extra independent objects. Seed SD is separate from the object interval.

- Each run keeps its own validation-selected threshold from 0.1–0.7. Intervals condition on selected settings and do not correct selection optimism.
- All fourteen comparisons are reported without multiplicity adjustment. An interval crossing zero is not evidence of equivalence.
- Models are not parameter matched; architecture, capacity and compute are not isolated. Timers from different hosts do not establish a fair speed comparison.
- E5 continuous metrics support PointNet++ click improvements in target completion, target error and background error. The unchanged strict-success endpoint remains low; see the [continuous-metric and sensitivity report](e5-sensitivity/README.md) for paired intervals and all five exploratory tolerances.
- CPU results do not establish GPU speed or hardware/precision equivalence. No final-test arrays were evaluated.
- Original probability/GT rescoring and the subsequent actual 36-checkpoint inference replay are separate audits. The replay records one threshold-crossing point and small cross-environment probability differences. Neither independently repeats training.

Three no-DINO PointNet++ click runs selected the grid lower bound 0.1, with recall 86.18–88.85% and precision 54.03–56.88%. The grid is not expanded after inspection. Full operating-point and comparison details are in the [follow-up](followup/INTERPRETATION.md).
