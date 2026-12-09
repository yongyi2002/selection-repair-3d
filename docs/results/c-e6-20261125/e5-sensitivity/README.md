# E5: continuous editing outcomes and background-tolerance sensitivity

**Exploratory seen-validation analysis, added after viewing the original results.** The original background criterion remains 0.002 times object height. No replacement tolerance is chosen.

The E5 interpretation now leads with continuous completion, target error and background error. In the hard click protocol, PointNet++ improves all three under both operators relative to the small network; the six paired intervals exclude zero in the favorable direction. Low strict-success rates do not negate these measured improvements. Both networks use real prompts and DINO.

## Hard-click continuous outcomes

Differences are PointNet++ minus small. Completion is measured relative to ideal 1; target NRMSE and background RMS are lower-is-better. Completion is bounded by 1 under these weights. Background values are percentages of object height; their differences are percentage points.

| Operator | Metric | Small | PointNet++ | Paired difference [95% object CI] |
|---|---|---:|---:|---|
| stretch | Completion | 0.721 | 0.770 | +0.049 [+0.023, +0.074] |
| stretch | Target NRMSE | 0.434 | 0.366 | -0.068 [-0.097, -0.038] |
| stretch | Background RMS / height (%) | 3.250 | 2.565 | -0.685 [-1.004, -0.355] |
| bend | Completion | 0.724 | 0.769 | +0.044 [+0.018, +0.070] |
| bend | Target NRMSE | 0.428 | 0.365 | -0.063 [-0.093, -0.033] |
| bend | Background RMS / height (%) | 5.037 | 3.890 | -1.146 [-1.588, -0.662] |

Text has more limited evidence. Of its six hard-selection continuous comparisons, only bend background RMS has a nonzero interval: -0.504 percentage points of height, CI [-0.966, -0.023]. The other five intervals include zero. This does not prove equality. All soft-weight outcomes, per-method intervals and category statistics are retained in the [full report](REPORT.md) and CSV files.

## Background tolerance: every method and every specified value

![All methods and tolerances, including hard and soft selections](background_tolerance_sensitivity.png)

[Vector PDF](background_tolerance_sensitivity.pdf). Shading shows pointwise 95% intervals, not simultaneous confidence bands. The x-axis is logarithmic and marked at every requested tolerance. Lines connect the five observed points; no intermediate experiment or extrapolation is implied. The dotted line marks the unchanged original 0.2% criterion.

Completion [0.8,1.2] and target NRMSE <=0.5 remain fixed while background RMS tolerance varies over {0.002,0.005,0.01,0.02,0.05} times height. Empty and invalid selections fail. A higher success rate at a looser tolerance reflects an easier acceptance rule, not new model behavior.

The complete hard-click comparison is shown below without selecting a tolerance:

| Background tolerance (% height) | Operator | Small success (%) | PointNet++ success (%) | Paired difference [95% CI], pp |
|---:|---|---:|---:|---|
| 0.2 | stretch | 6.675 | 5.815 | -0.860 [-5.113, +3.170] |
| 0.2 | bend | 8.165 | 7.734 | -0.432 [-4.715, +3.534] |
| 0.5 | stretch | 11.142 | 11.349 | +0.206 [-3.391, +3.813] |
| 0.5 | bend | 10.569 | 11.161 | +0.592 [-3.786, +4.384] |
| 1 | stretch | 16.930 | 20.588 | +3.658 [+1.317, +6.155] |
| 1 | bend | 14.034 | 17.010 | +2.976 [+0.050, +6.102] |
| 2 | stretch | 27.390 | 32.371 | +4.981 [+2.634, +7.542] |
| 2 | bend | 20.520 | 25.582 | +5.062 [+2.081, +8.172] |
| 5 | stretch | 39.376 | 51.718 | +12.341 [+6.805, +18.041] |
| 5 | bend | 33.269 | 44.824 | +11.555 [+7.560, +15.778] |

At 0.2% and 0.5%, both hard-click success differences have intervals crossing zero; at 1%, 2% and 5%, they favor PointNet++. The 1% bend lower bound is close to zero. These are unadjusted pointwise development intervals, and this pattern does not justify selecting one of those tolerances after seeing the results.

## Original strict success and the low-pass-rate regime

Every original success value and background-failure flag was checked record by record at tau=0.002. All 41,940 stored records (including deterministic-baseline copies) agree. The binary endpoint is retained and reported; it is not used as the sole judgment of editing benefits.

For hard click selections, original success is 6.675% versus 5.815% (stretch) and 8.165% versus 7.734% (bend), small versus PointNet++. Background is the most frequently failed condition. A lower mean background RMS need not imply more examples pass an extremely small cutoff: at the original cutoff, PointNet++ fails the background condition slightly more often even though its mean error is lower.

The low pass rates are consistent with a floor-limited endpoint, but this analysis does not establish that a floor effect alone causes confidence intervals to cross zero. Nor do such intervals establish equivalent editing quality. GT selection having zero background displacement verifies the reference/operator implementation, not that a predicted method is reliable.

## Statistical and reproducibility scope

All tables average targets within each object/seed, then seeds within object, before resampling objects within each category (5,000 draws). Category means receive equal weight. Three learned seeds do not become 165 independent objects; deterministic baselines are verified identical and counted once. There are 55 independent validation objects. Intervals condition on selected models, seeds and categories, with no multiplicity or model-selection correction.

The changed reporting emphasis and tolerance sweep are post-hoc. No masks, segmentation thresholds, edit operators or original source products were changed. No original point-cloud arrays, checkpoint inference, training, AWS resources or final test were used in this analysis. The metrics concern point displacements, not perceptual editing quality, topology or connectivity. Point-SAM retains its external-pretraining and input-interface limitations.

These findings support retaining the proposed small+DINO text and PointNet+++DINO click candidates for the 28 November team decision; they do not themselves finalize that decision or establish unseen-category generalization.

## Files and commands

- [Full continuous-metric tables](REPORT.md), [continuous.csv](continuous.csv), [paired.csv](paired.csv), [sensitivity.csv](sensitivity.csv).
- [Input and script hashes](provenance.json), [plot manifest](plot_manifest.json), [independent review](PEER_REVIEW.md).
- Full JSON/object statistics and validation logs are in the separately checksummed `c_e5_sensitivity_20261125.zip` on the [development Release](https://github.com/yongyi2002/selection-repair/releases/tag/c-yunxiang-e6-20261125). Prior archives are preserved.

Extract the earlier `c_yunxiang_followup_20261125.zip` to obtain `e5_previous/` and `pointnet2_e5/`. Run from the updated repository (new output directories required):

```bash
python scripts/analyze_c_e5_sensitivity.py \
  --baseline /path/to/extracted_followup/e5_previous \
  --followup /path/to/extracted_followup/pointnet2_e5 \
  --output /path/to/new/e5_sensitivity

python scripts/plot_c_e5_sensitivity.py \
  --summary /path/to/new/e5_sensitivity/summary.json \
  --output /path/to/new/e5_sensitivity_figures
```

The analyzer only needs the two original summaries and 12 saved per-target JSON files. Their hashes are recorded. It checks the original tau and all prior continuous/pairwise summaries before generating the additional analysis.
