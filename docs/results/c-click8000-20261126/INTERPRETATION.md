# Interpretation of the click 8000-update downstream results

The updated main configuration improves the mean segmentation score slightly relative to historical PointNet++ 4000, but does not establish a broad downstream improvement. These comparisons use the original delivered probabilities after an independent 15-checkpoint / 825-array replay audit. No model was trained or inferred by the downstream script.

## Segmentation: distinguish mean ordering from paired evidence

Category-macro IoU is **55.292%** for PointNet++ 8000, **54.661%** for historical PointNet++ 4000, and **52.244%** for Point-SAM. The 8000-minus-4000 difference is **+0.631 percentage points**, with paired object interval **[-0.882, +1.953]**. The 8000-minus-Point-SAM difference is **+3.048 points**, with interval **[-2.184, +7.687]**. Both intervals cross zero: report the mean ordering, not a demonstrated paired advantage over either comparator.

Differences from smoothing (**+9.044 points**, interval [6.464, 11.381]) and the historical small network (**+5.033 points**, interval [3.299, 6.703]) are larger. These remain validation comparisons; they do not isolate architecture, training budget or host. Relative to historical PointNet++ 4000, recall rises from 76.253% to 78.538%, precision falls from 64.264% to 63.316%, and background point FPR rises from 7.961% to 8.538%.

Five category means increase relative to PointNet++ 4000: Bookcase +2.280, Chair +1.195, Lamp +1.216, Sofa +1.586 and Table +0.710 points. Mug decreases by 3.200 points. These are category mean differences, not category-specific significance claims.

## Editing: hard and soft weights behave differently

With hard selections, completion increases by 0.0252 (stretch) and 0.0254 (bend), while target NRMSE decreases by 0.0268 and 0.0276. However, background RMS/height increases by 0.00141 and 0.00260, respectively. Thus the improved target coverage has a measurable background-displacement cost; it should not be summarized as cleaner editing.

With soft weights, completion changes by less than 0.001 in either direction. Background RMS/height decreases by 0.00124 (stretch) and 0.00182 (bend), while mean target NRMSE increases by 0.00854 and 0.00828. The target-error difference intervals cross zero. This is a different trade-off, not the same effect as the hard-selection improvement.

| Operator / weights | New strict success | Difference from historical PN++ 4000 | Paired 95% object interval |
|---|---:|---:|---:|
| Stretch / hard | 6.340% | +0.526 pp | [-1.618, 2.777] pp |
| Stretch / soft | 7.018% | +1.192 pp | [-1.488, 4.172] pp |
| Bend / hard | 8.415% | +0.682 pp | [-1.558, 3.060] pp |
| Bend / soft | 7.022% | +2.341 pp | [0.497, 4.609] pp |

Only the soft-bend strict-success interval excludes zero among these four comparisons. It is an unadjusted, descriptive validation interval under post-hoc model selection; it is not evidence of a general increase in edit reliability. All strict success rates remain below 9%.

## Tolerance curves do not justify changing the criterion

All five tolerances (0.002, 0.005, 0.01, 0.02, 0.05 times height) remain reported. Differences from historical PointNet++ change sign at some intermediate tolerances: for example, stretch/hard is -0.940 points at 0.01, and bend/soft is -1.308 points at 0.01. There is no uniform dominance over the complete tolerance grid. Higher success at 0.05 describes a looser background condition, not progress under the original 0.002 condition. The original completion and target-NRMSE bounds are unchanged everywhere.

## Audit and interpretation boundaries

- All 920 target/operator GT controls match the historical controls and pass. The historical five-method continuous means/intervals and strict success means/intervals were reproduced to 1e-12; their records were not overwritten.
- The independent unit is one of 55 seen-validation objects, not a click target or seed. All intervals use 5000 category-stratified object draws, averaging targets and then seeds within an object before resampling. Seed SD remains separate; intervals do not include model/threshold-selection uncertainty and are not simultaneous confidence bands.
- The 8000 budget was adopted by the team after additional validation evidence, not by the earlier stopping rule. Cross-host historical comparisons cannot attribute the differences solely to extra updates. No saturation claim follows.
- A owns E7. This report neither replaces A's data-efficiency analysis nor changes text, the original E6 4000-vs-4000 backbone study, or any final-test procedure.
- Metrics describe point displacement. They do not verify mesh topology, connectivity, absence of collisions, or visual naturalness. Possible Point-SAM pretraining overlap remains unresolved at the checkpoint/object-ID level.

The complete numbers, category/object records, thresholds and all pairwise differences are retained in REPORT.md, summary.json and the four CSV files. The PNG figures use the same numerical tables. After visual inspection, only logarithmic minor-tick labels and interval captions were corrected; the original evaluator source is preserved as evaluation_script_snapshot.py.
