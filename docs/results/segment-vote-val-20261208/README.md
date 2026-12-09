# Segment-then-vote baseline on seen-val (post-freeze supplementary analysis)

This baseline asks whether a fixed 3D segmentation plus the raw prompt is enough to
complete a selection, without learning. It was added after the frozen test and runs
on **seen-val only**. No test array was decoded or evaluated, no frozen setting changed, and these
numbers are not part of the preregistered test results.

## Method

1. Segment each object's 2048 sampled points into pieces.
2. For each prompt target, score every piece by the mean raw prompt probability
   of its **visible** points. A piece with no visible points scores 0, so unseen
   points count as unknown rather than as negative votes, as in smoothing.
3. Every point takes its piece's score; one output threshold turns scores into a mask.

The geometric vote uses the same point cloud, raw lifted probabilities, and visibility channels as repair, but does not use its DINO features. The oracle additionally receives GT instance masks.

Two segmentations:

- **Geometric (`segvote`)**: region growing on the 16-nearest-neighbor graph using
  points only. An edge is kept when the two estimated normals differ by at most
  `max_angle` and both endpoints are flat (surface variation at most
  `max_curvature`). The curvature test stops two faces meeting at a crease from
  leaking into one piece. Pieces under 8 points join the adjacent piece they touch most.
- **Oracle (`segvote_oracle`)**: one piece per ground-truth instance mask plus one
  piece for uncovered points. It uses ground truth and is a diagnostic reference, not a deployable baseline or a strict upper bound. The fixed voting rule can still miss or overselect a complete GT segment.

## Parameter and threshold selection

- `max_angle` and `max_curvature` were chosen on the **290 seen-train objects**
  from {10, 20, 30, 45} degrees × {0.02, 0.05, 0.1}, maximizing the mean over
  both protocols of the best-threshold category-macro IoU. The choice is 10 degrees
  and 0.1: the angle is at the grid's lower boundary and curvature at its upper boundary. These settings are retained without expanding either grid. Ten of the twelve
  settings score between 38.8 and 40.4 percent; only the two coarsest fall below
  ([angle_selection_train.json](angle_selection_train.json)).
- The output threshold of every deterministic method (raw, smooth16 and both
  segment votes) is chosen on seen-val from {0.1, ..., 0.7} with the same rule and
  tie break as `srepair.eval.calibrate`. These are in-sample development estimates.
- Repair models keep each seed's saved validation threshold.

## Results (seen-val, category-macro IoU, %)

55 objects; 239 text targets and 460 click targets.

| Method | Text | Click | Threshold (text / click) |
|---|---:|---:|---|
| Raw prompt | 35.04 | 31.15 | 0.5 / 0.1 |
| Smooth16 | 38.53 | 46.25 | 0.5 / 0.3 |
| Segment vote, geometric | 38.40 | 42.84 | 0.5 / 0.3 |
| Repair, frozen main (3-seed mean) | 42.51 | 55.29 | per seed |
| Segment vote, oracle (uses GT) | 49.33 | 65.97 | 0.6 / 0.4 |

Paired differences (percentage points) with 95% stratified object bootstrap intervals
(5,000 draws; repair seeds averaged within objects first):

| Comparison | Text | Click |
|---|---|---|
| Geometric vote − raw | +3.36 [+1.54, +5.33] | +11.69 [+9.25, +14.17] |
| Geometric vote − Smooth16 | −0.13 [−1.57, +1.33] | −3.40 [−5.58, −1.28] |
| Repair − geometric vote | +4.11 [+0.86, +7.34] | +12.45 [+9.68, +15.12] |
| Oracle vote − repair | +6.82 [+3.70, +9.71] | +10.67 [+6.96, +14.68] |

All rows are in [comparison_val.json](comparison_val.json), including per-category
means and threshold scans.

**Reproduction check.** Raw and smoothing reproduce the recorded seen-val values
(35.04/31.15 and 38.53/46.25, `docs/decisions.md`) and their registered thresholds
(`docs/seed_registry.md`). Each repair seed matches the value saved in its own
`results.json`; the text three-seed mean matches the recorded 42.51. The click
model here is the final 8,000-update model, so its value differs from the earlier
50.26 recorded for the small-network 4,000-update model.

## Reading the result

- This geometric vote improves over raw by 3.36/11.69 pp (text/click). Its text
  mean is close to Smooth16 (difference -0.13 pp, interval spanning zero), while
  click is lower by 3.40 pp. This is not an equivalence test.
- The repair pipeline exceeds this specific geometric vote by 4.11/12.45 pp.
  Other segmentation methods and learning-only explanations are not isolated by
  this contrast, since the final repair pipeline also uses DINO features.
- The geometric partition has median 45 pieces, versus median 8 oracle pieces;
  this is a granularity diagnostic, not a causal demonstration of the error source.
- Oracle voting has higher aggregate means than repair by 6.82/10.67 pp. It is
  not a strict upper bound: on text Lamp, its saved mean is 40.67%, below geometric
  voting (43.70%) and repair (42.87%). The result motivates studying boundaries,
  granularity and voting together; it does not identify where most residual
  error originates.
- Category sizes are small (5 to 14 objects), so per-category differences in the
  JSON are descriptive only.

## Not covered

- A learned class-agnostic 3D part segmenter (for example PartField or SAMPart3D)
  would be an additional comparison. It needs external weights and was not run;
  no ordering relative to the geometric or oracle row is assumed.
- Mesh connectivity was not used: the source meshes are assembled from part meshes,
  so their connected components would leak ground-truth part structure.
- The unseen categories (Bed, Guitar) exist only in the test split, so this
  analysis cannot say whether segmentation generalizes better to unseen categories.

## Reproduce

From the repository root, with the v2.1 objects and the main-model run folders:

```bash
PYTHONPATH=src python scripts/run_segment_vote.py select-angle --objects OBJ --output OUT/angle_selection.json
PYTHONPATH=src python scripts/run_segment_vote.py predict --objects OBJ --output OUT/segvote --max-angle 10 --max-curvature 0.1
PYTHONPATH=src python scripts/run_segment_vote.py predict --objects OBJ --output OUT/segvote_oracle --oracle
PYTHONPATH=src python scripts/compare_segment_vote_val.py --objects OBJ --segvote OUT/segvote --oracle OUT/segvote_oracle --repair-text TEXT_RUNS --repair-click CLICK_RUNS --output OUT/comparison
```

`TEXT_RUNS` holds `seed0` to `seed2` of the text main model (small + DINO, 4,000
updates) and `CLICK_RUNS` those of the click main model (PointNet++ + DINO, 8,000
updates). On a laptop CPU the train selection takes about 40 seconds and each
seen-val prediction pass about 1 second.
