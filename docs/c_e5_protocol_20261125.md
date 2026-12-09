# C controlled-edit protocol used for the B main-model evaluation

Recorded on 2026-11-25, before running the imported B main probabilities through
E5. This records reuse of the existing protocol. It is **not a retrospective
preregistration**: C has already inspected the raw, smoothing and Point-SAM
baseline results under these operators and criteria. No operator or success
criterion is being selected from the B main-model edit results.

## Inputs and operators

- Use the same 55 seen-category validation objects, 239 text-set targets and
  460 click-instance targets. Do not read final-test target arrays.
- All methods use the existing 2,048 points in the same stored order. Text and
  click are separate tasks; each main model has seeds 0, 1 and 2.
- The canonical up axis is Y. For each object, the pivot is the bounding-box
  center in X/Z at the minimum Y. Its height is max(Y)-min(Y).
- Stretch: scale the axial Y coordinate about this pivot by 1.2.
- Bend: rotate each point about Z by 20 degrees times its clipped axial
  progress along Y; the span is the object height. This is the existing
  position-dependent rotation proxy, not an ARAP deformation.
- Compute the transformed positions once from the original object. Operators,
  pivot, span and amplitude never depend on a predicted or GT selection.
- Apply `x_new = x + w * (T(x) - x)`. Soft weights are the saved probabilities;
  hard weights use `probability >= recorded_threshold`. Do not alter scores.

## Success and failures

The unchanged spec criteria must all hold:

1. Target displacement completion in [0.8, 1.2]. Completion is the target
   actual displacement projected onto the reference displacement, divided by
   reference target displacement energy.
2. Target displacement NRMSE <= 0.5, normalized by the GT-reference target RMS.
3. Non-target displacement RMS <= 0.002 times original object height.

Report the continuous errors, completion, success, failed individual checks,
and empty selections. A valid empty predicted selection has completion zero
and remains an edit failure in the denominator. It must not be excluded for
being empty. Empty GT, zero height or negligible reference target displacement
are separately recorded as invalid/degenerate based only on GT and operator;
they are not method successes. Empty background has RMS zero.

GT weights provide an implementation correctness control and should pass every
valid case. Passing GT controls is not evidence that a predicted method works.
Several targets and two operators on one object are not independent objects.

## Thresholds and comparisons

The primary development table gives every method the same seven threshold
candidates [.1,.2,.3,.4,.5,.6,.7], selected on identity seen-val category-macro
IoU using B's exact tie key: highest IoU, closest to .5, then lower threshold.
The deterministic baseline scan is already recorded in
`outputs/c_threshold_audit`. Its selections are:

| Protocol | Raw | 16-neighbor smoothing | Point-SAM |
|---|---:|---:|---:|
| Text | .5 | .5 | .5 |
| Click | .1 | .3 | .7 |

The B main-model thresholds are preserved per seed: text [.2,.3,.3], click
[.4,.2,.4]. The supplementary table gives every method threshold .5. Hard-edit
weights follow these thresholds; soft-edit weights are identical between the
two tables. The already selected Point-SAM text mask adapter remains fixed;
there is no new adapter search.

## Aggregation and interpretation

Average targets within each object. Average the three training seeds per
object, then average objects within categories and categories equally. Use
5,000 category-stratified paired-object bootstrap draws on the original 55
objects; do not turn three seeds into 165 independent objects. Report seed
spread separately. Analyze stretch and bend separately.

These are repeatedly tuned validation comparisons, not final generalization
claims. Bootstrap intervals condition on the chosen methods and thresholds;
they do not remove model/threshold-selection optimism. Training provenance and
missing or subsequently checked checkpoint/PCA artifacts are disclosed by the
handoff audit; this evaluation itself consumes saved probabilities.

The metrics measure selection omissions and unintended point displacement.
They do not establish topology, connectivity, collision freedom, visually
natural deformation or calibrated probability meaning. Mesh figures use the
same point-to-vertex transfer for every method and are illustrations only.
