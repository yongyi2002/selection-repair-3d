# Post-freeze exploration on seen val — 2026-11-27

**Status: exploratory, not confirmatory.** All work here happened after the
`freeze-2026-11-28` test results were seen. It uses only the 55 seen-val
objects and the saved val predictions of the frozen main models (text B01,
click B02, three seeds each). Nothing was trained, no threshold, PCA or model
of the frozen test inventory changed, and no test array was read. Seen val was
already used for threshold selection, so these numbers are optimistic
development evidence. They must not be reported as test results or merged into
the frozen tables.

Aggregation follows the frozen convention unless stated: targets are averaged
within objects, the three seeds within objects, objects within categories and
categories equally. Intervals use 3,000 to 5,000 within-category object
bootstrap draws with the trained seeds fixed.

## 1. Drag editing with structure-preserving editors

Question: does selection repair still help, and is the LBS trade-off (better
target completion, more background displacement) still present, when the fixed
LBS proxy is replaced by an editor that preserves local structure?

Setup ([script](../../../scripts/post_freeze/drag_eval.py)):

- Edit: translate the selected points by 10% of object height along +x or +y.
- LBS: selected points move, nothing else does.
- ARAP / ASAP: selected points are the handle; unselected points farther than
  15% of object height from the selection are fixed; the ring in between is
  solved by as-rigid-as-possible (ARAP) or as-similar-as-possible (ASAP)
  energy on a symmetric 8-NN graph, 20 alternating iterations.
- Masks: GT, raw prompt at the registered raw-baseline threshold (click 0.1,
  text 0.5) and the repaired prediction at each seed's frozen threshold.
- Reference: the same editor run with the GT mask. Error is the RMS distance
  to that reference in units of the drag length, split into GT-target points
  and background points. Lower is better.

Results ([summary](drag_summary.txt), [rows](drag_val_rows.json), both
directions pooled):

| Protocol | Editor | Part | Raw | Repaired | Repaired − raw | 95% interval |
|---|---|---|---:|---:|---:|---|
| Click | LBS | target | 0.752 | 0.356 | −0.395 | [−0.435, −0.356] |
| Click | LBS | background | 0.180 | 0.231 | +0.051 | [+0.017, +0.084] |
| Click | ARAP | target | 0.271 | 0.183 | −0.088 | [−0.130, −0.042] |
| Click | ARAP | background | 0.326 | 0.222 | −0.104 | [−0.145, −0.064] |
| Click | ASAP | target | 0.269 | 0.181 | −0.088 | [−0.131, −0.043] |
| Click | ASAP | background | 0.328 | 0.223 | −0.105 | [−0.145, −0.064] |
| Text | LBS | target | 0.592 | 0.458 | −0.134 | [−0.169, −0.099] |
| Text | LBS | background | 0.426 | 0.449 | +0.022 | [−0.009, +0.054] |
| Text | ARAP | target | 0.227 | 0.197 | −0.030 | [−0.062, +0.002] |
| Text | ARAP | background | 0.516 | 0.490 | −0.026 | [−0.055, +0.002] |
| Text | ASAP | target | 0.226 | 0.196 | −0.030 | [−0.062, +0.001] |
| Text | ASAP | background | 0.519 | 0.493 | −0.025 | [−0.053, +0.004] |

The +x and +y drags give the same pattern separately.

Observations:

- Under LBS, repair reduces click target error and increases background
  error, matching the frozen E5 trade-off. Under ARAP, repaired click masks
  reduce both target and background error; neither interval contains zero.
- ARAP lowers target error for every mask, because the free ring carries
  nearby unselected target points along with the handle. The editor itself
  compensates for part of an incomplete selection.
- Text changes under ARAP are small, with intervals reaching zero.
- ASAP matches ARAP here: a pure translation leaves little room for scaling.

Limits: one drag length and one ring radius, without sensitivity analysis.
Errors are relative to each editor's own GT reference, so magnitudes are not
comparable across editors; ARAP's larger background values partly reflect a
reference whose ring also moves. Point clouds only; no mesh connectivity,
collision or naturalness claim.

Timing on this hardware (NumPy/SciPy, CPU, one train chair, one leg dragged):
about 4 ms per ARAP iteration on 2,048 points, about 50 ms for ten iterations
including factorization, and about 0.66 s for ten iterations on a 39k-vertex
mesh. With almost no anchors, ARAP reaches zero energy by translating the whole
object rigidly, so constraint design dominates the outcome. The full val run
took 1,226 s.

## 2. Blending raw prompt and repair

Question: can `alpha * raw + (1 - alpha) * repaired` recover cases where repair
over-completes an already accurate prompt?

Setup ([script](../../../scripts/post_freeze/blend_val.py)): seen val split into
two category-stratified halves by object-ID hash. Alpha (0 to 1, step 0.1) and
one threshold (official grid 0.1 to 0.7) are selected on one half and reported
on the other, then swapped. The script first reproduces the saved seed-0
selection values exactly (text 0.416541 at 0.2, click 0.556034 at 0.4).

Results ([output](blend_val.txt), [JSON](blend_val.json)): held-out blend minus
frozen repair is −0.09 pp for text [−0.43, +0.27] and −0.03 pp for click
[−0.23, +0.17]. Selected alphas are 0 to 0.2.

Per-target headroom ([script](../../../scripts/post_freeze/blend_gate.py),
[output](blend_gate.txt)): choosing raw or repaired per target with GT, an upper
bound and not a method, would add 2.74 pp (text) and 1.42 pp (click). Raw beats
repair by more than 0.02 IoU in 22.6% of text and 12.3% of click target-seed
rows. Four GT-free signals separate those rows near chance for text (AUC 0.45
to 0.55); for click, low repaired confidence gives AUC 0.71.

Conclusion: post-hoc blending does not help, and the remaining headroom is
small and hard to detect without GT.

## 3. Composition of repaired click errors

Question: how much of the click error comes from confusing repeated parts with
the same name ([script](../../../scripts/post_freeze/repeat_parts.py),
[output](click_error_composition.txt))?

- 72% of click target-seed rows are parts that share a name with another part
  of the same object (legs, shelves, cushions).
- On those, 7.0% of the repaired selection lies on a same-name sibling (raw
  prompt 6.1%); 10% of such rows exceed 25%.
- Union-normalized error share of repaired click masks: missed target points
  30%, extra points on same-name siblings 9%, extra points on other parts 62%.

Conclusion: adding the click location as an explicit input targets the 9% share
most directly. The dominant error is extra selection on other parts.

## Reproduction

```bash
python -I scripts/post_freeze/drag_eval.py --repo . --objects DATA/objects --output drag_val_rows.json
python -I scripts/post_freeze/drag_summary.py drag_val_rows.json
python -I scripts/post_freeze/blend_val.py . DATA/objects blend_val.json
python -I scripts/post_freeze/blend_gate.py . DATA/objects
python -I scripts/post_freeze/repeat_parts.py . DATA/objects
```

`DATA/objects` is the accepted simulator v2.1 object folder. The run
directories listed in `docs/seed_registry_b_models.json` must be present with
their `val/identity` predictions. `drag_val_rows.json` has SHA-256
`d348c640546906a4ca088efb12641eea2565a4c5516622462b943d7ec4ce9b3c`.
