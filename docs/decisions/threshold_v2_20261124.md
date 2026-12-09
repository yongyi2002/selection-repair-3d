# Frozen threshold selection decision — 2026-11-24

Approved by the team through Xinyi before v2 pilot inference. This record freezes
threshold selection only; query-table approval remains a separate prerequisite.
The shared configs/threshold_rules_v2.json addition is explicitly approved and
recorded in docs/decisions.md. No GT, split, B/C code, or schema changes are made.

Reference: released v1 GPU bulk500 objects, complete v1 configuration (tiny,
ViT-B, original query names). Use the original six tuning and 24 confirmation
objects, all seen train, with exactly 95 confirmation text targets. Reference
file hashes and the original pilot plan are bound in the rules JSON.

Candidates: 0.25, 0.30, 0.35, with box and text thresholds changed together.
Keep context__non_enclosing__quality and box-filter parameters 0.9 and 0.5.
On six tuning objects, require object-macro IoU >= v1 - 0.01 and hard collision
count <= v1. Rank by object-macro IoU minus hard collision target fraction.
Differences strictly below 0.005 are ties; choose the lowest threshold among
those within that distance of the best score. No empty-target gate is applied
to the six tuning objects.

Confirm the chosen threshold exactly once on the fixed 24 objects / 95 targets:
- Object-macro IoU >= v1 - 0.01.
- Hard collision target count <= v1 count + 2.
- Near collision target count <= v1 count + 2.
- B (formal): absolute empty-target count <= 1 on these 24 objects only.
- A (supplementary): empty-target count <= v1 count + 2 on these 24 objects only.
  A does not participate in eligibility, ranking, acceptance, or fallback.

The original hard collision ceiling of 50% and all original 30-object gates,
including timing, remain required. Near collisions use mask IoU >= 0.95 and
visible soft MAE <= 0.01, excluding pairs with identical GT masks. Counts refer
to unique affected targets, not collision pairs. Empty means no probability
above 0.5 in the lifted logit prompt; retain all targets in the denominator.

This supersedes the earlier mandatory five-percentage-point near-collision
improvement, which was designed for the prior strategy ablation. These are
engineering acceptance tolerances, not a statistical non-inferiority test.

If no candidate is eligible or any formal confirmation/original gate fails,
retain complete v1: tiny + ViT-B + original queries + original v1 data. Do not
choose a runner-up or combine v1 models with unvalidated new query names.
Passing only A and failing B is a failure. Passing the pilot does not itself
launch bulk inference or authorize spending.

This decision uses no held-out test semantic results. Query review is restricted
to train previews. Run same-backend v1 regression before v2 pilot, only after
query approval, model provenance, environment and execution prerequisites hold.
