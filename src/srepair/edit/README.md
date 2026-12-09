# C's revision-4 drag comparators and lambda selection

This package implements C's part of the separately confirmed post-freeze
extension (`e8d0b5a`). It changes nothing under `srepair.model` and does not
train an editing network or authorize another original-test run.

## Numerical implementation

`_frozen_drag_solver.py` is a byte-identical copy of the registered teacher
solver (`a6aff08819df3d729abbc6cc2cff64c61ee489d42d371469809b5745a75b701a`).
It is imported for its graph and hard solver; its historical exploratory CLI
is not the registered controller. All public comparators preserve point order,
use the exact symmetric 8-NN graph and clamp the same sampled control indices.

```python
from srepair.edit.c_comparators import (
    prepare_graph, lbs_drag, hard_arap_drag, prepare_soft_arap,
)

graph = prepare_graph(points)  # copies float64 geometry, no GT
lbs = lbs_drag(graph, repaired_probabilities, controls, drag, repair_threshold)
hard_raw = hard_arap_drag(graph, raw_probabilities, controls, drag, 0.1)
hard_repair = hard_arap_drag(
    graph, repaired_probabilities, controls, drag, repair_threshold,
)
soft_context = prepare_soft_arap(
    graph, repaired_probabilities, controls, frozen_lambda_h, frozen_lambda_a,
)
soft = soft_context.solve(drag)
soft.positions       # absolute float64 (N,3), not displacement
soft.diagnostics     # constraints, iterations and cache information
```

`repair_threshold` comes from the relevant frozen B02 seed: 0.4/0.3/0.2.
Soft ARAP never thresholds its probabilities. Obtain `frozen_lambda_h/a` from
the completed selection `FREEZE.json`, not from a default or per-target fit.
No real pair is frozen merely by installing this package.

Hard anchors use distance to the base mask alone, excluding control points
from the distance-support set. Empty masks anchor every noncontrol. No anchors
cause whole-object translation; otherwise unconstrained components keep their
original pose as a counted identity gauge. No numerical failure is silently
converted into a deleted row.

For soft ARAP, the coefficient convention is fixed in `ENERGY_CONVENTION`:
one half of the symmetric-oriented-edge squared ARAP residual sum, plus the
two specified lambda-weighted positional penalties. The global matrix is
`L + diag(lambda_h*p + lambda_a*(1-p))`. Exactly 20 local/global iterations
are used whenever free variables exist; there is no adaptive early stopping
or similarity scaling. LU factorization can be reused across 16 drags, while
each solve restarts from original geometry with only the hard controls moved.

## Metrics and aggregation

`c_metrics.evaluate_drag` accepts absolute predicted/reference coordinates and
reports the balanced target/background RMS error normalized by drag length,
target error, background error, signed completion, absolute completion
deviation, far-background motion, local distortion and optional control
diagnostics. Distortion counts undirected background/background edges once,
with the fixed `1e-8*h` length floor. Zero post-clamp control error is an
implementation check, not learned control accuracy.

`aggregate_records` requires complete drag/target/repair-seed/editing-seed
coverage and the common valid population. It averages drags, targets, repair
seeds, editing seeds, objects within category, then categories equally. It does
not bootstrap or treat seeds/drags as independent objects.

## Val-only selection controller

`c_select_lambda prepare` first binds metadata and SHA-256 identities; no arrays
are opened. It requires C's independently checked seen-val reference acceptance,
the exact original 55 seen-val IDs, confirmed reference/solver identities and
the three original B02 native probability exports. A train-only package or
held-out object list is rejected.

```bash
PYTHONPATH=src python -m srepair.edit.c_select_lambda prepare \
  --manifest PATH/TO/bulk500.json --objects PATH/TO/objects \
  --reference-root PATH/TO/edit_teacher_val_v4 \
  --reference-acceptance PATH/TO/C_ACCEPTANCE.json \
  --runs-json PATH/TO/b02_run_paths.json --registry docs/seed_registry_b_models.json \
  --workers 8 --plan PATH/TO/new_plan.json
```

The run-path JSON maps keys `"0"`, `"1"`, `"2"` to original run directories,
each containing checkpoint/PCA/config/audit/results and `val/identity/` files.
No model forward is performed; checkpoint/PCA identities are verified by hash.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=src \
  python -m srepair.edit.c_select_lambda run \
  --plan PATH/TO/new_plan.json --output PATH/TO/new_selection_output
```

The controller revalidates the plan, executes all nine lambda pairs on all
three frozen repair-input seeds and all 16 drags of common-valid targets, and
saves every candidate's metrics and timing. One global pair is selected on
category-macro balanced error; values within `1e-4` of the minimum use ascending
lexicographic `(lambda_h, lambda_a)`. Source/input bytes are checked again before
atomic `FREEZE.json`. Failures remain recorded and no lambda is frozen for an
incomplete batch. An explicitly requested identical-plan resume checks saved
row coverage and hashes; completed selection is immutable.

The selected pair is shared by the primary comparator and Network B's residual
inputs. Runtime of Network B later includes its soft-ARAP stage; cached
preprocessing is reported separately. A new-held-out list and deduplication
freeze remain necessary before editing-network training.

## Verification scope

The new comparator, metric and selection tests use synthetic fixtures only.
They cover hard constraints, disconnected components, an independent dense
soft-system solution, completion overshoot, balanced regional RMS, seed/category
aggregation, byte-change rejection, val-only admission and tie handling. These
checks do not themselves choose a real lambda or demonstrate model performance.
