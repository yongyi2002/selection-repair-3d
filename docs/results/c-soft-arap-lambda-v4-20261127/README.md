# Frozen global soft-ARAP weights — revision 4

**Selected pair: `lambda_h=100`, `lambda_a=1`.**
This is the one global pair saved by the completed registered selection run.
Its saved category-macro balanced error is **0.20170237**; the saved
numerical minimum over the grid is **0.20170237**.
The `1e-4` tie rule allows a lexicographically earlier pair within that tolerance
to differ from the numerical minimum. The saved tied list is
`[[100, 1]]`. These fields are extracted unchanged;
this report does not rerun the choice.

The selected `lambda_h=100` is at the upper boundary and `lambda_a=1` at the
lower boundary of the already registered grid. This is the chosen member of
that finite grid, not a continuous global optimum. The grid is not expanded
after inspecting these results.

## Scope and result table

Only the original **55 seen-val objects**, six seen categories, three frozen
B02 repair-input seeds and all 16 registered drags are used. The common-valid
reference list contains **459 targets**; **1** target
is excluded identically for every candidate and repair input. The completed
inventory has **198,288 candidate/seed/target/drag observations** (459 × 16 ×
3 × 9). The [A seen-val reference package](https://github.com/yongyi2002/selection-repair/releases/tag/a-edit-teacher-val-v4-20261127) remains separate.

The primary metric is half the sum of target-region and background Euclidean
RMS error to the GT-conditioned reference, normalized by drag length. Aggregation
is drags within target, targets within object, repair-input seeds within object,
objects within category, then equal category means. The three upstream seeds are
fixed input conditions, not independent subjects. No editing network is trained
or evaluated here, and no bootstrap/confidence interval is produced.

| lambda_h | lambda_a | Saved category-macro error | Saved selected pair | Saved tie candidate |
|---|---|---:|---|---|
| 1 | 1 | 0.29140691 |  |  |
| 1 | 10 | 0.41007698 |  |  |
| 1 | 100 | 0.50814749 |  |  |
| 10 | 1 | 0.20931998 |  |  |
| 10 | 10 | 0.29383300 |  |  |
| 10 | 100 | 0.39754550 |  |  |
| 100 | 1 | 0.20170237 | yes | yes |
| 100 | 10 | 0.22239043 |  |  |
| 100 | 100 | 0.29863246 |  |  |

Exact saved values are in [all nine global rows](tables/grid_category_macro.csv)
and [all 54 category rows](tables/grid_by_category.csv). The
[common invalid-target list](tables/common_invalid_targets.csv) comes from the
frozen PLAN validity lists, not model performance. Reference invalidity is shared
by all methods. Display rounding above does not change either raw CSV or the
original receipts.

## Fixed interface for Network B

Use this pair unchanged for the primary comparator and every Network B baseline
input variant. Do not select a pair per target, category, repair seed or training
source. Probabilities are used directly, without thresholding; control point
indices and drag remain exactly the registered ones. The editor's DINO input
continues to use the single frozen full-train PCA/scale. Upstream cross-fitting
remains the separately registered per-fold seed-0 repair procedure.

```python
import hashlib
import json
from pathlib import Path
import numpy as np
from srepair.edit.c_comparators import prepare_graph, prepare_soft_arap

def baseline_for_network_b(points, repaired_probabilities, control_indices,
                           drag, freeze_path):
    data = Path(freeze_path).read_bytes()
    if hashlib.sha256(data).hexdigest() != "e66e32f2795c139fc0c5c03b7d720034226ca0192b0071ea7a7c8bd6e53ae382":
        raise ValueError("Use the unchanged published C FREEZE.json")
    frozen = json.loads(data)
    if (frozen.get("schema") != "srepair_c_soft_arap_lambda_freeze_v1"
            or frozen.get("complete") is not True):
        raise ValueError("A completed C lambda freeze is required")
    selected = frozen["selected"]
    graph = prepare_graph(np.asarray(points, dtype=np.float64))
    context = prepare_soft_arap(
        graph, repaired_probabilities, control_indices,
        selected["lambda_h"], selected["lambda_a"],
    )
    baseline_positions = context.solve(drag).positions
    return baseline_positions, baseline_positions - graph.p
```

Use the tracked C implementation at the registered source revision, with the
package installed or `PYTHONPATH=src`; the copied audit snapshot is not an
independently runnable package. The function arguments are the caller's
original-order canonical points, matched soft probabilities, registered
sampled control indices and drag. It returns absolute positions and displacement.
The hash check binds this exact completed freeze, including a byte-identical
copy in this delivery; do not rewrite its JSON or substitute a later weight choice.

The result is **absolute positions**, already hard-clamped at the controls.
Subtract original float64 points once if a displacement interface is needed.
The corresponding residual supervision is `reference_positions -
baseline_positions`, not another subtraction of the original points.
LU may be reused for the same graph/probabilities/controls/weights, while every
drag starts from the registered original-pose initialization. The solver keeps
20 local/global iterations. Its energy coefficient convention is the one in
the registered comparator source, not a rescaled lambda interpretation.

## Provenance, timing and audit

The executed C source commit is `e7f2bbe6ef2991765a9066c547e6e921e60968a2`. Its four registered source
blobs are copied unchanged in [source_snapshot](source_snapshot/README.md) and
match PLAN's source hashes. Comparator-4 source SHA-256 is
`9042b74345a3b9d0aca91d72aee2f208299e45ea6dc110a16d9fa15b42cf1440`.
The numerical teacher/graph module remains
`a6aff08819df3d729abbc6cc2cff64c61ee489d42d371469809b5745a75b701a`. No frozen selection-repair model/PCA is
modified.

- [Unchanged FREEZE](evidence/FREEZE.json), [unchanged PLAN](evidence/PLAN.json)
  and [launch record](evidence/LAUNCH.json) retain the original hashes and paths.
- [Independent audit 1](evidence/INDEPENDENT_AUDIT_1.json) and
  [independent audit 2](evidence/INDEPENDENT_AUDIT_2.json) are copied byte-for-byte.
- The controller recorded 7949.269 seconds, with
  8 CPU workers and 1 numerical
  thread per worker. This is the saved selection-controller timing, not an
  end-to-end editing/network speed comparison. Per-candidate/seed/target timings
  and diagnostics remain in the complete per-object result archive.

Only the saved complete JSON, immutable Git source blobs and completed audit
receipts were read to build this report. No NPY/GT array, original object data,
solver, model, inference, bootstrap, or new candidate evaluation was run by the
report helper. The complete per-object JSONs belong in the Release archive,
not Git; the raw reference package is not duplicated here.

This is a selection-set hyperparameter freeze for the separately confirmed
post-freeze extension, not held-out evidence of editing improvement. The original
155 test objects and immutable `freeze-2026-11-28` study remain untouched. A new
held-out object list/deduplication freeze and the other registered admission
stages are still prerequisites for editing-network training and later one-time
new-held-out evaluation. No success claim, neural-training result or speedup is
established by choosing these geometric weights.

## Separate implementation handoff notes

[Environment, C confirmations and static reviews](handoff_notes/README.md) are
retained as unchanged copies. In particular, the new-held-out metadata review
is isolated from this seen-val lambda selection and contains no new-held-out
array loading or inference. This selection result is not held-out validation
of a network or a network-success claim.
