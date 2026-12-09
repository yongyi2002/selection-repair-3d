# Frozen final evaluation execution

The three-role approval is B commit `a26fa62`. The canonical integration branch
and tag rules are in [final_execution_source.md](final_execution_source.md).
The exact model/condition list remains 57 checkpoints and 249 cells, with six
deterministic baseline settings and 12 collapsed main/baseline E5 tasks.

## Signed execution materials

- [execution.json](../configs/final_test/execution.json) binds the model registry,
  original local-file mapping, approved baseline snapshot, signed E5 settings,
  original release metadata, runtime source hashes, and future immutable tag.
- [c_e5_frozen.json](../configs/final_test/c_e5_frozen.json) preserves every
  previously approved operator, criterion, weight mode and sensitivity value.
  It additionally binds the six original main checkpoint hashes and thresholds.
- The earlier baseline candidate file remains a byte-identical historical
  parameter snapshot. Its exact hash is approved by the signed execution file;
  it is not independently used as authorization to open test.

No model, output/input threshold, PCA/scale, perturbation, statistical criterion
or test arm has been changed. The new orchestration files supply the missing
end-to-end execution and provenance bindings. The registered-only Point-SAM
launcher reuses the original backend/RGB/adapter helpers and runs only text
mask and exact click, avoiding the old CLI's extra top-k adaptation entirely.

## Run order from the immutable tag

Set `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, and include `src` plus the recorded
Point-SAM dependency directory in `PYTHONPATH`. Use the Python environment and
data/weight paths recorded in the execution file. Resolve the tag to its commit
and ensure execution HEAD equals that commit before every stage.

```bash
python scripts/run_final_model_registry.py --mode synthetic --output RUN/synthetic/native
python scripts/run_final_downstream.py --native-summary RUN/synthetic/native/SUMMARY.json --output RUN/synthetic/downstream
python scripts/run_final_model_registry.py --mode val --output RUN/val/native
python scripts/run_final_downstream.py --native-summary RUN/val/native/SUMMARY.json --output RUN/val/downstream
```

The synthetic stage uses exactly two copied seen-val objects, with explicitly
artificial seen/unseen routing. Synthetic-only checkpoint derivatives rebind
manifest metadata and preserve original model tensors/PCA; their provenance is
not confused with the original registered checkpoint SHA.

Validation stays `split=val`. All 57 checkpoints execute every registered
condition, and every original object/category/aggregate metric is checked at
the original threshold. All six freshly recomputed baseline IoUs must match
their existing validation references. Scientific bootstrap uses 5,000
category-stratified object draws; the synthetic smoke uses 20.

Only when all four summaries are complete and hash-bound is the gate receipt
`srepair_final_rehearsal_gates_v1` admitted. It records the tag/commit/config
identity and each native/downstream summary's path and SHA. Then run:

```bash
python scripts/run_final_model_registry.py --mode test --gate-summary RUN/gates.json --output RUN/test/native
python scripts/run_final_downstream.py --native-summary RUN/test/native/SUMMARY.json --gate-summary RUN/gates.json --output RUN/test/downstream
```

Formal inputs retain all 155 test objects, including 55 seen and 100 unseen.
Original checkpoints are used unchanged. Every test admission is durably logged
before input access, with the immutable tag name, resolved commit SHA and actual
runtime commit. No registration, threshold, PCA or method selection follows
test access. Completed stages may be resumed only with identical bindings and
unchanged output hashes; partial attempts are preserved and not called complete.

## Pre-tag checks

The integrated suite passes 367 tests. Native metadata checks cover all 57
original models and the runtime compatibility of the historical training code.
Two-model development smokes exercise the real native export, strict import
and C editing interfaces on validation copies, with all 54 GT controls passing.
Those smokes are not the final from-tag rehearsal. Data/runtime preflight found
all required paths and precomputed hashes, and requires no new cloud resource.

See [preparation evidence](evidence/c_final_execution_preparation_20261126/PREPARATION.json).
