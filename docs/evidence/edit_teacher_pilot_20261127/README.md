# Train-only GT-conditioned ARAP reference pilot

This archives the actual revision-1 pilot at protocol commit `5cec4e7ef45fb5e75cf3ef870d86b9b3fb88a6e6`. It is feasibility evidence, not final extension evaluation, training labels, or team approval to start production. Revision 2 was communicated subsequently; this archive does not relabel the executed protocol.

## Results and interpretation

18 train objects, 123 targets, and 1,968 solves were included. All numerical solves succeeded; no empty-anchor targets or unconstrained-component targets were found. Median solve time was 113 ms (p95 157 ms), with explicit single-thread settings. Extrapolating to 39,744 solves gives about 79 minutes serial; parallel throughput and network training time remain unmeasured.

Nine targets have sampled controls outside GT; four have duplicate sampled controls. All were retained. Boolean control indexing deduplicates coincident indices. Constraints use the recorded nearest sampled point, not the original click xyz; snapping distances are recorded. These are GT-assisted benchmark clicks, not collected real-user interactions. For the proposed revision 2, inside/outside-GT strata are descriptive only and must not filter inputs or change the success criterion.

The maximum normalized control error was 3.20e-15; anchored displacement was zero. These numerical checks do not establish naturalness. Fixed visual examples show connection bending; this is a GT-conditioned reference deformation, not a uniquely correct edit. No val/test arrays were used and no model was trained.

## Evidence

- `registration.json`: pre-run object selection and protocol hashes.
- `input_hashes.json`: exact train input identities.
- `summary.json`, `targets.json`, `rows.json`, `objects.json`: all outcomes, including problematic controls.
- `solver_checks.json`: synthetic constraint/identity checks.
- `report.html`, `first_targets.png`: fixed first-target visual inspection, Y vertical.
- `source/`: exact archived scripts and protocol snapshot; not a new production API.
- `SHA256.json`: original deliverable manifest, preserved unchanged.
- `EVIDENCE_SHA256.json`: repository evidence manifest, including this README.

## Reproduction layout

Use a fresh workspace to avoid overwriting the original evidence. Copy `source/*` to `<workspace>/work/edit_teacher_pilot/`, place the matching original data at `<workspace>/outputs/simulator_v21/data/objects/`, and copy `registration.json` to `<workspace>/outputs/edit_teacher_pilot/`. Verify input hashes before running. Run `run.py` with OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1 and VECLIB_MAXIMUM_THREADS=1, followed by `visuals.py` and `report.py`. The archived scripts assume that directory layout. Package versions are in `summary.json`; floating-point/timing differences on other environments must be disclosed. The original synthetic check report is archived separately.

Full label generation and model training remain pending separate team confirmation. No frozen code, registry, thresholds, formal results, or test tag is modified by this evidence commit.
