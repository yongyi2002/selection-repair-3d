# Independent review: E5 sensitivity analysis

Date: 2026-11-25. Reviewed the analysis script, its three offline tests, the shared aggregation implementation, and the completed output metadata. No analysis source, original result, checkpoint, prediction, threshold, or Git history was modified.

**Conclusion: no substantive blocking issue found for this saved-validation analysis.**

## Statistical aggregation and deterministic baselines

The implementation averages targets within each object and seed, then model seeds within each object, then objects within each category, with equal category weights. Paired intervals use object differences with the same per-category resampling. Three seeds do not create 165 independent objects. The code rejects duplicate targets and differing object/category/target/validity sets. Raw, smoothing, and Point-SAM must have identical records in all three saved slots before those copies are collapsed to one deterministic run. Seed SD remains separate from the object bootstrap; the report correctly limits what its intervals cover.

## Original endpoint, boundaries, and empty predictions

The background check uses `non_target_rms > tau * object_height`, retaining the original multiplication order and inclusive acceptance at the boundary. Completion remains [0.8, 1.2] and target NRMSE remains <=0.5. At every tau, invalid or empty predictions cannot succeed. Undefined continuous metrics are excluded explicitly rather than assigned zero; valid empty selections remain in continuous outcomes. The original tau=0.002 success and background-failure values are checked record by record before analysis. No geometry or segmentation threshold is changed.

## Coverage, interpretation, and data access

All five methods, both protocols, both operators, both weight modes, and all five fixed background tolerances (0.002, 0.005, 0.01, 0.02, 0.05) are included. The output preserves 120 continuous rows, 200 sensitivity rows, and 64 paired rows. The code checks monotonic success and the target-criterion pass upper bound, and reports background failure, target pass, empty, and invalid rates separately. Intervals are explicitly pointwise and not adjusted for multiple comparisons.

The report labels the analysis post-hoc, retains the original endpoint, and does not choose a best tau. It correctly avoids treating increased tolerance as improved model behavior or attributing an interval crossing zero to a proven floor effect. Only previously saved seen-validation JSON records are opened; no dataset arrays, checkpoints, inference, training, or final-test targets are accessed.

## Checks performed

- Ran the three tests in `tests/test_analyze_c_e5_sensitivity.py`: all passed (0.018 seconds). They cover inclusive boundaries, invalid/empty failures, original endpoint mismatch rejection, monotonic tolerance changes without relaxed target criteria, unequal category/target weighting, paired seed averaging, and deterministic-copy rejection.
- Read the completed actual summary: 55 independent objects, 41,940 stored records checked, every original success/background-failure check exact, all records valid, deterministic copies identical, and all original continuous means/intervals and paired intervals reproduced within 1e-12.
- Independently rehashed the script, statistics module, and all original input JSON files against the completed provenance: all matched.
- The three tests and review are targeted checks, not a second full rerun of the analysis. The original result's validation-selection limitations remain.

## Reviewed source hashes

- `scripts/analyze_c_e5_sensitivity.py`: `230d8cf1d1ffc5162bd53ff18a45f9ec58331e02f5e7764a5b761ff350a3432f`
- `tests/test_analyze_c_e5_sensitivity.py`: `4fa9bf238901c34d4460ff27175026dc9b3e872decbcefef3ce4e69b7f5de7f2`
- `src/srepair/eval/stats.py`: `02fad5ec37a7efd91aaf4247ea6055c9e67744a081f04127ae5994b15fd343f2`
