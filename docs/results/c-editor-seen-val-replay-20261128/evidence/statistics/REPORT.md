# C: paired development-set editor statistics

Completed saved-JSON analysis only. This does not load checkpoints, prove original coordinate replay, or establish held-out editing success.

All 55 original seen-val objects and 459 common-valid targets have complete registered conditions. C4 has 22,032 rows; A and B each have 66,096 rows (three editing seeds fully crossed with three repair inputs). Conditions are averaged inside objects before 5,000 PCG64 seed-0, within-category paired object bootstrap draws. Every method and metric shares the same object draws. Categories receive equal weight.

| Method | Balanced error | Target error | Far-background motion | Absolute completion deviation | Local distortion |
|---|---:|---:|---:|---:|---:|
| C4 | 0.20170237 | 0.09313829 | 0.30889917 | 0.05670809 | 0.02742874 |
| A | 0.17716643 | 0.14005323 | 0.16966439 | 0.08553632 | 0.04308174 |
| B | 0.17793088 | 0.13978356 | 0.17820956 | 0.08854378 | 0.04554095 |

| Comparison | Metric | Difference | Paired 95% interval |
|---|---|---:|---|
| B-C4 | balanced_error | -0.02377150 | [-0.03469571, -0.01232499] |
| B-C4 | target_error | 0.04664527 | [0.03368915, 0.05925325] |
| B-C4 | far_background_displacement | -0.13068960 | [-0.15781462, -0.10385031] |
| B-C4 | completion_deviation | 0.03183569 | [0.02099904, 0.04245048] |
| B-C4 | local_distortion | 0.01811221 | [0.01562592, 0.02058392] |
| A-C4 | balanced_error | -0.02453595 | [-0.03694836, -0.01207150] |
| A-C4 | target_error | 0.04691494 | [0.03476306, 0.06006552] |
| A-C4 | far_background_displacement | -0.13923477 | [-0.16877297, -0.11067219] |
| A-C4 | completion_deviation | 0.02882823 | [0.01902719, 0.03946127] |
| A-C4 | local_distortion | 0.01565299 | [0.01293526, 0.01850742] |
| A-B | balanced_error | -0.00076445 | [-0.00562364, 0.00395768] |
| A-B | target_error | 0.00026967 | [-0.00685276, 0.00680660] |
| A-B | far_background_displacement | -0.00854517 | [-0.01506558, -0.00117224] |
| A-B | completion_deviation | -0.00300747 | [-0.00899742, 0.00269865] |
| A-B | local_distortion | -0.00245921 | [-0.00410117, -0.00101613] |

Primary comparison: B minus C4. A minus C4 is secondary; A minus B is descriptive. Every primary/guard metric is lower-is-better. Signed completion and background error are diagnostics. Intervals are percentile intervals, unadjusted for multiplicity, on the development/selection set.

A primary interval below zero together with no guard interval entirely on the worse side is only a development-set pattern here. No detected worsening is not a non-inferiority or preservation guarantee. The one-time new-held-out evaluation remains separate and unopened.

The baseline pair is the previously frozen (100, 1); neither this script nor its interval results select another lambda, model, setting, seed or threshold. Raw/clamped coordinate replay is a separate C task; saved metrics alone cannot certify original coordinate arrays.

Exact rows: [global means](global_means.csv), [category means](category_means.csv), [per-object means](object_means.csv), [all paired intervals](paired_intervals.csv), [machine-readable receipt](RESULT.json), [analysis registration](REGISTRATION.json).

## Observed development-set tradeoff

Both networks reduce the primary balanced error, but both worsen three quality guards relative to soft ARAP: target-region error, absolute completion deviation, and local distortion. For primary network B, all three guard-difference intervals lie entirely above zero. Far-background displacement improves, with its interval entirely below zero. Therefore the saved development evidence supports a background-preservation versus target/shape-fidelity tradeoff, not an overall editing-quality or preservation success claim.

The primary B−C4 difference is −0.02377150 [−0.03469571, −0.01232499]. It decomposes into increased target error (+0.04664527) and decreased background error (−0.09418827), averaged with equal regional weight. A−B balanced-error interval crosses zero; A is not promoted to primary. The primary method remains B as registered.

These guards do not retroactively change the seed-0 screening rule, which only tests whether either network improves the primary metric; its recorded decision remains continue. They do not license new tuning or a new stop rule. Final success remains governed by the independently gated, one-time new-held-out comparison and its complete guard checks.
