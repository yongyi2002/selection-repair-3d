# Complete seen-val geometric comparators 1–3

All fixed methods completed on the same original 55 seen-val objects and 459 common-valid targets. These are descriptive development-set means, not held-out results or additional hypothesis tests. The registered primary inferential comparison remains network B minus comparator 4.

| Method | Balanced error | Target error | Far background | Absolute completion deviation | Local distortion |
|---|---:|---:|---:|---:|---:|
| lbs_repaired | 0.30184266 | 0.35522379 | 0.10866074 | 0.21252577 | 0.04414388 |
| hard_raw | 0.29698352 | 0.27056084 | 0.25303596 | 0.17451932 | 0.01492371 |
| hard_repaired | 0.19589488 | 0.18013583 | 0.16890139 | 0.11559069 | 0.01825379 |

Full precision: [descriptive CSV](descriptive_category_macro.csv). The unchanged complete rows, category/object summaries, diagnostics and source/input identities are bound in [RESULT.json](RESULT.json) and [REGISTRATION.json](REGISTRATION.json). Independent saved-row arithmetic: [audit](INDEPENDENT_ARITHMETIC_AUDIT.json).

LBS and hard-repaired ARAP use the three frozen B02 inputs, hard thresholds 0.4/0.3/0.2. Hard-raw ARAP uses threshold 0.1 exactly once with a deterministic label. The respective condition counts are 22,032/22,032/7,344; there is no invented raw-model replicate.

All calls use the unchanged C public comparators, symmetric 8-NN graph, fixed 20 hard-ARAP iterations where free points exist, common controls and reference validity. No-anchor whole translation and identity gauges retain the registered policy; fallback counts follow.

- lbs_repaired: 1377 target/input cases; 0 no-anchor whole-translation cases (0 drag conditions); 0 identity-gauge cases (0 drag conditions).
- hard_raw: 459 target/input cases; 11 no-anchor whole-translation cases (176 drag conditions); 0 identity-gauge cases (0 drag conditions).
- hard_repaired: 1377 target/input cases; 2 no-anchor whole-translation cases (32 drag conditions); 3 identity-gauge cases (48 drag conditions).

Post-override control error is zero for all methods by construction. The public comparator API only exposes clamped positions, so no pre-override raw-control diagnostic is invented. Runtime is diagnostic; concurrent worker-seconds are not interactive/end-to-end latency.

The full batch took 895.293 seconds with six CPU workers and one numerical thread each in the pinned replay environment. No numerical failures occurred; no target/method row was removed, retried or replaced. Existing C4 was not recomputed by this run. No network training/inference, new threshold/lambda selection, new confidence interval, bootstrap, original-test or fresh-held-out evaluation was performed.
