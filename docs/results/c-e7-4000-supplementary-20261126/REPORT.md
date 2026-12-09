# E7: independently audited validation learning curve

All nine registered models completed 4,000 fresh updates. The 100-step benchmark is excluded. Saved probabilities were independently rescored from the 55 seen-validation objects and all nine checkpoints were strictly loaded and replayed with the unchanged B prediction CLI.

| Subset | Training objects | IoU mean | 95% object CI | Seed SD |
|---|---:|---:|---:|---:|
| p025 | 74 | 0.519558 | [0.485058, 0.553266] | 0.007989 |
| p050 | 145 | 0.521588 | [0.484880, 0.558162] | 0.003295 |
| p100 | 290 | 0.544032 | [0.504702, 0.581006] | 0.010031 |

CIs use 5,000 within-category paired/object bootstrap samples, averaging target scores within each object and then the three seeds before resampling. Categories have equal weight. No new threshold was selected during replay.

Replay maximum absolute probability error: 3.48687172e-06; frozen-threshold mask changes: 0.

- Seen-validation development results, not final test; thresholds selected on these same objects.
- Fixed 4000 updates, not fixed epochs; each subset uses its own training-only PCA and scale.
- New p100 is the E7 same-job control; historical E6 is unchanged and excluded from the curve.
- Object CIs average the three fixed seeds first and do not include seed/model-selection uncertainty.
- Replay environment differs from the training host; all floating-point and mask differences are retained.

Artifacts: `summary.json`, `curve.csv`, `per_run.csv`, `paired.csv`, `records.json`, and per-run replay outputs/logs. Original cloud paths remain provenance; local paths were supplied only through supported inference overrides.
