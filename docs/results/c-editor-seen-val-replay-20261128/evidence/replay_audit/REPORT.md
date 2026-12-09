# Independent completed editing-checkpoint replay output audit

**PASS: all completed-output integrity checks passed, and all six actual checkpoint-forward replays satisfy the original absolute `1e-5` metric tolerance. Strict original-coordinate replay admission remains false.**

The audit ran only after the coordinator confirmed both A and B forward jobs exited successfully and wrote complete results. It used the preregistered independent audit script without modification. This audit read JSON, byte hashes, ZIP/NPY headers and small target/repair index arrays. It did not call a network, a solver, a GT scorer, bootstrap or any held-out evaluation.

| Check | Result |
|---|---|
| Actual replay source binding | `dbc0829e3f28473da3f7a47a2dc1e6231d23173c` |
| Selected editing checkpoints | All 6 paths, hashes and roles match the independent package audit |
| Conditions per checkpoint | 22,032 distinct rows; exactly 55 original seen-val objects, 459 valid targets, 3 repair seeds, 16 drags |
| Total checked metric rows | 132,192 |
| Independent max/RMS metric discrepancy | All metric/checkpoint statistics agree with both `RESULT.json` receipts |
| Fixed numerical criterion | Every metric maximum is at most the originally registered `1e-5` |
| Original accepted input byte bindings | All 1,148 unchanged |
| Comparator-4 pre-forward cache evidence | Validation/completion/metadata receipt hashes unchanged; all 1,377 cache body hashes match |
| New C coordinate exports | All 330 NPZ files present, exact manifest, byte hashes, float64 shapes and target/repair ordering correct |
| Original AWS coordinate comparison | Unavailable; maximum/RMS remain null; strict admission remains false |

For transparency, the largest discrepancy among all saved metrics and conditions for each checkpoint is:

| Checkpoint | Metric at largest discrepancy | Maximum absolute discrepancy |
|---|---|---:|
| A seed 0 | Background error | `6.756105357386133e-7` |
| A seed 1 | Far-background displacement | `9.931264468576728e-7` |
| A seed 2 | Target error | `9.642301855294910e-7` |
| B seed 0 | Far-background displacement | `6.750197530935864e-7` |
| B seed 1 | Target error | `3.297675394975386e-7` |
| B seed 2 | Raw control maximum error | `6.639577131983820e-7` |

The overall maximum is approximately `9.93e-7`, below the fixed `1e-5` tolerance. This is an **actual loaded-checkpoint forward replay plus saved-metric comparison**, independently audited here; it is more than score-only recalculation. However, the supplied AWS package did not retain original raw/control-clamped coordinate arrays. New C coordinate exports cannot replace those absent references, so no pointwise maximum/RMS or bitwise agreement with original AWS coordinates is claimed.

This output-integrity result does not establish that edit quality guards improve, that the registered success criterion is met, or that a held-out evaluation is admitted. Those are separate decisions and analyses.

Evidence in this directory:

- `REGISTRATION.json`: SHA-256 `a115a60aa088ef0b3b3c09c143617374b9698eb59d55bcb2c27d9e7e7cfb8282`.
- `audit_replay_outputs.py`: SHA-256 `63e096cd2b31c5fbda38462efd224d9ab21af0c44809b77ec9ffd4a52e67b5bb`.
- `completed_replay_integrity_receipt.json`: SHA-256 `4e56897da6e0f9c94d4892c23144fcca900fd84abb2b2e9f5b27ec1cd6a94d4c`.
