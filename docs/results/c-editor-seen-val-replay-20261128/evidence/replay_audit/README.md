# Independent completed replay output audit

**Completed: independent output integrity PASS; all six checkpoint metric comparisons satisfy the original `1e-5` tolerance.** Execution followed the coordinator's confirmation that both actual checkpoint-forward jobs had completed. The audit itself never runs inference, training, a solver, a GT scorer or bootstrap.

The full receipt is `completed_replay_integrity_receipt.json`, SHA-256 `4e56897da6e0f9c94d4892c23144fcca900fd84abb2b2e9f5b27ec1cd6a94d4c`. The strict original-coordinate gate remains **false**, because original AWS raw/clamped coordinate references were not supplied. See `REPORT.md` for the concise outcome.

The registration binds both pre-forward replay registrations, the fixed `1e-5` tolerance, six selected checkpoint identities, the accepted original 55-object/459-target input plan and the separately completed comparator-4 cache audit. The audit registration was written after forward jobs started, before inspecting completed result tables; it does not claim to preregister the forward jobs themselves.

After both `replay_A/RESULT.json` and `replay_B/RESULT.json` are complete:

```sh
python3 /Users/twentee/Documents/Codex/2026-11-20/genj/work/selection-repair-c-editor-replay-20261128/outputs/c_editor_replay_20261128/replay_audit/audit_replay_outputs.py
```

The script uses the Python standard library only and writes `completed_replay_integrity_receipt.json` in this directory. It fails before reading result tables if either phase is incomplete.

Checks include:

- Exact six checkpoints, 22,032 distinct conditions each: all 55 original seen-val objects, 459 common-valid targets, three repair seeds and 16 drags.
- Original AWS row-table hashes against the delivered leaf manifest; new tables versus original tables by exact condition, editing seed and category.
- Independent maximum and RMS discrepancy for every metric and checkpoint, agreement with recorded `RESULT.json`, and faithful use of the original absolute `1e-5` pass rule. A numerical failure can be reported correctly; integrity PASS does not override it.
- Source hashes against the recorded Git commit, all six checkpoint byte hashes, the original 1,148 input byte bindings, and the pre-forward comparator cache receipt/metadata plus all 1,377 cache body hashes.
- Exact inventory and byte hashes of 330 coordinate NPZ exports. Standard-library ZIP/NPY-header checks verify raw/clamped float64 shapes `(3 * valid_targets_in_object, 16, 2048, 3)` and target/repair index ordering. These are newly generated C outputs, not original AWS coordinate references.
- Strict-original-coordinate admission remains false and missing original AWS maximum/RMS coordinate error remains null.

This audit checks saved evidence and byte integrity. It does not establish quality-guard success, reconstruct absent original AWS coordinate arrays, or authorize a held-out evaluation.
