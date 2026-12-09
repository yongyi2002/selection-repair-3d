# Independent fixed geometric-comparator output audit

**PASS.** The complete original seen-val batch has no failure, missing condition, duplicated condition or method-specific deletion. The saved arithmetic independently reproduces within floating-point roundoff. This is a saved-output integrity audit, not another solver/model run or GT scoring pass.

| Fixed comparator | Repair condition | Rows | Independent category-macro balanced error |
|---|---|---:|---:|
| LBS + repaired selection | Three repair seeds | 22,032 | 0.30184266471411875 |
| Hard ARAP + raw prompt | One deterministic condition | 7,344 | 0.29698351526967110 |
| Hard ARAP + repaired selection | Three repair seeds | 22,032 | 0.19589487721949236 |

All methods cover exactly **55 original seen-val objects, 459 common-valid targets and 16 drags**. Raw-prompt hard ARAP has one deterministic result for each target/drag; it was not copied across repair or editing seeds. The total is **51,408 distinct rows**. No editing-seed field was invented for a geometric method.

The audit verifies:

- All 55 saved object receipt hashes against the complete batch result, exact file inventory, object/category identities and complete per-method target/repair/drag combinations.
- Zero recorded failures, no `BATCH_INCOMPLETE.json`, and no saved failure files. The complete/status declarations agree with the actual inventory.
- The unchanged accepted input-plan identity and file SHA, all **1,148** original input byte bindings, the registered configuration and all seven controller/comparator source hashes.
- Frozen thresholds: raw **0.1**; repaired seed 0/1/2 **0.4/0.3/0.2**. Every saved target/seed case records the correct threshold and 16 drags. Hard ARAP remains registered at 20 iterations; special-case diagnostics are retained.
- All nine saved metric fields are finite. For every method, independent standard-library arithmetic averages drags within each target, targets within each repair seed, repair seeds within each object, objects within each category and then categories equally. Saved per-object, per-category and final category-macro means all match. The largest discrepancy is **3.33e-16**, below the fixed audit tolerance `1e-12`.
- Saved diagnostic totals independently agree: hard raw has 11 whole-object/no-anchor cases (176 drags); hard repaired has 2 (32 drags), plus 3 identity-gauge cases (48 drags). Post-control maximum errors are zero. These are execution diagnostics, not new success criteria.

The full-batch formula-parity diagnostic remains within its registered `1e-12` tolerance. This audit checks the saved diagnostic and its aggregation; it does not independently rerun the frozen GT scorer. Runtime totals are summed CPU-worker solver times and must not be presented as wall time or end-to-end interaction latency.

The independent audit registration was written after the batch completed and before reading its per-object result files. The coordinator had already disclosed the three overall means; no model, threshold, population or criterion was selected by this arithmetic audit. No new interval, bootstrap, comparison arm, model forward, solver call, original-test access or new-held-out access occurred.

Evidence in this directory:

- `audit_saved_geometric_outputs.py`: SHA-256 `92df1c0dcc8590d27e754b96aa7553bc81e0ac9d7da3933fafa956be6e8eda07`.
- `REGISTRATION.json`: SHA-256 `0fb19a884e5a79e1a654e9555222116e6db910443379daf2e39cdfadbbaa345d`.
- `completed_geometric_integrity_receipt.json`: SHA-256 `a55862d76de20363a15bc269d66444edba0c8058e03a528788807205f0b58e59`.

Execution command:

```sh
python3 /Users/twentee/Documents/Codex/2026-11-20/genj/work/selection-repair-c-editor-replay-20261128/outputs/c_editor_replay_20261128/geometric_audit/audit_saved_geometric_outputs.py
```

This descriptive seen-val evidence does not establish held-out success or authorize a held-out evaluation.
