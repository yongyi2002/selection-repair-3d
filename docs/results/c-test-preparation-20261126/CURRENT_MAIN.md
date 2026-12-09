# Current-main three-seed identity and E5 interface rehearsal

**Synthetic smoke only, not final-test performance.** The two objects are copied seen-validation examples; their seen/unseen labels are artificial.

The actual current-main checkpoints are text small+DINO at4000 updates, seeds0/1/2, and click PointNet+++DINO at8000 updates, seeds0/1/2. All six were already genuinely forwarded in the native checkpoint rehearsal. This new stage loads each distinct checkpoint strictly in the C importer, verifies its original seed and frozen output threshold, runs the common C test evaluator with E5, and aggregates12 tasks.

Raw, smooth16 and Point-SAM are evaluated in every seed run. Their prediction bytes, complete E4 records and all stretch/bend × soft/hard E5 records must agree across the three repetitions before collapsing to one deterministic baseline per protocol. Point-SAM probabilities are reused from the prior actual official-backend execution only after point order, target order, prompt, visibility and object input hashes match exactly.

The six learned seed observations remain separate and are then averaged per object before category-stratified bootstrap; deterministic baseline repeats collapse to six tasks. The resulting12 tasks cover both artificial groups and all four E5 operator/mode cells. Empty selections remain failures and validity uses the existing shared geometry controls.

There was no new B or Point-SAM inference, no training, no threshold/PCA retuning and no real-test access. Earlier81/87/93 and old8-task evidence remains unchanged. Only20 bootstrap resamples are used, and each artificial group contains one object, so the intervals have no generalization interpretation. Official test registration remains a separate team decision.

See `SELECTED_CHECKPOINTS.json`, `POINTSAM_REUSE_PROOF.json`, `BASELINE_REPETITION_AUDIT.json`, `synthetic_batch.json`, `SUMMARY.json` and `aggregate/summary.json` for exact identities, hashes, thresholds, logs and outcomes.
