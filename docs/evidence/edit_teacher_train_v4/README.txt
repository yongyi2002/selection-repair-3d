Revision 4 GT-conditioned training references — local validated delivery

Protocol confirmation: e8d0b5ad0a122e045c5662857e255edbc63544a2.
Generator commit: 9fe1875. Source hashes and original input hashes: registration.json.
Scope: original 290 train objects only. No model training or test/held-out evaluation.

Generation completed in 1717.75 seconds (28.6 minutes), four processes with one thread each. 2484 targets examined; 2483 valid targets, 39728 reference edits exported. One target has no anchors: object 5ab924d7f8ca49edb12f9963d08bbafb, target index 0. Its 16 drags are excluded for EVERY method and input variant, not replaced. See summary.json and delivery_validation.json.

Delivery validation passed: all 2773 output files and original input/source hashes, finite float64 positions, exact drag and control IDs, original-order GT handle displacement and fixed anchors. Maximum absolute control coordinate error 5.56e-17, anchor movement zero. This is numerical validation, not a naturalness/collision guarantee.

Layout: objects/<object_id>/audit.json and target_NNNN.npz for each valid target. NPZ contains absolute positions (16,2048,3), drags (16,3), and distinct control_indices. Subtract original stored points to obtain displacement. Direction order is +x,-x,+y,-y,+z,-z,+(x+z)/sqrt(2),-(x+z)/sqrt(2); first eight at 0.05h, then eight at 0.15h. Use the same validity mask for every downstream method. Never treat missing labels as optional per-method exclusions.

FILES_SHA256.json covers object outputs. DELIVERY_SHA256.json covers top-level evidence excluding itself and live lock/log files. validate_delivery.py archives the independent local validator and uses the recorded workspace layout.

Not uploaded or published yet. New holdout IDs and deduplication evidence must still be frozen before editing-network training; reference-label completion does not waive that gate.
