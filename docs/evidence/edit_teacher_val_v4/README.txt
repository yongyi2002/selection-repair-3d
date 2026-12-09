Revision-4 seen-val GT references — development only

Original 55 seen-val objects. Same frozen solver and reference.py bytes as the train delivery; scope wrapper commit 6bea223. Protocol confirmation e8d0b5ad0a122e045c5662857e255edbc63544a2. This export supports lambda selection, screening and independent checkpoint replay. It is not training data or the new held-out evaluation.

Validated 55 objects, 459 valid targets, 1 invalid targets and 7344 reference edits. All input/source and object output hashes checked. Every method must use the same valid-target list from audit.json; no per-method exclusions.

NPZ positions are absolute float64 coordinates (16,N,3), not displacements. Subtract stored original points converted to float64. Directions: +x,-x,+y,-y,+z,-z,+(x+z)/sqrt(2),-(x+z)/sqrt(2); first at 0.05h then at 0.15h. Control indices are distinct sampled point indices; point order is preserved. Numerical constraint checks do not prove naturalness.

Publication status is tracked by the release publisher in PUBLISHED_RELEASE.json; this archive records validation, not upload status. New held-out IDs and deduplication remain a separate prerequisite before editing-network training. No original test arrays were accessed.
