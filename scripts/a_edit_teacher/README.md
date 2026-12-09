# Revision-4 training references

A owns this train-only generator. `frozen_solver.py` is byte-identical to the pilot's registered B solver. The production wrapper implements the confirmed reference rules without changing graph construction or the numerical solver. It never reads model predictions or test arrays.

Each valid target exports one NPZ containing `positions` (16, N, 3), `drags` (16, 3), and distinct `control_indices`. Positions are absolute float64 reference coordinates, not displacement; subtract the original stored points to obtain displacement. Order: 0.05h then 0.15h, within each length +x, -x, +y, -y, +z, -z, +(x+z)/sqrt(2), -(x+z)/sqrt(2). Original point order is unchanged.

An empty reference anchor set, unconstrained graph component or any failed/non-finite solve invalidates the entire target, for all 16 drags and every downstream method. No partial target is published. Invalid IDs/reasons are retained in audit records; consumers must share this validity mask. Data/schema errors stop the batch rather than silently removing objects. Interrupted objects are recomputed under identical settings; a completed object's files must pass hashes before reuse. No held-out retry is implemented or authorized.

`registration.json` binds all train inputs, source files, environment and confirmed protocol. Output is per-object atomic audit plus per-target atomic NPZ. An exclusive lock prevents duplicate controllers. Four processes each use one numerical-library thread; measured throughput is recorded, not assumed.

Run `test_reference.py` before generation. The six boundary tests cover empty masks, off-target controls excluded from distance geometry, empty anchors, disconnected unconstrained components, target-wide failure, duplicate controls and exact constraints. These synthetic tests do not establish naturalness.

No new holdout is selected by this generator. Its IDs and deduplication evidence must be frozen separately before editing-network training. The frozen study and original teacher pilot are unchanged.

## Seen-val scope extension

The generator now accepts --split val for the exact 55 original seen-val objects, under a separate approval and output directory. Original test is rejected. Reference and frozen solver source bytes are unchanged from the train delivery. This exports development references for lambda selection, screening and independent replay; it is not new held-out evaluation. The original train archive and its historical registration remain unchanged.
