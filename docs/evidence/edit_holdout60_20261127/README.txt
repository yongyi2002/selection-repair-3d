Post-freeze edit extension: frozen new-object list and dedup evidence

60 objects: Bookcase, Chair, Lamp, Mug, Sofa, Table, 10 each. Selected from 72 structurally screened candidates in the predeclared order. One candidate was rejected against the original500 by the registered heuristic. No candidate-internal near duplicates were found. The remaining nonselected candidates are reserves only; no automatic post-freeze substitution is allowed.

Identity checks preceded geometry checks. Only old points.npy and previously built identity metadata were read for comparison; no old GT, prompts, features, predictions, metrics or logs were used. Authority: team Clarification1 relayed by the user, accepted by A in this chat. The local remote ref did not yet contain that clarification, so no unverified clarification commit is claimed.

registration.json fixes the algorithm, thresholds and source hash before distance calculation. audit.json records each candidate's nearest original by descriptor distance across500 and all registered shortlisted geometric comparisons. The nearest descriptor is not necessarily the nearest shape by Chamfer distance. The method is a PCA/sign-permutation approximate near-duplicate heuristic, not proof of uniqueness or invariance to all possible rotations/symmetries.

Frozen list: frozen_holdout60.json. Original and candidate signature outputs, old geometry hashes, rejection evidence and source are included. File hashes: SHA256.json. No edited outcomes or prompt scores influenced selection. Full preprocessing remains to be benchmarked and completed; these are not yet model-ready data. Only new-object transfer within these seen categories can be claimed.

Metadata clarification (post-freeze documentation correction)

The per-object geometry_near_duplicate_check="pending" fields in frozen_holdout60.json are stale candidate-stage metadata. They do not describe the completed audit. audit.json is authoritative, keyed by object_id: all 60 selected objects have completed records with rejected=false and exact_identity_duplicate=false. status_clarification.json binds both files by SHA-256. The frozen manifest bytes, selected IDs and processing-job input hash are unchanged. selected60_pending_freeze.json is a historical intermediate, not the final list.

Clarification 1: the team reports commit 7d71d04 on yongyi/b-model-experiments. A confirms its geometry-only deduplication rules as provided in the team message. This commit has not yet been fetched locally; the earlier registration remains an unmodified record of the authority available before computation. Reference: https://github.com/yongyi2002/selection-repair/commit/7d71d04

Preprocessing has subsequently started on local CPU. These list/audit artifacts are not a completed model-ready dataset. Full output validation and reference generation remain separate deliverables.
