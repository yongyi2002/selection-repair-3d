E7 click protocol: 8000-step handoff

Team-approved scope: B trains all 15 click PointNet++ runs from scratch on the same machine using the unified entry. A owns E7 subset design and result verification; C owns model replay and downstream evaluation. A's existing local 8000-step runs remain exploratory evidence, not replacements for B's formal runs.

For E7, use seeds 0/1/2 and 8000 total updates at p025, p050 and p100. p100 reuses B's new full-training click DINO main runs. Use subset-specific PCA, never the p100 PCA for p025/p050. Preserve the original subset list and data split. The text protocol and 4000-step E6 comparison remain unchanged.

Copy e7_subsets.json to data/splits/e7_subsets.json. Config keys:
  "train_ids": {"file": "data/splits/e7_subsets.json", "key": "p025"}
  "pca": "<absolute path>/pca_p025.npz"
Use p050 equivalently. Keep each PCA JSON next to its NPZ. B's entry computes the subset-specific scalar feature scale; do not whiten or edit PCA files.

PCA compatibility is determined by manifest, train IDs and individual dino_feat/feat_vis hashes, not the historical dataset_calibration_sha256 field. All current v2.1 training feature hashes were rechecked for this handoff. Preserve PCA sidecars unchanged. If the full-training main run uses a different NPZ serialization, explicitly verify mathematical equivalence and source hashes; do not relabel its NPZ hash as the enclosed p100 hash.

Return config, audit, checkpoint, PCA copies/sidecars, results and validation predictions for every run. A will check training IDs, input provenance, PCA, step counts, seed and thresholds before aggregating E7. No test inference is authorized by this package. No files have been sent to teammates automatically.
