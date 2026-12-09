# Complete available-checkpoint synthetic aggregation

All **93 currently supplied checkpoint paths** have separate original-CLI forward evidence. Their **285 original condition cells / 570 prediction arrays** are now audited together from retained native exports. This merge performs no new forward inference or training, and does not access real test arrays.

The newly supplied six E1 raw-trained checkpoints provide genuine raw-trained repair predictions for **each of the nine original conditions**. For both text and click, augment/binary/rank are paired with raw under exactly the same condition, using matching seeds0/1/2. There are108 protocol × condition × artificial group × comparison cells. The E1 training configuration differs only in representation; training-subset, PCA and feature-scale provenance match. Each model keeps its own original validation-selected output threshold, and binary input threshold stays frozen in config.

`E1_PAIRING_COVERAGE.csv` records every comparison and the exact raw-condition export-config SHA for each seed. Full native per-target/object/category/seed aggregation and paired intervals are in `aggregate/summary.json`.

**These are interface smoke results only.** Both objects were copied from seen validation; the seen/unseen split is artificial. With only one object per artificial group, the20-resample confidence intervals are degenerate and must not be interpreted as generalization evidence. Formal validation results and their confidence intervals belong to the separate55-object audit, not this smoke.

The prior81 and appended text-E7-six forward results remain untouched. Only the six newly received E1 raw checkpoints were additionally forwarded. All model tensors/configs/PCA/thresholds remain original; temporary synthetic copies change only top-level manifest binding. The official test registry remains a team decision; this inventory is not its freeze.
