B / A INTEGRATION — 2026-11-25

Reviewed B branch yongyi/b-model-experiments, commit 79dfa29.
Actual CLI: python -m srepair.model.train --config CONFIG.json
There is no srepair.model.run in this commit. Config contains manifest, objects
and output; the earlier proposed --data-root/--output CLI is not the implemented
configurable entry. Paths resolve against the current working directory.

21 B unit tests passed. Tests use an exported source snapshot, so the test log
includes a harmless missing-.git message from commit-discovery fallback.
The real-data checks called B's own training_rows, prepare_pca, ObjectStore,
build_model and objective; they did NOT run the full CLI, which also evaluates val.

Three exact train subsets (74/145/290) passed with their own external PCA.
12 independent one-update checks: 3 subsets x text/click x DINO/no DINO.
Each batch contains one real and one simulated sample from an admitted train
object. Dimensions are (2,2048,73) with DINO and (2,2048,9) without DINO.
Finite forward loss/gradients, a changed parameter and invisible DINO zeros passed.
These optimizer updates test execution only, not convergence or model quality.
No real validation/test object arrays or semantic scores were read/computed.

PC1 population standard deviations (ddof=0):
p025: 10.834393921715472
p050: 10.559792637677740
p100: 10.693102285014964
All match an independent NumPy std calculation over projected float32 PC1 values,
accumulated in float64 from all matching visible train points. One scalar divides
all 64 dimensions; no whitening. PCA NPZ copies are byte-identical to A originals.

Negative checks passed: p025 with p100 PCA rejected; nontrain ID rejected even
with a recomputed internally consistent list hash. Full-train IDs equal p100.
Simulators reported by all train stores match spatial-empirical-v2.1 and
629079c179477bd4ac530475f82e9b5288151de664cb534ebc889dd487d30471.
Code review confirms the full entry records simulator and PCA provenance in
audit.json, the scale in pca.json/checkpoint, and checks train/val consistency.
Those full-CLI audit/checkpoint writes were not rerun on real validation data here.

Next: E7 uses the selected E4 configuration and registered seeds, identical update
budget across subset sizes. This check selects no final model/configuration.
No B source files or published data/PCA artifacts were modified.

Portable reproduction (new output directory required):
python check.py --repo /path/to/B-79dfa29-checkout --data /path/to/simulator_v21 \
  --pca-dir /path/to/e7_preparation --output /path/to/new-integration-output
The script uses the same checks with parameterized paths; results above came
from the original local-path invocation. No additional model selection occurred.
