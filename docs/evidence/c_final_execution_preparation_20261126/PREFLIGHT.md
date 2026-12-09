# Final evaluation operational preflight

Metadata/runtime preflight passed. No dataset array, GT array or RGB bytes were opened; no model was instantiated and no inference, training or cloud action was performed.

- Original manifest/release/calibration hashes match the approved identities. Population is train 290, seen-val 55, seen-test 55 and unseen-test 100. All 210 val/test folders have the 20 required core/RGB paths, with 4,200 inventory entries and zero missing paths/hashes. This verifies availability and the existing inventory, not fresh input-byte integrity.
- All 57 original checkpoint paths exist; the prior 277-file C integrity audit remains available.
- Official Point-SAM weights were rehashed: 1,244,245,632 bytes, SHA `bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2`. Source `25f4fd9` is clean. The selected portable backend import chain succeeds without constructing a model.
- Point-SAM requires the existing `work/pointsam/deps` directory on `PYTHONPATH`. The base venv alone lacks timm/safetensors; no installation is needed. Missing optional einops/omegaconf/graph packages are not used by the selected backend.
- Host has 10 logical CPUs and 24 GiB physical memory. `memory_pressure` reported 66% free and the filesystem has 533.2 GiB free. Four OMP/MKL threads per worker match prior execution.
- Historical full 55-object Point-SAM inference took 37.83 seconds for 239 text/460 click targets; a two-object CLI smoke took 6.96 seconds. Previous 55-object checkpoint replays took roughly 1.2–3.6 seconds for small controls and 4.3–5.2 seconds for click PointNet++. These are prior measured paths, not a promised finish time for new full orchestration/249-condition statistics.
- The canonical branch is correct. The intended local and remote freeze tag did not exist at check time. No tag was created or moved.

Use fresh actual Point-SAM inference for the full validation rehearsal where practical; historical timing indicates it is inexpensive. Root controls the immutable-tag and synthetic/val gate before real-test input access. Exact observations, hashes, paths and timing provenance are in `preflight.json`.
