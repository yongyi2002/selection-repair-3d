# A's local interactive demo

## Complete selection and drag-editing studio

The page has three sections: selection inference, fixed stretch/bend on points
and source meshes, and a separate learned drag comparison. The latter computes
raw + hard ARAP, repair + hard ARAP, repair + soft ARAP, network A and network B.
It uses only the six registered seen-val objects, repair seed 0 and editing seed
0. It is a development demonstration, not another evaluation batch.

Add `edit_checkpoint_A`, `edit_checkpoint_B` and `edit_pca` to the local paths
JSON to enable drag editing. Paths resolve against that JSON. Use the accepted
rev4 A/B seed-0 20,000-update checkpoints and B's registered full-train PCA.
The adapter rejects other checkpoint/PCA hashes. `frozen_edit/` contains exact
source copies from `1a64545`, with file hashes in its manifest; no files under
`src/` are changed. Feature construction calls the original function through a
GT-free view, without instantiating the training/reference reader.

Workflow: select Click protocol, choose a recorded target, click **Repair
recorded prompt**, choose a drag direction and 5% or 15% of object height,
then **Compute comparison**. This uses the target's documented GT-assisted
click coordinates from `clicks.json`, snapped to nearest sampled points and
deduplicated. It does not load GT masks or teacher positions. Manual live-click
inputs and text are supported in the selection section but deliberately not
passed into this recorded-control drag workflow.

Drag results are computed on request, not loaded from saved evaluation
coordinates. Rotating a view does not rerun inference. All methods share the
same control override. Soft ARAP uses lambda (100,1), 20 iterations and the
frozen 8-NN graph. Network B includes that soft result as its residual input.
The displayed network-only timing is accompanied by B's soft-ARAP prerequisite
time. First-use checkpoint loading is not part of the per-method timing.

This single-drag CPU forward pass is not claimed bitwise identical to the
original 16-drag batched evaluation or its three-seed average. The page states
that both networks failed the registered held-out success criterion. No GT
scores or cherry-picked success claims are displayed. Drag panels are point
clouds; source-mesh stretch/bend remains a separate display operation.

Save a drag comparison PNG or the full JSON session, which includes positions,
controls, drag, source selection session, model hashes and timing. Server-side
records are stored under `drag_interactions/`. These are demo records, not
formal test outputs.

Validation (requires local accepted model/data paths):

```bash
python scripts/a_demo/verify_drag_demo.py --config /path/to/local-paths.json --output /path/to/validation.json
```

This exercises six objects at two drags each and checks finite output and exact
controls, with an explicit guard rejecting GT/reference array loads. It does
not score predictions or select objects based on their performance.

This standalone local server uses the integrated `srepair.demo.single_object`
wrapper. It does not change `model/`, evaluation code, frozen configurations,
or the test registry. All six allowed objects must explicitly have `split: val`.
The registered seed-0 checkpoints and pretrained weight hashes are checked.

## Setup

Install the demo dependencies into a fresh environment from the repository root:

```bash
python -m venv .venv-demo
source .venv-demo/bin/activate
pip install -r envs/requirements-demo.txt
```

The file lists Flask, Pillow, SciPy, NumPy, Numba, PyTorch/torchvision,
transformers and official Segment Anything. The development environment used Python 3.13,
torch 2.10.0, torchvision 0.25.0 and transformers 5.3.0 on CPU. This is a local
demo, not a production service.

1. Obtain the accepted simulator v2.1 data and the B checkpoint packages.
2. Keep each checkpoint next to its original `pca.npz` and `pca.json`.
3. Obtain official SAM ViT-H (`sam_vit_h_4b8939.pth`) and the pinned local
   Grounding-DINO base snapshot, revision
   `12bdfa3120f3e7ec7b434d90674b3396eccf88eb`.
   Place them as listed in `weights_manifest.json` under the configured weights
   directory. The server never downloads models. It verifies all listed hashes
   before enabling live SAM inference.
4. Copy `paths.example.json` to a private local file and edit its paths.
   Relative paths resolve against that JSON's directory. Do not commit it.
5. Run from the repository root:

```bash
python scripts/a_demo/serve.py --config /path/to/local-paths.json --port 8768
```

Open `http://127.0.0.1:8768/`. The server binds only to loopback. If the port is
already used, stop that server or choose another port. There is no cloud cost.

## Modes and provenance

- **Generate & repair now:** generate a SAM/Grounding-DINO prompt, lift it and
  run the frozen repair model now. RGB renders, geometry, visibility and DINO
  features are cached. SAM image embeddings are cached by object/view.
- **Load documented replay clicks:** fill stored GT-assisted benchmark click
  coordinates for the first target; no inference is performed by this button.
  Press Generate afterwards. This is not a human usability experiment.
- **Repair recorded prompt:** load archived prompt probabilities and run repair.
- **Manual image clicks:** 1–3 new positive clicks in one view. Behavior is
  exploratory. A benchmark replay modified manually gets a mixed-origin label.

Negative-click explorations are reported separately, not exposed as a validated
multi-round feature. The model does not have a signed correction channel.
The browser applies a fixed point-cloud LBS proxy. It does not guarantee mesh
connectivity or collision freedom. Both panels use the same operator.

Session exports identify input origin, server log ID, seed, threshold, timing,
operator and cache status. Server logs record provenance as client-declared,
not independently verified. There are no GT masks in the inference pipeline.

## Optional mesh view

Below the two point clouds, the page can show the same edit on each object's
source mesh. Set `meshes` in the paths JSON to a folder holding
`<object_id>.glb` for the six objects. They are the PartNeXt meshes the dataset
was built from (`AuWang/PartNeXt_mesh`, revision
`62f25b9b9313713f5ff854701b0f0446a096c51f`, path
`glbs/<type_id>/<object_id>.glb`). Each file is checked against `mesh_sha256`
in the object's metadata before use. Without `meshes`, the page shows point
clouds only. The browser uses the vendored three.js r128 and MIT license in `vendor/`;
no CDN access is needed. Source URL and SHA-256 are in `vendor/manifest.json`.

`mesh_transfer.py` copies point weights to the mesh for display:

1. Every sampled point records its source face (`sample_face_ids.npy`). The
   loader first checks that every point lies on its recorded face.
2. Vertices are welded by position. A vertex of a sampled face takes the mean
   weight of the points on its incident faces.
3. Other vertices take the weight of the nearest such vertex along mesh edges,
   within the welded graph. Position welding can join touching source parts.
   A part with no sampled face takes the nearest point in space, which can
   borrow a weight from a different part. This is a display fallback.

Hard mode thresholds point probabilities before the transfer, so vertices on
a selection boundary can carry fractional weights. The mesh view is a display
of the point predictions, not a mesh segmentation, and adds no evaluation
result. Few samples on a large surface can color a large region, so errors
look larger on the mesh than on the points.

```bash
python scripts/a_demo/mesh_transfer.py --objects /path/to/objects --meshes /path/to/meshes
```

This prints, for each mesh, the face count, welded vertices, sampled faces,
vertices filled from the nearest point and the largest point-to-face distance.

## Checks and presentation

```bash
python scripts/a_demo/test_safety.py
python scripts/a_demo/test_mesh_transfer.py
```

See `docs/a_demo/README.md`, `docs/a_demo/validation.json` and
`docs/a_demo/WALKTHROUGH.txt`. Include both a successful and failed case.
Do not present warm cached timing as cold preprocessing latency.

## Registered raw thresholds (review correction)

Hard raw masks use 0.1 for click and 0.5 for text. Repair uses the saved
checkpoint threshold. Thresholds are returned by the server, displayed in the
status, and included in session/server logs. Soft weights remain unchanged.
The six-case corrected table is in `docs/a_demo/raw_threshold_review`.
The original evidence is preserved; this is a post-review reporting correction.
Cached target validation uses explicit ValueError, including under Python -O.

Integration correction: undirected edges are deduplicated before constructing
the distance graph so shared triangle edges do not multiply path lengths.
