# Single-object inference for the demo

`single_object.py` runs one frozen B checkpoint on one object at a time,
without ground truth. It is a wrapper layer: nothing under `srepair.model` is
changed, so the model code hashes recorded in every run audit stay valid.

## What is reused

The object's arrays are placed in a minimal `ObjectStore` cache and
`srepair.model.experiment.infer` is called. Representation, neighborhood
statistics, DINO projection with the training-only PCA and feature scale,
target batching and point order are therefore the batch code itself. The
checkpoint's weights, configuration and saved output threshold are used as
they are; nothing is refit. PCA and scale go through the same hash and audit
checks as `srepair.model.predict`.

## Usage

```python
from srepair.demo.single_object import FrozenRepairModel, load_cached_object

model = FrozenRepairModel('outputs/click8000/runs/main_dino/seed0/checkpoint.pt')
arrays, meta = load_cached_object(objects_root, object_id, model.protocol)  # val objects only
result = model.predict(**arrays, object_id=object_id)
result['probabilities']  # (targets, points) float32
result['masks']          # probabilities >= the frozen output threshold
result['seconds']        # {'prepare': ..., 'model': ...}
```

For live input, call `model.predict(points=..., feat_vis=..., prompts=...,
vis=..., dino_feat=...)` with arrays shaped as described in the module
docstring. `vis` is required for click and must be omitted for text.
`load_cached_object` accepts only objects whose `meta.json` says `split: val`;
test, train and objects without a split are refused.

The demo uses one registered seed. Its results are separate from the
three-seed experiment results.

## Equivalence check

```bash
PYTHONPATH=src python -m srepair.demo.single_object \
  --checkpoint outputs/click8000/runs/main_dino/seed0/checkpoint.pt \
  --objects PATH/TO/objects
```

This reruns every seen-val object through the wrapper and compares the result
with the run's saved `val/identity` predictions. It exits with an error unless
every array is bitwise equal. Equality holds when all targets of an object are
passed together in their original order, because targets are batched by the
configured batch size. A single target passed alone may differ by
floating-point rounding.

## Timing

`seconds.prepare` covers input checks, the neighbor search and the DINO
projection. `seconds.model` covers feature assembly and the forward pass.
Neither includes rendering, 2D segmentation, DINO feature extraction or
lifting, which happen before this step and must be timed separately.
