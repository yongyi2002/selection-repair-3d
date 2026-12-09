"""Per-object file interface (single source of truth).

Every object lives in its own folder ``<data_root>/objects/<object_id>/``.
All per-point arrays share the same sampled point set of size N.

An object can carry several targets:
  * set targets (text protocol): one per part name, the union of all
    instances with that name at the frozen granularity. Shape (S, N).
  * instance targets (click protocol): one per part instance. Shape (I, N).
The row order of every (S, N) / (I, N) array follows ``meta.json``
(``set_targets`` / ``instance_targets``).

This refines spec section 5, which lists single (N,) arrays per file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# Axis tags used in shapes below.
N = "N"  # number of sampled points
S = "S"  # number of set targets (text protocol)
I = "I"  # number of instance targets (click protocol)


@dataclass(frozen=True)
class ArraySpec:
    name: str
    shape: tuple
    dtype_kind: str  # numpy dtype.kind: 'f' float, 'u' unsigned int, 'b' bool
    value_range: Optional[tuple] = None  # inclusive (lo, hi)
    binary: bool = False
    required: bool = True
    note: str = ""


ARRAYS = [
    ArraySpec("points.npy", (N, 3), "f", note="xyz in the object's canonical frame"),
    ArraySpec("gt_mask_set.npy", (S, N), "u", (0, 1), binary=True,
              note="text protocol target: union of same-name instances"),
    ArraySpec("gt_mask_instance.npy", (I, N), "u", (0, 1), binary=True,
              note="click protocol target: single instance"),
    ArraySpec("feat_vis.npy", (N,), "u", (0, 1), binary=True,
              note="visible in at least one of all K views"),
    ArraySpec("prompt_vis_click.npy", (I, N), "u", (0, 1), binary=True,
              note="visible in at least one of the V click views (text protocol uses feat_vis)"),
    ArraySpec("raw_prompt_text_logit.npy", (S, N), "f", (0.0, 1.0),
              note="main definition: sigmoid(SAM logit) averaged over visible prompt views"),
    ArraySpec("raw_prompt_text_vote.npy", (S, N), "f", (0.0, 1.0),
              note="secondary definition: binary-mask vote fraction"),
    ArraySpec("raw_prompt_click_logit.npy", (I, N), "f", (0.0, 1.0)),
    ArraySpec("raw_prompt_click_vote.npy", (I, N), "f", (0.0, 1.0)),
    ArraySpec("sim_prompt_text.npy", (S, N), "f", (0.0, 1.0),
              note="protocol-matched simulator, generated only where prompt_vis = 1"),
    ArraySpec("sim_prompt_click.npy", (I, N), "f", (0.0, 1.0)),
    ArraySpec("sim_prompt_legacy_text.npy", (S, N), "f", (0.0, 1.0), required=False,
              note="legacy simulator, supplementary only"),
    ArraySpec("sim_prompt_legacy_click.npy", (I, N), "f", (0.0, 1.0), required=False),
    ArraySpec("dino_feat.npy", (N, 384), "f",
              note="DINOv2 ViT-S/14, averaged over visible views; zeros where feat_vis = 0"),
]

JSON_FILES = {
    "meta.json": "object metadata, target lists, protocol parameters, seeds",
    "cameras.json": "intrinsics/extrinsics/image size for each of the K views",
    "clicks.json": "click views, pixel coordinates, 3D point indices, seed per instance",
    "detections.json": "per set target and view: boxes, scores, detected flag",
}

# Depth maps are large; they stay on AWS/S3 and are only required with --full.
DEPTH_DIR = "depth"  # depth/view_XX.npy, one per view

META_REQUIRED_KEYS = [
    "object_id",
    "category",
    "split",            # "train" | "val" | "test"
    "seen",             # bool; unseen categories may only appear in "test"
    "granularity_level",
    "set_targets",      # list of {"name": str, "instance_ids": [int, ...]}
    "instance_targets",  # list of {"instance_id": int, "name": str}
    "params",           # {"K", "tau", "V", "C", "d"} as frozen in configs/protocol.yaml
    "prob_definition",  # {"main": "logit_mean", "secondary": "vote"}
    "seeds",            # dict of generator seeds
]

SPLITS = ("train", "val", "test")
