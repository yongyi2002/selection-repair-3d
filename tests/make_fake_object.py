"""Write a synthetic object folder that follows the file interface.

The geometry and prompts are random placeholders. Use it to develop
model and evaluation code before real objects are ready, and as a
reference example of every file in the interface.

Usage:
    python tests/make_fake_object.py outputs/fake_objects/fake_000 --seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def make(folder: Path, seed: int = 0, n: int = 2048, k: int = 12, v: int = 1, c: int = 2) -> None:
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)

    points = rng.uniform(-0.5, 0.5, size=(n, 3)).astype(np.float32)
    # Two instances share the name "leg"; one instance is "back".
    inst = np.zeros((3, n), dtype=np.uint8)
    inst[0, points[:, 0] < -0.25] = 1
    inst[1, points[:, 0] > 0.25] = 1
    inst[2, (np.abs(points[:, 0]) <= 0.25) & (points[:, 2] > 0.25)] = 1
    sets = np.stack([inst[0] | inst[1], inst[2]]).astype(np.uint8)

    feat_vis = (rng.random(n) > 0.1).astype(np.uint8)
    prompt_vis_click = ((points[None, :, 1] < 0.1) & (feat_vis[None, :] == 1)).repeat(3, 0).astype(np.uint8)

    def noisy(target: np.ndarray, vis: np.ndarray) -> np.ndarray:
        p = np.clip(0.8 * target + rng.normal(0.1, 0.15, target.shape), 0, 1).astype(np.float32)
        return p * vis

    np.save(folder / "points.npy", points)
    np.save(folder / "gt_mask_set.npy", sets)
    np.save(folder / "gt_mask_instance.npy", inst)
    np.save(folder / "feat_vis.npy", feat_vis)
    np.save(folder / "prompt_vis_click.npy", prompt_vis_click)
    for name, target, vis in [
        ("text", sets, np.broadcast_to(feat_vis, sets.shape)),
        ("click", inst, prompt_vis_click),
    ]:
        np.save(folder / f"raw_prompt_{name}_logit.npy", noisy(target, vis))
        np.save(folder / f"raw_prompt_{name}_vote.npy", (noisy(target, vis) > 0.5).astype(np.float32) * vis)
        np.save(folder / f"sim_prompt_{name}.npy", noisy(target, vis))
    dino = rng.normal(size=(n, 384)).astype(np.float32) * feat_vis[:, None]
    np.save(folder / "dino_feat.npy", dino)

    meta = {
        "object_id": folder.name,
        "category": "chair",
        "split": "train",
        "seen": True,
        "granularity_level": 1,
        "set_targets": [{"name": "leg", "instance_ids": [0, 1]}, {"name": "back", "instance_ids": [2]}],
        "instance_targets": [
            {"instance_id": 0, "name": "leg"},
            {"instance_id": 1, "name": "leg"},
            {"instance_id": 2, "name": "back"},
        ],
        "params": {"K": k, "tau": 0.01, "V": v, "C": c, "d": 4},
        "prob_definition": {"main": "logit_mean", "secondary": "vote"},
        "seeds": {"fake": seed},
        "note": "synthetic placeholder object",
    }
    cameras = {"K": k, "views": [{"view": i, "intrinsics": None, "extrinsics": None, "width": 512, "height": 512}
                                 for i in range(k)]}
    clicks = {"instances": [{"instance_id": i, "views": [0], "clicks": [], "seed": seed} for i in range(3)]}
    detections = {"set_targets": [{"name": t["name"], "views": []} for t in meta["set_targets"]]}
    for name, obj in [("meta.json", meta), ("cameras.json", cameras), ("clicks.json", clicks),
                      ("detections.json", detections)]:
        (folder / name).write_text(json.dumps(obj, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    make(args.folder, seed=args.seed)
    print(f"wrote {args.folder}")
