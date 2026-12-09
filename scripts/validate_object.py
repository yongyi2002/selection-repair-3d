"""Validate object folders against the file interface in srepair.io.schema.

Usage:
    python scripts/validate_object.py data/objects/<object_id> [more folders...]
    python scripts/validate_object.py --all data/objects
    python scripts/validate_object.py --full data/objects/<object_id>   # also require depth maps

Exit code is non-zero if any folder fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srepair.io import schema  # noqa: E402


def _load_json(path: Path, errors: list) -> dict | None:
    if not path.exists():
        errors.append(f"missing {path.name}")
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        errors.append(f"{path.name}: invalid JSON ({exc})")
        return None


def _resolve_shape(shape: tuple, dims: dict) -> tuple:
    return tuple(dims.get(d, d) if isinstance(d, str) else d for d in shape)


def validate(folder: Path, full: bool = False) -> list[str]:
    errors: list[str] = []
    if not folder.is_dir():
        return [f"not a directory: {folder}"]

    meta = _load_json(folder / "meta.json", errors)
    for name in ("cameras.json", "clicks.json", "detections.json"):
        _load_json(folder / name, errors)

    dims = {}
    if meta is not None:
        missing = [k for k in schema.META_REQUIRED_KEYS if k not in meta]
        if missing:
            errors.append(f"meta.json missing keys: {missing}")
        if meta.get("split") not in schema.SPLITS:
            errors.append(f"meta.json split must be one of {schema.SPLITS}")
        if meta.get("seen") is False and meta.get("split") != "test":
            errors.append("unseen-category objects may only be in the test split")
        dims[schema.S] = len(meta.get("set_targets", []))
        dims[schema.I] = len(meta.get("instance_targets", []))

    arrays = {}
    points_path = folder / "points.npy"
    if points_path.exists():
        dims[schema.N] = np.load(points_path, mmap_mode="r").shape[0]
    else:
        errors.append("missing points.npy")

    for spec in schema.ARRAYS:
        path = folder / spec.name
        if not path.exists():
            if spec.required:
                errors.append(f"missing {spec.name}")
            continue
        arr = np.load(path, mmap_mode="r")
        arrays[spec.name] = arr
        expected = _resolve_shape(spec.shape, dims)
        if any(isinstance(d, str) for d in expected):
            errors.append(f"{spec.name}: cannot resolve shape {spec.shape} (meta.json or points.npy missing)")
        elif arr.shape != expected:
            errors.append(f"{spec.name}: shape {arr.shape}, expected {expected}")
        if arr.dtype.kind != spec.dtype_kind and not (spec.dtype_kind == "u" and arr.dtype.kind in "biu"):
            errors.append(f"{spec.name}: dtype {arr.dtype}, expected kind '{spec.dtype_kind}'")
        if arr.size and arr.dtype.kind in "fiub":
            a = np.asarray(arr)
            if not np.all(np.isfinite(a)):
                errors.append(f"{spec.name}: contains NaN or inf")
            if spec.value_range is not None:
                lo, hi = spec.value_range
                if a.min() < lo or a.max() > hi:
                    errors.append(f"{spec.name}: values outside [{lo}, {hi}]")
            if spec.binary and not np.isin(a, (0, 1)).all():
                errors.append(f"{spec.name}: must be binary 0/1")

    # Cross-file consistency: prompts must be 0 wherever the prompt is not visible.
    def _check_zero_outside(prompt_name: str, vis: np.ndarray | None):
        if prompt_name not in arrays or vis is None:
            return
        p = np.asarray(arrays[prompt_name])
        v = np.broadcast_to(vis, p.shape)
        if p.shape == v.shape and np.any(p[v == 0] != 0):
            errors.append(f"{prompt_name}: nonzero values where prompt_vis = 0")

    feat_vis = np.asarray(arrays["feat_vis.npy"]) if "feat_vis.npy" in arrays else None
    click_vis = np.asarray(arrays["prompt_vis_click.npy"]) if "prompt_vis_click.npy" in arrays else None
    for name in ("raw_prompt_text_logit.npy", "raw_prompt_text_vote.npy", "sim_prompt_text.npy"):
        _check_zero_outside(name, feat_vis)
    for name in ("raw_prompt_click_logit.npy", "raw_prompt_click_vote.npy", "sim_prompt_click.npy"):
        _check_zero_outside(name, click_vis)
    if feat_vis is not None and click_vis is not None and click_vis.shape[-1] == feat_vis.shape[0]:
        if np.any((click_vis == 1) & (feat_vis[None, :] == 0)):
            errors.append("prompt_vis_click has points that are not in feat_vis")
    if "dino_feat.npy" in arrays and feat_vis is not None:
        f = np.asarray(arrays["dino_feat.npy"])
        if f.shape[0] == feat_vis.shape[0] and np.any(f[feat_vis == 0] != 0):
            errors.append("dino_feat.npy: nonzero features where feat_vis = 0")

    if full:
        depth_dir = folder / schema.DEPTH_DIR
        k = (meta or {}).get("params", {}).get("K")
        if not depth_dir.is_dir():
            errors.append("missing depth/ (required with --full)")
        elif k is not None and len(list(depth_dir.glob("view_*.npy"))) != k:
            errors.append(f"depth/: expected {k} view_*.npy files")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--all", action="store_true", help="treat each path as a parent of object folders")
    parser.add_argument("--full", action="store_true", help="also require depth maps")
    args = parser.parse_args()

    folders = []
    for p in args.paths:
        folders.extend(sorted(x for x in p.iterdir() if x.is_dir()) if args.all else [p])

    n_bad = 0
    for folder in folders:
        errs = validate(folder, full=args.full)
        if errs:
            n_bad += 1
            print(f"FAIL {folder}")
            for e in errs:
                print(f"  - {e}")
        else:
            print(f"OK   {folder}")
    print(f"\n{len(folders) - n_bad}/{len(folders)} folders passed")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
