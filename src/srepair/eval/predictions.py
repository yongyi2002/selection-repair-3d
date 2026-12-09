"""Strict, pickle-free per-object prediction interchange for B/C handoff.

Scores are float32 (targets, points). Sidecars bind protocol, point order and
target order, so files from another sampling or protocol cannot silently score.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _identity(object_dir, protocol):
    if protocol not in ("text", "click"):
        raise ValueError("protocol must be text or click")
    folder = Path(object_dir)
    meta = json.loads((folder / "meta.json").read_text())
    targets = meta["set_targets" if protocol == "text" else "instance_targets"]
    encoded = json.dumps(targets, sort_keys=True, separators=(",", ":")).encode()
    points = np.load(folder / "points.npy", mmap_mode="r", allow_pickle=False)
    return {
        "format_version": 1, "object_id": meta["object_id"],
        "protocol": protocol, "split": meta["split"],
        "shape": [len(targets), len(points)],
        "points_sha256": file_sha256(folder / "points.npy"),
        "target_order_sha256": hashlib.sha256(encoded).hexdigest(),
        "prompt_version": meta.get("prompt_version", "unspecified"),
        "real_prompt_sha256": file_sha256(folder / f"raw_prompt_{protocol}_logit.npy"),
        "prompt_visibility_sha256": file_sha256(folder / ("feat_vis.npy" if protocol == "text" else "prompt_vis_click.npy")),
    }


def _validate(scores, shape):
    a = np.asarray(scores)
    if list(a.shape) != list(shape) or a.dtype.kind != "f":
        raise ValueError(f"Expected floating scores of shape {shape}, got {a.shape}/{a.dtype}")
    if not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
        raise ValueError("Prediction probabilities must be finite and in [0,1]")
    return a.astype(np.float32)


def write_prediction(output_dir, object_dir, protocol, scores):
    """Create OBJECT.npy + OBJECT.json, refusing to replace existing evidence."""
    identity = _identity(object_dir, protocol)
    a = _validate(scores, identity["shape"])
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / (identity["object_id"] + ".npy")
    sidecar = path.with_suffix(".json")
    if path.exists() or sidecar.exists():
        raise FileExistsError(path)
    with path.open("xb") as stream:
        np.save(stream, a, allow_pickle=False)
    identity["prediction_sha256"] = file_sha256(path)
    with sidecar.open("x") as stream:
        json.dump(identity, stream, indent=2)
    return path


def read_prediction(input_dir, object_dir, protocol):
    """Validate shape, point/target order and real-prompt identity before scoring."""
    expected = _identity(object_dir, protocol)
    path = Path(input_dir) / (expected["object_id"] + ".npy")
    actual = json.loads(path.with_suffix(".json").read_text())
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f"Prediction identity mismatch: {path}: {key}")
    if file_sha256(path) != actual.get("prediction_sha256"):
        raise ValueError(f"Prediction checksum mismatch: {path}")
    return _validate(np.load(path, allow_pickle=False), expected["shape"])
