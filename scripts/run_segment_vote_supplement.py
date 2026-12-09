"""Controlled, fixed-setting segment-vote rehearsal / supplementary test batch.

The original segmentation, voting, metrics, prediction interchange and statistics
modules are reused unchanged. This adapter never calibrates or retrains. A test
batch needs a confirmed plan and a separately released, hash-bound admission.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import scipy

from srepair.baselines.segment_vote import normal_segments, oracle_segments, vote
from srepair.eval.metrics import mask_metrics
from srepair.eval.predictions import file_sha256, write_prediction
from srepair.eval.stats import aggregate_target_records, summarize_runs, paired_comparison

ROOT = Path(__file__).resolve().parents[1]
PROTOCOLS = ("text", "click")
METHODS = ("segvote", "segvote_oracle")
METRICS = ("iou", "precision", "recall")
FILES = frozenset(("points.npy", "meta.json", "raw_prompt_text_logit.npy",
                   "raw_prompt_click_logit.npy", "feat_vis.npy", "prompt_vis_click.npy",
                   "gt_mask_set.npy", "gt_mask_instance.npy"))
SETTINGS = {"k": 16, "min_size": 8, "max_angle_deg": 10.0, "max_curvature": .1,
            "thresholds": {"segvote": {"text": .5, "click": .3},
                           "segvote_oracle": {"text": .6, "click": .4}}}
PAIRS = (("segvote", "raw"), ("segvote", "smooth16"), ("main", "segvote"),
         ("segvote_oracle", "segvote"), ("segvote_oracle", "main"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    path = Path(path)
    return json.loads(gzip.decompress(path.read_bytes())) if path.suffix == ".gz" else json.loads(path.read_text())


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def git_identity():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    return head, status


def now():
    return datetime.now(timezone.utc).isoformat()


def append_log(path, record, *, exclusive=False):
    with Path(path).open("xb" if exclusive else "ab") as stream:
        stream.write((json.dumps({"time": now(), **record}, sort_keys=True,
                                 allow_nan=False) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())


def preflight(plan_path, *, mode, objects, output, batch_log, references=None, release_path=None):
    """Admission precedes all object-file reads and all output/log creation."""
    require(mode in ("rehearse", "test"), "Unknown batch mode")
    plan = read_json(plan_path)
    head, git_status = git_identity()
    if mode == "test":
        require(plan.get("status") == "confirmed", "Test plan is not confirmed")
        require(release_path is not None, "A separate test release is required")
        release = read_json(release_path)
        require(release.get("status") == "released", "Batch has not been released")
        require(release.get("plan_sha256") == file_sha256(plan_path), "Release plan hash mismatch")
        require(release.get("execution_commit") == head, "Released execution commit mismatch")
        if release.get("authorization_mode") == "user_direct":
            require(plan.get("authorization_mode") == "user_direct",
                    "Direct user authorization mode differs from plan")
            authorization = release.get("user_authorization")
            require(isinstance(authorization, str) and bool(authorization.strip()),
                    "Direct user authorization is required")
            require(authorization == plan.get("user_authorization"),
                    "Direct user authorization differs from plan")
            require(plan.get("runtime", {}).get("aws_full_val_rehearsal_required_before_test") is False,
                    "Direct user authorization requires the rehearsal override to be explicit")
        else:
            for key in ("a_confirmation", "c_confirmation"):
                require(isinstance(release.get(key), str) and bool(release[key].strip()),
                        "Missing " + key)
        require(not git_status, "Test checkout must be clean")
        require(str(Path(output).resolve()) == str(Path(plan["paths"]["test_output"]).resolve()),
                "Test output path differs from registration")
        require(str(Path(batch_log).resolve()) == str(Path(plan["paths"]["test_batch_log"]).resolve()),
                "Test batch log differs from registration")
        require(references is not None, "Frozen scored references are required")
        require(file_sha256(references) == plan.get("reference_sha256"),
                "Frozen reference hash mismatch")
    require(plan.get("settings") == SETTINGS, "Settings differ from the fixed baseline")
    code = plan.get("code_sha256")
    require(isinstance(code, dict) and bool(code), "Code bindings are required")
    for name, expected in code.items():
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT), "Code path leaves checkout")
        require(file_sha256(path) == expected, "Code hash mismatch: " + name)
    runtime = plan.get("runtime", {})
    if "python_major_minor" in runtime:
        require(list(sys.version_info[:2]) == runtime["python_major_minor"],
                "Python major/minor differs from registration")
    versions = {"numpy": np.__version__, "scipy": scipy.__version__}
    for package, version in runtime.get("package_versions", {}).items():
        require(package in versions and versions[package] == version,
                "Package version differs from registration: " + package)
    for key, value in runtime.get("thread_environment", {}).items():
        require(os.environ.get(key) == str(value), "Thread environment mismatch: " + key)
    if mode == "test" and runtime.get("aws_full_val_rehearsal_required_before_test"):
        proof_hash = release.get("aws_rehearsal_receipt_sha256")
        require(isinstance(proof_hash, str) and len(proof_hash) == 64,
                "AWS full-val rehearsal receipt hash is required")
        proof_path = Path(plan["paths"]["aws_val_output"]) / "receipt.json"
        require(proof_path.is_file() and file_sha256(proof_path) == proof_hash,
                "AWS full-val rehearsal receipt hash mismatch")
        proof = read_json(proof_path)
        require(proof.get("mode") == "rehearse" and proof.get("complete") is True,
                "AWS full-val rehearsal did not complete")
        require(proof.get("plan_sha256") == file_sha256(plan_path),
                "AWS full-val rehearsal plan mismatch")
        require(proof.get("head") == head and proof.get("git_status_porcelain") == "",
                "AWS full-val rehearsal checkout mismatch")
        require(proof.get("code_sha256") == code, "AWS full-val rehearsal code mismatch")
        val = plan["objects"]["val"]
        counts = {"objects": len(val), "seen": sum(r["seen"] for r in val),
                  "unseen": sum(not r["seen"] for r in val)}
        require(proof.get("counts") == counts, "AWS full-val rehearsal coverage mismatch")
        if "expected_val_targets" in plan:
            require(proof.get("targets") == plan["expected_val_targets"],
                    "AWS full-val rehearsal target coverage mismatch")
    for path in (Path(output), Path(batch_log)):
        require(not path.exists() and not path.is_symlink(), "Batch path already exists: " + str(path))
    require(not Path(batch_log).resolve().is_relative_to(Path(output).resolve()),
            "Batch log must be outside output directory")
    split = "val" if mode == "rehearse" else "test"
    selected = plan["objects"][split]
    require(isinstance(selected, list) and bool(selected), "Explicit object list is required")
    ids = set()
    for row in selected:
        oid = row["object_id"]
        require(isinstance(oid, str) and bool(oid) and Path(oid).name == oid
                and oid not in (".", "..") and oid not in ids, "Invalid/duplicate object ID")
        ids.add(oid)
        require(type(row["seen"]) is bool and isinstance(row["category"], str)
                and bool(row["category"]), "Invalid category/seen identity")
        require(split == "test" or row["seen"], "Validation rehearsal must use seen objects")
        require(set(row["files"]) == FILES, "Registered input file set is incomplete")
        require(all(isinstance(h, str) and len(h) == 64 and
                    all(c in "0123456789abcdef" for c in h) for h in row["files"].values()),
                "Invalid input hash")
    expected = plan.get("expected_counts", {}).get(split, {})
    actual = {"objects": len(selected), "seen": sum(r["seen"] for r in selected),
              "unseen": sum(not r["seen"] for r in selected)}
    for name, value in expected.items():
        if name in actual:
            require(actual[name] == value, "Object coverage mismatch: " + name)
    return plan, selected, {"head": head, "git_status_porcelain": git_status,
                            "plan_sha256": file_sha256(plan_path), "mode": mode,
                            "objects_root": str(Path(objects).resolve()),
                            "output": str(Path(output).resolve()), "batch_log": str(Path(batch_log).resolve()),
                            "counts": actual, "python": sys.version, "platform": platform.platform(),
                            "numpy": np.__version__, "scipy": scipy.__version__,
                            "code_sha256": code, "thread_environment": runtime.get("thread_environment", {})}


def checked_inputs(objects, row, split, n_points):
    folder = Path(objects) / row["object_id"]
    hashes = {}
    for name, expected in row["files"].items():
        hashes[name] = file_sha256(folder / name)
        require(hashes[name] == expected, f"Input hash mismatch: {row['object_id']}/{name}")
    meta = read_json(folder / "meta.json")
    for key in ("object_id", "category", "seen"):
        require(meta.get(key) == row[key] and type(meta.get(key)) is type(row[key]),
                "Metadata identity mismatch: " + key)
    require(meta.get("split") == split and meta.get("prompt_version") == "v2",
            "Metadata split/prompt version mismatch")
    points = np.load(folder / "points.npy", allow_pickle=False)
    require(points.shape == (n_points, 3) and np.isfinite(points).all(), "Invalid points")
    inputs = {}
    for protocol in PROTOCOLS:
        targets = meta["set_targets" if protocol == "text" else "instance_targets"]
        require(isinstance(targets, list) and bool(targets), "Target order is empty or invalid")
        shape = (len(targets), n_points)
        raw = np.load(folder / f"raw_prompt_{protocol}_logit.npy", allow_pickle=False)
        visible = np.load(folder / ("feat_vis.npy" if protocol == "text" else "prompt_vis_click.npy"),
                          allow_pickle=False)
        require(raw.shape == shape and np.isfinite(raw).all() and
                ((raw >= 0) & (raw <= 1)).all(), "Invalid raw probabilities")
        require(np.isin(visible, (0, 1)).all(), "Visibility must be binary")
        if protocol == "text":
            require(visible.shape == (n_points,), "Text visibility shape mismatch")
            visible = np.broadcast_to(visible, shape)
        require(visible.shape == shape and not np.any(raw[~visible.astype(bool)] != 0),
                "Invalid visibility or nonzero invisible prompt")
        inputs[protocol] = (raw, visible.astype(bool))
    return folder, meta, points, inputs, hashes


def _strip_rows(rows, seen):
    return [{"object_id": r["object_id"], "category": r["category"],
             "target_id": str(r["target_id"]),
             "metrics": {k: float(r["metrics"][k]) for k in METRICS}}
            for r in rows if r["seen"] is seen]


def summaries(records, references, *, mode):
    result = {}
    for protocol, methods in records.items():
        result[protocol] = {}
        groups = (("seen", True),) if mode == "rehearse" else (("seen", True), ("unseen", False))
        for group, seen in groups:
            arms = {name: {"deterministic": _strip_rows(rows, seen)} for name, rows in methods.items()}
            require(all(arm["deterministic"] for arm in arms.values()), "Empty evaluation group")
            if mode == "rehearse":
                result[protocol][group] = {"methods": {name: aggregate_target_records(runs["deterministic"])
                                                      for name, runs in arms.items()}}
                continue
            frozen = references["protocols"][protocol]["methods"]
            for name in ("raw", "smooth16", "main", "pointsam_mask"):
                runs = frozen[name]["runs"]
                require(set(runs) == ({"seed0", "seed1", "seed2"} if name == "main" else {"deterministic"}),
                        "Frozen reference seed set mismatch: " + name)
                arms[name] = {seed: _strip_rows(rows, seen) for seed, rows in runs.items()}
            # Checking identical target identities also prevents wrong point/target
            # populations from silently entering a paired comparison.
            keys = {(r["object_id"], r["category"], r["target_id"])
                    for r in arms["segvote"]["deterministic"]}
            for name, runs in arms.items():
                for rows in runs.values():
                    require({(r["object_id"], r["category"], r["target_id"]) for r in rows} == keys,
                            "Frozen/new target identity mismatch: " + name)
            methods_summary = {name: summarize_runs(runs, num_resamples=5000, seed=20261125)
                               for name, runs in arms.items()}
            paired = {left + "-" + right: paired_comparison(arms[left], arms[right],
                                                             num_resamples=5000, seed=20261125)
                      for left, right in PAIRS}
            result[protocol][group] = {"methods": methods_summary, "paired": paired,
                                       "pointsam_comparison": "descriptive means only"}
    return result


def run_batch(plan_path, *, mode, objects, output, batch_log, references=None, release_path=None):
    plan, selected, binding = preflight(plan_path, mode=mode, objects=objects, output=output,
                                        batch_log=batch_log, references=references, release_path=release_path)
    output, batch_log = Path(output), Path(batch_log)
    batch_log.parent.mkdir(parents=True, exist_ok=True)
    append_log(batch_log, {"event": "started", **binding}, exclusive=True)
    start = time.monotonic()
    try:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "preflight.json", binding)
        records = {p: {m: [] for m in METHODS} for p in PROTOCOLS}
        input_hashes, segment_counts = {}, {}
        split = "val" if mode == "rehearse" else "test"
        for row in selected:
            folder, meta, points, inputs, hashes = checked_inputs(objects, row, split, int(plan.get("points", 2048)))
            # Generate geometry and its votes before decoding GT arrays.
            labels = normal_segments(points, 16, 10., 8, .1)
            predictions = {"segvote": {p: vote(*inputs[p], labels).astype(np.float32) for p in PROTOCOLS}}
            instances = np.load(folder / "gt_mask_instance.npy", allow_pickle=False)
            require(instances.shape == (len(meta["instance_targets"]), len(points)) and
                    np.isin(instances, (0, 1)).all(), "Invalid instance masks")
            oracle_labels = oracle_segments(instances)
            predictions["segvote_oracle"] = {p: vote(*inputs[p], oracle_labels).astype(np.float32) for p in PROTOCOLS}
            targets = {"click": instances, "text": np.load(folder / "gt_mask_set.npy", allow_pickle=False)}
            for protocol in PROTOCOLS:
                target = targets[protocol]
                require(target.shape == inputs[protocol][0].shape and np.isin(target, (0, 1)).all(),
                        "Target shape or binary labels mismatch")
                for method in METHODS:
                    scores = predictions[method][protocol]
                    write_prediction(output / "predictions" / method / protocol, folder, protocol, scores)
                    for i, (prob, gt) in enumerate(zip(scores, target)):
                        metric = mask_metrics(prob, gt, SETTINGS["thresholds"][method][protocol])
                        records[protocol][method].append({"object_id": row["object_id"],
                            "category": row["category"], "seen": row["seen"], "target_id": str(i),
                            "metrics": {k: metric[k] for k in METRICS}})
            input_hashes[row["object_id"]] = hashes
            segment_counts[row["object_id"]] = {"segvote": int(labels.max() + 1),
                                                  "segvote_oracle": int(oracle_labels.max() + 1)}
        frozen = read_json(references) if mode == "test" else None
        if mode == "rehearse" and plan.get("val_prediction_sha256") is not None:
            expected = plan["val_prediction_sha256"]
            actual = {str(p.relative_to(output / "predictions")): file_sha256(p)
                      for p in sorted((output / "predictions").rglob("*.npy"))}
            require(actual == expected, "Validation prediction files do not reproduce the registered hashes")
        summary = summaries(records, frozen, mode=mode)
        write_json(output / "records.json", records)
        write_json(output / "summary.json", summary)
        receipt = {**binding, "complete": True, "settings": SETTINGS,
                   "input_hashes": input_hashes, "segments_per_object": segment_counts,
                   "reference_sha256": file_sha256(references) if mode == "test" else None,
                   "seconds": time.monotonic() - start, "new_methods_only": True,
                   "old_methods_recomputed": False, "thresholds_retuned": False,
                   "oracle_scope": "GT-instance diagnostic reference, not a strict upper bound",
                   "statistics": {"draws": 5000, "seed": 20261125, "seeds_averaged_within_object_first": True},
                   "targets": {p: len(records[p]["segvote"]) for p in PROTOCOLS}}
        write_json(output / "receipt.json", receipt)
        files = {str(p.relative_to(output)): file_sha256(p) for p in sorted(output.rglob("*")) if p.is_file()}
        write_json(output / "FILES_SHA256.json", files)
        append_log(batch_log, {"event": "finished", "receipt_sha256": file_sha256(output / "receipt.json"),
                               "files_manifest_sha256": file_sha256(output / "FILES_SHA256.json"),
                               "seconds": receipt["seconds"]})
        return receipt
    except BaseException as exc:
        append_log(batch_log, {"event": "failed", "exception": type(exc).__name__, "message": str(exc)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("rehearse", "test"), required=True)
    for name in ("plan", "objects", "output", "batch-log"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--release", type=Path)
    args = parser.parse_args(argv)
    receipt = run_batch(args.plan, mode=args.mode, objects=args.objects, output=args.output,
                         batch_log=args.batch_log, references=args.references, release_path=args.release)
    print(json.dumps({k: receipt[k] for k in ("mode", "complete", "counts", "targets", "seconds")}))


if __name__ == "__main__":
    main()
