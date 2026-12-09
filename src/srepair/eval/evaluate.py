"""Baseline/prediction evaluation with explicit logged frozen-test access.

Example:
  python -m srepair.eval.evaluate --objects DATA/objects --output outputs/c_val \
      --allow-intermediate-prompts --protocol both --edits

Additional method directories use --prediction METHOD=DIR. DIR/text and
DIR/click contain prediction bundles written by eval.predictions.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from scipy.spatial import cKDTree

from srepair.baselines.smoothing import smooth_visible
from .metrics import mask_metrics
from .predictions import file_sha256, read_prediction, write_prediction
from .stats import summarize_runs, paired_comparison
from .test_access import log_test_access, require_test_access


def discover_objects(objects, split="val", object_ids=None, *, test_access=None):
    """Seen train/val as before; logged test retains both seen and unseen."""
    if split not in ("train", "val", "test"):
        raise ValueError("Unknown evaluation split")
    if split == "test":
        require_test_access(objects, test_access)
    selected = []
    wanted = None if object_ids is None else set(object_ids)
    for path in sorted(Path(objects).glob("*/meta.json")):
        meta = json.loads(path.read_text())
        if meta["split"] != split or (split != "test" and not meta["seen"]):
            continue
        if type(meta["seen"]) is not bool:
            raise ValueError("Object seen flag must be boolean")
        if wanted is None or meta["object_id"] in wanted:
            if split == "test":
                test_access.validate_meta(meta)
            selected.append((path.parent, meta))
    if not selected:
        raise ValueError("No eligible objects")
    if wanted is not None and {m["object_id"] for _, m in selected} != wanted:
        raise ValueError("Object list includes missing or ineligible objects")
    return selected


def load_protocol(folder, meta, protocol, allow_intermediate=False):
    if meta.get("training_ready") is False and not allow_intermediate:
        raise ValueError("Prompt intermediate requires --allow-intermediate-prompts for read-only evaluation")
    gt_name = "gt_mask_set.npy" if protocol == "text" else "gt_mask_instance.npy"
    vis_name = "feat_vis.npy" if protocol == "text" else "prompt_vis_click.npy"
    prompt_name = f"raw_prompt_{protocol}_logit.npy"
    names = ["points.npy", "meta.json", gt_name, vis_name, prompt_name]
    points = np.load(folder / "points.npy", allow_pickle=False)
    gt = np.load(folder / gt_name, allow_pickle=False)
    scores = np.load(folder / prompt_name, allow_pickle=False)
    visible = np.load(folder / vis_name, allow_pickle=False)
    targets = meta["set_targets" if protocol == "text" else "instance_targets"]
    shape = (len(targets), len(points))
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError(f"Invalid point cloud: {folder}")
    if gt.shape != shape or scores.shape != shape:
        raise ValueError(f"Target ordering/shape mismatch: {folder}")
    if not np.isin(gt, [0, 1]).all() or not np.isin(visible, [0, 1]).all():
        raise ValueError("Masks and visibility must be binary")
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Invalid prompt probabilities")
    if protocol == "text":
        if visible.shape != (len(points),):
            raise ValueError("Text visibility shape mismatch")
        visible = np.broadcast_to(visible, shape)
    if visible.shape != shape:
        raise ValueError("Click visibility shape mismatch")
    if np.any(scores[~visible.astype(bool)] != 0):
        raise ValueError("Invisible raw prompt values must be zero")
    return points, gt.astype(bool), scores, visible, {n: file_sha256(folder / n) for n in names}


def edit_transforms(points):
    """Fixed Y-up object-frame operators, independent of labels and predictions."""
    from .lbs_edit import stretch, bend
    lo = points.min(0)
    hi = points.max(0)
    center = (lo + hi) / 2
    pivot = center.copy()
    pivot[1] = lo[1]
    span = float(hi[1] - lo[1])
    if span <= 0:
        raise ValueError("Object has zero Y height")
    transforms = {
        "stretch": stretch(points, factor=1.2, axis=(0, 1, 0), pivot=pivot),
        "bend": bend(points, angle_degrees=20, axis=(0, 1, 0),
                     bend_axis=(0, 0, 1), pivot=pivot, span=span),
    }
    return transforms, {"height_axis": [0, 1, 0], "pivot": pivot.tolist(),
                        "span": span, "stretch_factor": 1.2, "bend_degrees": 20}


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _summarize_masks(rows, bootstrap, seed):
    summary = {name: summarize_runs({"deterministic": data}, num_resamples=bootstrap, seed=seed)
               for name, data in rows.items()}
    paired = {name: paired_comparison({"deterministic": data}, {"deterministic": rows["raw"]},
                                     num_resamples=bootstrap, seed=seed)
              for name, data in rows.items() if name != "raw"}
    return summary, paired


def _summarize_edits(edit_rows, bootstrap, seed):
    result = {}
    for key, records in edit_rows.items():
        valid = [r for r in records if r["evaluation"]["valid"]]
        numerical = ["completion", "target_nrmse", "non_target_rms", "non_target_rms_over_height", "success",
                     "empty_selection", "failed_completion", "failed_target_nrmse", "failed_non_target_rms"]
        scored = [{"object_id": r["object_id"], "category": r["category"], "target_id": r["target_id"],
                   "metrics": {k: float(r["evaluation"][k]) for k in numerical}} for r in valid]
        result[key] = {"valid_targets": len(valid), "invalid_targets": len(records) - len(valid),
                       "summary": summarize_runs({"deterministic": scored}, num_resamples=bootstrap, seed=seed)
                       if scored else None}
    return result


def _group_rows(rows, seen):
    return {name: [r for r in data if r["seen"] is seen] for name, data in rows.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objects", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--test-reason", help="Required for frozen test execution; logged before discovery")
    parser.add_argument("--run-log", type=Path, help="Append-only test log; defaults to docs/test_run_log.jsonl")
    parser.add_argument("--synthetic-test", action="store_true", help="Mark an isolated synthetic rehearsal; requires --run-log")
    parser.add_argument("--protocol", choices=["text", "click", "both"], default="both")
    parser.add_argument("--object-list", type=Path, help="JSON list of object IDs, fixed before seeing scores")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--neighbors", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--prediction", action="append", default=[], metavar="METHOD=DIR")
    parser.add_argument("--method-threshold", action="append", default=[], metavar="METHOD=VALUE",
                        help="Explicit saved development threshold for any known method, including raw/smoothing")
    parser.add_argument("--allow-intermediate-prompts", action="store_true")
    parser.add_argument("--edits", action="store_true")
    args = parser.parse_args(argv)
    if not 0 < args.threshold < 1 or args.neighbors < 1 or args.bootstrap < 1:
        raise ValueError("Invalid threshold, neighborhood or bootstrap count")
    ids = None if args.object_list is None else json.loads(args.object_list.read_text())
    external = {}
    for item in args.prediction:
        label, path = item.split("=", 1)
        if not label or label in ("raw", "smooth16", "gt") or label in external or "/" in label or ".." in label:
            raise ValueError("Invalid/duplicate prediction label")
        external[label] = Path(path)
    smooth_name = f"smooth{args.neighbors}"
    if smooth_name in external:
        raise ValueError("Prediction label conflicts with smoothing baseline")
    method_thresholds = {name: args.threshold for name in ["raw", smooth_name, *external]}
    threshold_overrides = set()
    for item in args.method_threshold:
        label, value = item.split("=", 1)
        value = float(value)
        if label not in method_thresholds or label in threshold_overrides or not 0 < value < 1:
            raise ValueError("Method threshold requires a unique known method and a value in (0,1)")
        threshold_overrides.add(label)
        method_thresholds[label] = value
    if args.split != "test" and (args.test_reason is not None or args.run_log is not None or args.synthetic_test):
        raise ValueError("Test logging flags require --split test")
    access = None
    if args.split == "test":
        access = log_test_access(args.objects, args.test_reason, {
            "entry_point": "srepair.eval.evaluate", "split": "test",
            "objects": str(args.objects.resolve()), "output": str(args.output.resolve()),
            "object_ids_requested": ids, "protocol": args.protocol,
            "method_thresholds": method_thresholds, "neighbors": args.neighbors,
            "bootstrap": args.bootstrap, "seed": args.seed, "edits": args.edits,
            "allow_intermediate_prompts": args.allow_intermediate_prompts,
            "external_predictions": {k: str(v.resolve()) for k, v in external.items()},
        }, log_path=args.run_log, synthetic=args.synthetic_test)
    selected = discover_objects(args.objects, args.split, ids, test_access=access)
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except subprocess.SubprocessError:
        commit = "unknown"
    config = {"created_utc": datetime.now(timezone.utc).isoformat(), "purpose": "seen development evaluation only" if access is None else "logged frozen test evaluation; seen/unseen separate",
              "source_commit": commit,
              "objects_root": str(args.objects.resolve()), "split": args.split,
              "object_ids": [m["object_id"] for _, m in selected],
              "category_counts": dict(Counter(m["category"] for _, m in selected)),
              "threshold": args.threshold, "threshold_rule": ">=", "neighbors": args.neighbors,
              "method_thresholds": method_thresholds,
              "neighbors_include_self": True, "smoothing": "visible-only arithmetic mean; no visible neighbors -> zero",
              "bootstrap_resamples": args.bootstrap, "bootstrap_seed": args.seed,
              "protocols": ["text", "click"] if args.protocol == "both" else [args.protocol],
              "allow_prompt_intermediate": args.allow_intermediate_prompts, "training_performed": False,
              "test_semantic_evaluation": args.split == "test" and not args.synthetic_test, "python": platform.python_version(), "numpy": np.__version__,
              "external_predictions": {k: str(v.resolve()) for k, v in external.items()},
              "edits": args.edits, "edit_claim": "selection-weighted point displacement; no topology/connectivity guarantee"}
    if access is not None:
        config.update(test_log_entry=access.entry, synthetic_test=args.synthetic_test,
                      summary_schema="protocol -> seen/unseen -> method; absent group is null",
                      object_groups={g: [m["object_id"] for _, m in selected if m["seen"] is seen]
                                     for g, seen in (("seen", True), ("unseen", False))})
    source_root = Path(__file__).resolve().parents[1]
    integration = source_root.parents[1] / "docs" / "c_integration_provenance.json"
    if integration.exists():
        config["integration_provenance"] = json.loads(integration.read_text())
        config["integration_provenance_sha256"] = file_sha256(integration)
    config["evaluation_code_sha256"] = {
        str(p.relative_to(source_root)): file_sha256(p)
        for package in ("eval", "baselines") for p in sorted((source_root / package).glob("*.py"))
    }
    _write(args.output / "config.json", config)
    all_summaries, provenance = {}, {}
    for protocol in config["protocols"]:
        rows = {name: [] for name in ["raw", smooth_name, *external]}
        edit_rows = {}
        control_rows = []
        timing = []
        start = time.monotonic()
        for folder, meta in selected:
            points, gt, raw, vis, hashes = load_protocol(folder, meta, protocol, args.allow_intermediate_prompts)
            oid, category = meta["object_id"], meta["category"]
            provenance.setdefault(oid, {})[protocol] = hashes
            begin = time.monotonic()
            neighbors = cKDTree(points).query(points, k=min(args.neighbors, len(points)))[1]
            if neighbors.ndim == 1:
                neighbors = neighbors[:, None]
            smooth = np.stack([smooth_visible(p, v, neighbors) for p, v in zip(raw, vis)])
            timing.append({"object_id": oid, "knn_and_smooth_seconds": time.monotonic() - begin})
            predictions = {"raw": raw, smooth_name: smooth}
            predictions.update({name: read_prediction(path / protocol, folder, protocol) for name, path in external.items()})
            # Evaluate precisely the probabilities serialized for later replay.
            predictions = {name: np.asarray(scores, dtype=np.float32) for name, scores in predictions.items()}
            for name, scores in predictions.items():
                write_prediction(args.output / "predictions" / name / protocol, folder, protocol, scores.astype(np.float32))
                for target_id, (p, y) in enumerate(zip(scores, gt)):
                    metrics = mask_metrics(p, y, method_thresholds[name], baseline=raw[target_id], baseline_threshold=method_thresholds['raw'])
                    rows[name].append({"object_id": oid, "category": category,
                                       "target_id": str(target_id), "metrics": metrics,
                                       **({"seen": meta["seen"]} if access is not None else {})})
            if args.edits:
                from .lbs_edit import evaluate_edit
                transforms, parameters = edit_transforms(points)
                for op, transformed in transforms.items():
                    for target_id, y in enumerate(gt):
                        control = evaluate_edit(points, y.astype(float), y, transformed)
                        control_rows.append({"object_id": oid, "target_id": target_id, "operator": op,
                                             "parameters": parameters, "evaluation": control,
                                             **({"seen": meta["seen"]} if access is not None else {})})
                        if control.get("valid") and not control.get("success"):
                            raise AssertionError("GT edit correctness check failed")
                        for name, scores in predictions.items():
                            for mode in ("soft", "hard"):
                                weights = scores[target_id] if mode == "soft" else (scores[target_id] >= method_thresholds[name]).astype(float)
                                result = evaluate_edit(points, weights, y, transformed)
                                result['empty_selection'] = not bool(np.any(weights > 0))
                                for check, passed in result['checks'].items():
                                    result['failed_' + check] = bool(result['valid'] and not passed)
                                if result['valid'] and result['empty_selection'] and result['success']:
                                    raise AssertionError('An empty predicted selection cannot be a valid edit success')
                                key = f"{name}/{op}/{mode}"
                                # Keep invalid cases in raw records; never silently count them as successes.
                                edit_rows.setdefault(key, []).append({"object_id": oid, "category": category,
                                    "target_id": str(target_id), "evaluation": result,
                                    **({"seen": meta["seen"]} if access is not None else {})})
        if access is None:
            summary, paired = _summarize_masks(rows, args.bootstrap, args.seed)
        else:
            summary, paired = {}, {}
            for group, seen in (("seen", True), ("unseen", False)):
                grouped = _group_rows(rows, seen)
                summary[group], paired[group] = (_summarize_masks(grouped, args.bootstrap, args.seed)
                                                 if grouped["raw"] else (None, None))
        out = args.output / protocol
        out.mkdir()
        _write(out / "records.json", rows)
        _write(out / "summary.json", summary)
        _write(out / "paired_vs_raw.json", paired)
        _write(out / "timing.json", {"total_seconds": time.monotonic() - start, "smoothing": timing})
        if args.edits:
            _write(out / "edit_records.json", edit_rows)
            _write(out / "gt_edit_controls.json", control_rows)
            if access is None:
                edit_summary = _summarize_edits(edit_rows, args.bootstrap, args.seed)
            else:
                edit_summary = {group: _summarize_edits(_group_rows(edit_rows, seen), args.bootstrap, args.seed)
                                if config["object_groups"][group] else None
                                for group, seen in (("seen", True), ("unseen", False))}
            _write(out / "edit_summary.json", edit_summary)
        all_summaries[protocol] = summary
        print(json.dumps({"protocol": protocol, "objects": len(selected),
                          "targets": len(rows["raw"]), "seconds": time.monotonic() - start}), flush=True)
    _write(args.output / "input_hashes.json", provenance)
    _write(args.output / "summary.json", all_summaries)
    status = {"complete": True, "test_evaluated": args.split == "test" and not args.synthetic_test}
    if access is not None:
        status.update(test_split_executed=True, synthetic_test=args.synthetic_test)
    _write(args.output / "status.json", status)


if __name__ == "__main__":
    main()
