"""Segment-then-vote baseline on seen train/val only (post-freeze supplementary analysis).

select-angle  choose the normal-angle and curvature thresholds on seen-TRAIN objects only
predict       write per-object predictions for seen-VAL in the unified exchange format

The test split is not a supported option. Vote thresholds are chosen afterwards
with srepair.eval.calibrate, exactly as for the raw and smoothing baselines.

Usage (from the repository root):
  PYTHONPATH=src python scripts/run_segment_vote.py select-angle --objects OBJ --output OUT/angle_selection.json
  PYTHONPATH=src python scripts/run_segment_vote.py predict --objects OBJ --output OUT/segvote --max-angle 30 --max-curvature 0.05
  PYTHONPATH=src python scripts/run_segment_vote.py predict --objects OBJ --output OUT/segvote_oracle --oracle
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from srepair.baselines.segment_vote import normal_segments, oracle_segments, vote
from srepair.eval.calibrate import DEFAULT_CANDIDATES, choose_threshold, score_threshold
from srepair.eval.evaluate import discover_objects, load_protocol
from srepair.eval.predictions import file_sha256, write_prediction

PROTOCOLS = ("text", "click")
ANGLES = (10.0, 20.0, 30.0, 45.0)
CURVATURES = (0.02, 0.05, 0.1)
K, MIN_SIZE = 16, 8


def load_inputs(folder, meta, protocol):
    """Points, raw prompt probabilities and visibility; no ground truth is read."""
    vis_name = "feat_vis.npy" if protocol == "text" else "prompt_vis_click.npy"
    points = np.load(folder / "points.npy", allow_pickle=False)
    raw = np.load(folder / f"raw_prompt_{protocol}_logit.npy", allow_pickle=False)
    visible = np.load(folder / vis_name, allow_pickle=False).astype(bool)
    targets = meta["set_targets" if protocol == "text" else "instance_targets"]
    if raw.shape != (len(targets), len(points)):
        raise ValueError(f"Target ordering/shape mismatch: {folder}")
    if protocol == "text":
        visible = np.broadcast_to(visible, raw.shape)
    if visible.shape != raw.shape or np.any(raw[~visible] != 0):
        raise ValueError(f"Invalid visibility or raw prompt: {folder}")
    return points, raw, visible


def select_angle(objects, output, angles=ANGLES, curvatures=CURVATURES):
    """Pick the (angle, curvature) pair whose best-threshold category-macro IoU,
    averaged over the two protocols, is highest on seen-train. Ties prefer the
    smaller angle, then the smaller curvature."""
    selected = discover_objects(objects, "train")
    start = time.monotonic()
    data = {p: {} for p in PROTOCOLS}
    grid = [(a, c) for a in angles for c in curvatures]
    segments = {g: {} for g in grid}
    for folder, meta in selected:
        oid = meta["object_id"]
        points = np.load(folder / "points.npy", allow_pickle=False)
        for angle, curvature in grid:
            segments[(angle, curvature)][oid] = normal_segments(points, K, angle, MIN_SIZE, curvature)
        for protocol in PROTOCOLS:
            _, gt, raw, visible, _ = load_protocol(folder, meta, protocol)
            data[protocol][oid] = {"category": meta["category"], "targets": gt, "raw": raw, "visible": visible}
    table = []
    for key in grid:
        row = {"max_angle_deg": key[0], "max_curvature": key[1],
               "mean_segments_per_object": float(np.mean([s.max() + 1 for s in segments[key].values()]))}
        for protocol in PROTOCOLS:
            items = data[protocol]
            probabilities = {oid: vote(x["raw"], x["visible"], segments[key][oid]) for oid, x in items.items()}
            scan = [{"threshold": t, "seen_val_category_macro_iou":
                     score_threshold(items, probabilities, t)[0]["category_macro"]["iou"]} for t in DEFAULT_CANDIDATES]
            best = choose_threshold(scan)
            row[protocol] = {"best_threshold": best, "iou": next(s for s in scan if s["threshold"] == best)["seen_val_category_macro_iou"],
                             "scan": scan}
        row["objective"] = float(np.mean([row[p]["iou"] for p in PROTOCOLS]))
        table.append(row)
    best = max(table, key=lambda r: (r["objective"], -r["max_angle_deg"], -r["max_curvature"]))
    chosen = {"max_angle_deg": best["max_angle_deg"], "max_curvature": best["max_curvature"]}
    result = {"created_utc": datetime.now(timezone.utc).isoformat(), "split": "train", "test_evaluated": False,
              "objects": len(selected), "k": K, "min_size": MIN_SIZE, "angles": list(angles), "curvatures": list(curvatures),
              "objective": "mean over text/click of best-grid-threshold category-macro IoU on seen-train",
              "tie_rule": "smaller angle, then smaller curvature", "chosen": chosen, "table": table,
              "seconds": time.monotonic() - start}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with Path(output).open("x") as stream:
        json.dump(result, stream, indent=2)
    return result


def predict(objects, output, max_angle=None, oracle=False, max_curvature=None):
    """Write seen-val predictions; the oracle variant reads ground-truth instance masks."""
    if oracle == (max_angle is not None) or (max_angle is None) != (max_curvature is None):
        raise ValueError("Give --oracle, or both --max-angle and --max-curvature")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    selected = discover_objects(objects, "val")
    start, segment_counts = time.monotonic(), {}
    for folder, meta in selected:
        points = np.load(folder / "points.npy", allow_pickle=False)
        if oracle:
            labels = oracle_segments(np.load(folder / "gt_mask_instance.npy", allow_pickle=False))
        else:
            labels = normal_segments(points, K, max_angle, MIN_SIZE, max_curvature)
        segment_counts[meta["object_id"]] = int(labels.max() + 1)
        for protocol in PROTOCOLS:
            _, raw, visible = load_inputs(folder, meta, protocol)
            write_prediction(output / protocol, folder, protocol, vote(raw, visible, labels).astype(np.float32))
    record = {"created_utc": datetime.now(timezone.utc).isoformat(), "split": "val", "test_evaluated": False,
              "method": "oracle_instances" if oracle else "normal_region_growing",
              "uses_ground_truth": bool(oracle), "k": K, "min_size": MIN_SIZE, "max_angle_deg": max_angle, "max_curvature": max_curvature,
              "objects": len(selected), "segments_per_object": segment_counts,
              "source_sha256": {p: file_sha256(Path(__file__).parents[1] / p) for p in
                                ("src/srepair/baselines/segment_vote.py", "scripts/run_segment_vote.py")},
              "seconds": time.monotonic() - start}
    (output / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select-angle")
    s.add_argument("--objects", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("predict")
    p.add_argument("--objects", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-angle", type=float)
    p.add_argument("--max-curvature", type=float)
    p.add_argument("--oracle", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "select-angle":
        r = select_angle(args.objects, args.output)
        print(json.dumps({"chosen": r["chosen"], "seconds": round(r["seconds"], 1),
                          "table": [{"angle": t["max_angle_deg"], "curvature": t["max_curvature"],
                                     "segments": round(t["mean_segments_per_object"], 1),
                                     "text": round(t["text"]["iou"], 4), "click": round(t["click"]["iou"], 4)}
                                    for t in r["table"]]}, indent=1))
    else:
        r = predict(args.objects, args.output, args.max_angle, args.oracle, args.max_curvature)
        print(json.dumps({k: r[k] for k in ("method", "max_angle_deg", "max_curvature", "objects", "seconds")}))


if __name__ == "__main__":
    main()
