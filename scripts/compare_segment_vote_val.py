"""Seen-val comparison of the segment-then-vote baseline with raw, smoothing and repair.

Post-freeze supplementary analysis on seen-val only; the test split is never read.
Deterministic methods (raw, smooth16, segment votes) pick their output threshold
on seen-val with the same grid and tie rule as srepair.eval.calibrate, so their
scores are in-sample development estimates. Repair models keep each seed's own
saved validation threshold. Paired intervals use the project's stratified object
bootstrap (srepair.eval.stats.paired_comparison).

Usage (from the repository root):
  PYTHONPATH=src python scripts/compare_segment_vote_val.py --objects OBJ \
    --segvote OUT/segvote --oracle OUT/segvote_oracle \
    --repair-text RUNS/text_main --repair-click RUNS/click_main --output OUT/comparison
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from srepair.baselines.smoothing import smooth_visible
from srepair.eval.calibrate import DEFAULT_CANDIDATES, choose_threshold, score_threshold
from srepair.eval.evaluate import discover_objects, load_protocol
from srepair.eval.predictions import read_prediction
from srepair.eval.stats import paired_comparison
from srepair.model.experiment import binary_metrics

PROTOCOLS = ("text", "click")
SEEDS = ("seed0", "seed1", "seed2")
PAIRS = (("segvote", "raw"), ("segvote", "smooth16"), ("repair", "segvote"),
         ("repair", "smooth16"), ("segvote_oracle", "segvote"), ("segvote_oracle", "repair"))


def records(items, probabilities, threshold):
    rows = []
    for oid in sorted(items):
        for index, target in enumerate(items[oid]["targets"]):
            rows.append({"object_id": oid, "category": items[oid]["category"], "target_id": str(index),
                         "metrics": binary_metrics(probabilities[oid][index] >= threshold, target)})
    return rows


def compare(objects, segvote, oracle, repair_roots, output, num_resamples=5000, seed=20261125):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    selected = discover_objects(objects, "val")
    result = {"created_utc": datetime.now(timezone.utc).isoformat(), "split": "val", "test_evaluated": False,
              "objects": len(selected), "threshold_grid": DEFAULT_CANDIDATES,
              "deterministic_threshold_rule": "seen-val grid maximum of category-macro IoU; ties closest to 0.5, then lower",
              "repair_threshold_rule": "each seed's saved output_threshold from its results.json",
              "in_sample_caveat": "Deterministic thresholds are chosen and scored on the same seen-val objects.",
              "protocols": {}}
    for protocol in PROTOCOLS:
        items, probs = {}, {"raw": {}, "smooth16": {}, "segvote": {}, "segvote_oracle": {}}
        repair = {s: {} for s in SEEDS}
        for folder, meta in selected:
            points, gt, raw, visible, _ = load_protocol(folder, meta, protocol)
            oid = meta["object_id"]
            items[oid] = {"category": meta["category"], "targets": gt}
            neighbors = cKDTree(points).query(points, k=16)[1]
            probs["raw"][oid] = raw
            probs["smooth16"][oid] = np.stack([smooth_visible(p, v, neighbors) for p, v in zip(raw, visible)])
            probs["segvote"][oid] = read_prediction(Path(segvote) / protocol, folder, protocol)
            probs["segvote_oracle"][oid] = read_prediction(Path(oracle) / protocol, folder, protocol)
            for s in SEEDS:
                array = np.load(Path(repair_roots[protocol]) / s / "val" / "identity" / f"{oid}.npy", allow_pickle=False)
                if array.shape != gt.shape:
                    raise ValueError(f"Repair prediction shape mismatch: {protocol} {s} {oid}")
                repair[s][oid] = array
        methods, arms = {}, {}
        for name, probabilities in probs.items():
            scan = [{"threshold": t, "seen_val_category_macro_iou":
                     score_threshold(items, probabilities, t)[0]["category_macro"]["iou"]} for t in DEFAULT_CANDIDATES]
            threshold = choose_threshold(scan)
            summary = score_threshold(items, probabilities, threshold)[0]
            methods[name] = {"threshold": threshold, "iou": summary["category_macro"]["iou"],
                             "categories": {c: v["iou"] for c, v in summary["categories"].items()}, "scan": scan}
            arms[name] = {"deterministic": records(items, probabilities, threshold)}
        seeds = {}
        for s in SEEDS:
            saved = json.loads((Path(repair_roots[protocol]) / s / "results.json").read_text())
            threshold = saved["output_threshold"]
            summary = score_threshold(items, repair[s], threshold)[0]
            reported = next(r["seen_val_category_macro_iou"] for r in saved["threshold_selection"] if r["threshold"] == threshold)
            seeds[s] = {"threshold": threshold, "iou": summary["category_macro"]["iou"], "saved_iou": reported,
                        "categories": {c: v["iou"] for c, v in summary["categories"].items()}}
        methods["repair"] = {"seeds": seeds, "iou": float(np.mean([v["iou"] for v in seeds.values()])),
                             "categories": {c: float(np.mean([v["categories"][c] for v in seeds.values()]))
                                            for c in seeds["seed0"]["categories"]}}
        arms["repair"] = {s: records(items, repair[s], seeds[s]["threshold"]) for s in SEEDS}
        paired = {}
        for left, right in PAIRS:
            p = paired_comparison(arms[left], arms[right], num_resamples=num_resamples, seed=seed)
            paired[f"{left}-{right}"] = {"iou": p["mean"]["iou"], "ci": p["paired_ci"]["iou"],
                                         "categories": {c: v["iou"] for c, v in p["categories"].items()}}
        result["protocols"][protocol] = {"targets": sum(len(x["targets"]) for x in items.values()),
                                         "methods": methods, "paired": paired}
    output.mkdir(parents=True)
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--objects", type=Path, required=True)
    parser.add_argument("--segvote", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--repair-text", type=Path, required=True, help="Folder with seed0..seed2 text main runs")
    parser.add_argument("--repair-click", type=Path, required=True, help="Folder with seed0..seed2 click main runs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    r = compare(args.objects, args.segvote, args.oracle, {"text": args.repair_text, "click": args.repair_click}, args.output)
    for protocol, block in r["protocols"].items():
        print(f"== {protocol} ({block['targets']} targets)")
        for name, m in block["methods"].items():
            extra = f"thr {m['threshold']}" if "threshold" in m else \
                "seeds " + ", ".join(f"{v['iou'] * 100:.2f} (saved {v['saved_iou'] * 100:.2f}, thr {v['threshold']})" for v in m["seeds"].values())
            print(f"  {name:15s} {m['iou'] * 100:6.2f}  {extra}")
        for pair, p in block["paired"].items():
            print(f"  {pair:25s} {p['iou'] * 100:+6.2f} pp  [{p['ci'][0] * 100:+.2f}, {p['ci'][1] * 100:+.2f}]")


if __name__ == "__main__":
    main()
