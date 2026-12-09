#!/usr/bin/env python3
"""Render saved supplementary test summaries; no prediction or scoring runs.

Usage: python render_segment_vote_report.py /path/to/test-user-direct-v1 \
    --out /path/to/report [--batch-log /path/to/test-user-direct-v1.jsonl]
Only stdlib is used. All numbers are read from the recorded AWS result files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


METHODS = (
    ("raw", "Raw prompt"),
    ("smooth16", "Smooth16"),
    ("segvote", "Geometric segment voting"),
    ("pointsam_mask", "Point-SAM"),
    ("main", "Repair network"),
    ("segvote_oracle", "GT-instance voting (oracle diagnostic)"),
)
GROUPS = (("text", "seen"), ("text", "unseen"),
          ("click", "seen"), ("click", "unseen"))
PAIRS = ("segvote-raw", "segvote-smooth16", "main-segvote",
         "segvote_oracle-segvote", "segvote_oracle-main")
METRICS = ("iou", "precision", "recall")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def percent(value):
    return f"{100 * value:.2f}"


def delta(value):
    return f"{100 * value:+.2f}"


def interval(values, signed=False):
    render = delta if signed else percent
    return f"[{render(values[0])}, {render(values[1])}]"


def csv_write(path, rows, keys):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-log", type=Path)
    args = parser.parse_args()
    root = args.result
    receipt = read(root / "receipt.json")
    summary = read(root / "summary.json")
    assert receipt["complete"] is True and receipt["mode"] == "test"
    assert receipt["counts"] == {"objects": 155, "seen": 55, "unseen": 100}
    assert receipt["targets"] == {"text": 674, "click": 1148}
    assert receipt["old_methods_recomputed"] is False
    assert receipt["thresholds_retuned"] is False
    assert receipt["git_status_porcelain"] == ""
    assert all(set(summary[p][g]["methods"]) == {m for m, _ in METHODS}
               for p, g in GROUPS)
    if args.batch_log:
        logs = [json.loads(line) for line in args.batch_log.read_text().splitlines()]
        assert [r["event"] for r in logs] == ["started", "finished"]
        assert logs[0]["head"] == receipt["head"]
        assert logs[-1]["receipt_sha256"] == sha(root / "receipt.json")
        assert logs[-1]["files_manifest_sha256"] == sha(root / "FILES_SHA256.json")
    args.out.mkdir(parents=True, exist_ok=True)
    labels = [f"{p.title()} {g}" for p, g in GROUPS]
    lines = [
        "# Supplementary test: segment-then-vote baselines",
        "",
        "Post-freeze supplementary evaluation requested after the original test results were known. "
        "This batch computes two new segment-vote methods on the original held-out objects. "
        "Previously frozen Raw, Smooth16, Point-SAM and repair-network scores are reused only for comparisons.",
        "",
        "## Execution and fixed settings", "",
        f"- Execution commit: `{receipt['head']}`; source checkout clean.",
        f"- AWS runtime: {receipt['platform']}; Python `{receipt['python'].split()[0]}`, "
        f"NumPy `{receipt['numpy']}`, SciPy `{receipt['scipy']}`.",
        f"- Duration: {receipt['seconds']:.2f} seconds ({receipt['seconds'] / 60:.2f} minutes).",
        "- Authorization: direct user instruction \"别演练了直接跑啊！\"; the additional AWS seen-val rehearsal "
        "was explicitly skipped. Existing complete local seen-val evidence was retained. No A/B confirmation is inferred.",
        "- Coverage: 155 objects (55 seen, 100 unseen), 674 text targets and 1,148 click targets; "
        "620 newly generated probability arrays and 3,644 newly scored method-target records.",
        "- Geometric partition: k=16 including self, minimum component size 8, normal angle 10°, "
        "curvature cutoff 0.1; the preselected geometry parameters are unchanged.",
        "- Fixed output thresholds (text / click): geometry 0.5 / 0.3; oracle 0.6 / 0.4. "
        "No test threshold calibration or model training.",
        "- Segment score: mean raw prompt probability over visible points; segments with no visible points receive zero.",
        "",
        "## Category-macro IoU (%)", "",
        "| Method | " + " | ".join(labels) + " |",
        "|---|" + "---:|" * len(labels),
    ]
    for method, label in METHODS:
        lines.append("| " + label + " | " + " | ".join(
            percent(summary[p][g]["methods"][method]["mean"]["iou"])
            for p, g in GROUPS) + " |")
    lines += ["", "Means use target → object → category aggregation, with equal category weights. "
              "Repair seeds 0/1/2 are averaged within each object before bootstrap; deterministic baselines have one run. "
              "Point-SAM ordering is descriptive mean ordering only, not a paired advantage.",
              "", "GT-instance voting uses annotated instance partitions and is reported separately as an oracle diagnostic. "
              "It is not a deployable baseline or a strict performance upper bound.", "",
              "## Paired IoU contrasts (percentage points)", "",
              "Positive values favor the first named method. Intervals are the saved 95% paired, "
              "within-category object-bootstrap intervals (5,000 draws; seed 20261125). They condition on the fixed settings "
              "and selected checkpoints; they do not account for the earlier method-selection process.", "",
              "| Contrast | " + " | ".join(labels) + " |",
              "|---|" + "---:|" * len(labels)]
    pair_rows, metric_rows, category_rows = [], [], []
    for pair in PAIRS:
        cells = []
        for p, g in GROUPS:
            value = summary[p][g]["paired"][pair]
            cells.append(f"{delta(value['mean']['iou'])} {interval(value['paired_ci']['iou'], signed=True)}")
            for metric in METRICS:
                low, high = value["paired_ci"][metric]
                pair_rows.append({"protocol": p, "group": g, "contrast": pair,
                                  "metric": metric, "mean_pp": 100 * value["mean"][metric],
                                  "ci_low_pp": 100 * low, "ci_high_pp": 100 * high,
                                  "n_objects": value["n_objects"], "n_targets": value["n_targets"]})
        lines.append("| " + pair + " | " + " | ".join(cells) + " |")
    lines += ["", "## Eight-category results", "",
              "Each category cell averages target means within objects, then objects within the category. "
              "The repair-network cell additionally averages the three registered training seeds per object.", ""]
    for p in ("text", "click"):
        lines += [f"### {p.title()} protocol — IoU (%)", "",
                  "| Category | Group | Objects | " + " | ".join(label for _, label in METHODS) + " |",
                  "|---|---|---:|" + "---:|" * len(METHODS)]
        for g in ("seen", "unseen"):
            arms = summary[p][g]["methods"]
            for cat in sorted(arms["segvote"]["categories"]):
                n_objects = arms["segvote"]["categories"][cat]["n_objects"]
                lines.append(f"| {cat} | {g} | {n_objects} | " + " | ".join(
                    percent(arms[method]["categories"][cat]["metrics"]["iou"])
                    for method, _ in METHODS) + " |")
                for method, label in METHODS:
                    for metric in METRICS:
                        category_rows.append({"protocol": p, "group": g, "category": cat,
                                              "n_objects": n_objects, "method": method, "label": label,
                                              "metric": metric,
                                              "mean_percent": 100 * arms[method]["categories"][cat]["metrics"][metric]})
        lines.append("")
    for p, g in GROUPS:
        for method, label in METHODS:
            value = summary[p][g]["methods"][method]
            for metric in METRICS:
                low, high = value["ci"][metric]
                metric_rows.append({"protocol": p, "group": g, "method": method, "label": label,
                                    "metric": metric, "mean_percent": 100 * value["mean"][metric],
                                    "ci_low_percent": 100 * low, "ci_high_percent": 100 * high,
                                    "n_objects": value["n_objects"], "n_targets": value["n_targets"],
                                    "n_seeds": value["n_seeds"]})
    lines += ["## Interpretation", ""]
    for p, g in GROUPS:
        paired = summary[p][g]["paired"]
        geo = paired["segvote-smooth16"]
        repair = paired["main-segvote"]
        lines.append(f"- **{p.title()} {g}:** geometric voting − Smooth16 = "
                     f"{delta(geo['mean']['iou'])} pp {interval(geo['paired_ci']['iou'], signed=True)}; "
                     f"repair − geometric voting = {delta(repair['mean']['iou'])} pp "
                     f"{interval(repair['paired_ci']['iou'], signed=True)}.")
    lines += ["", "These contrasts address this particular frozen geometric partition and voting rule. "
              "They do not compare every possible pretrained or learned 3D segmentation method. "
              "The oracle diagnostic jointly changes access to instance boundaries and granularity; "
              "it does not isolate the cause of residual repair errors.", "",
              "## Saved output identities", "",
              f"- `receipt.json`: `{sha(root / 'receipt.json')}`",
              f"- `summary.json`: `{sha(root / 'summary.json')}`",
              f"- `records.json`: `{sha(root / 'records.json')}`",
              f"- `FILES_SHA256.json`: `{sha(root / 'FILES_SHA256.json')}`",
              f"- Registered plan: `{receipt['plan_sha256']}`",
              f"- Frozen comparison records: `{receipt['reference_sha256']}`",
              "",
              "This report was generated from saved outputs only. It does not perform inference, "
              "segmentation, scoring, bootstrap resampling, or any new test execution.", ""]
    (args.out / "README.md").write_text("\n".join(lines))
    csv_write(args.out / "method_metrics.csv", metric_rows, list(metric_rows[0]))
    csv_write(args.out / "paired_contrasts.csv", pair_rows, list(pair_rows[0]))
    csv_write(args.out / "category_metrics.csv", category_rows, list(category_rows[0]))
    provenance = {"source": str(root.resolve()), "receipt_sha256": sha(root / "receipt.json"),
                  "summary_sha256": sha(root / "summary.json"),
                  "render_code_sha256": sha(Path(__file__)), "saved_outputs_only": True,
                  "generated": ["README.md", "method_metrics.csv", "paired_contrasts.csv", "category_metrics.csv"]}
    (args.out / "REPORT_PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"report": str((args.out / "README.md").resolve()),
                      "source_receipt_sha256": provenance["receipt_sha256"],
                      "method_metric_rows": len(metric_rows), "paired_metric_rows": len(pair_rows),
                      "category_metric_rows": len(category_rows)}))


if __name__ == "__main__":
    main()
