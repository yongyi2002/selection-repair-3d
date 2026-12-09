"""Synthetic contract checks plus optional saved-development-results regression.

No test-split point clouds or scores are opened. Logger tests write only to a
TemporaryDirectory, never the real test-run log.
"""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from datetime import datetime
import numpy as np

from srepair.eval.metrics import iou_precision_recall, mask_metrics
from srepair.eval.stats import aggregate_target_records, bootstrap_ci, summarize_runs, paired_comparison
from srepair.eval.run_log import log_test_run


def record(oid, cat, target, value):
    return {"object_id": oid, "category": cat, "target_id": target, "metrics": {"iou": value}}


class MetricsTests(unittest.TestCase):
    def test_threshold_counts_and_distinct_harm_denominators(self):
        m = mask_metrics([.7, .2, .5, .1], [1, 1, 0, 0], .5, baseline=[0, 1, 1, 0])
        self.assertEqual([m[k] for k in ("tp", "fp", "fn", "tn")], [1, 1, 1, 1])
        self.assertEqual(iou_precision_recall([.7, .2, .5, .1], [1, 1, 0, 0], .5), (1 / 3, .5, .5))
        self.assertEqual(m["background_fpr"], .5)
        self.assertEqual(m["target_fnr"], .5)
        self.assertEqual(m["harm_all"], .25)
        self.assertEqual(m["repair_all"], .25)
        self.assertEqual(m["harm_given_correct"], .5)
        self.assertEqual(m["repair_given_wrong"], .5)
        self.assertEqual(m["net_corrected"], 0)
        json.dumps(m, allow_nan=False)

    def test_empty_selection_conventions_match_e1(self):
        self.assertEqual(iou_precision_recall([0, 0], [0, 0], .5), (1, 0, 0))
        self.assertEqual(iou_precision_recall([1, 0], [0, 0], .5), (0, 0, 0))
        self.assertEqual(iou_precision_recall([0, 0], [1, 1], .5), (0, 0, 0))
        self.assertEqual(mask_metrics([0, 0], [1, 1])["background_fpr"], 0)
        self.assertEqual(mask_metrics([1, 0], [0, 0])["target_fnr"], 0)
        self.assertEqual(mask_metrics([0, 0], [0, 0], baseline=[0, 0])["repair_given_wrong"], 0)
        self.assertEqual(mask_metrics([1, 1], [1, 1], baseline=[0, 0])["harm_given_correct"], 0)

    def test_invalid_masks_do_not_silently_become_successes(self):
        for pred, target in [([], []), ([np.nan], [0]), ([1], [.5]), ([[1, 0]], [1, 0])]:
            with self.assertRaises(ValueError):
                mask_metrics(pred, target)
        with self.assertRaises(ValueError):
            mask_metrics([1, 0], [1, 0], threshold=np.inf)
        with self.assertRaises(ValueError):
            mask_metrics([1, 0], [1, 0], baseline=[1])


class StatisticsTests(unittest.TestCase):
    def test_object_then_category_weighting(self):
        rows = [record("a", "A", i, v) for i, v in enumerate([0, 0, 1])]
        rows += [record("b", "A", 0, 1), record("c", "B", 0, 0)]
        result = aggregate_target_records(rows)
        self.assertAlmostEqual(result["objects"]["a"]["metrics"]["iou"], 1 / 3)
        self.assertAlmostEqual(result["categories"]["A"]["metrics"]["iou"], 2 / 3)
        self.assertAlmostEqual(result["category_macro"]["iou"], 1 / 3)
        self.assertAlmostEqual(result["object_macro"]["iou"], 4 / 9)
        self.assertEqual(result["n_targets"], 5)
        self.assertEqual(result["n_objects"], 3)

    def test_seed_averaging_precedes_bootstrap_and_seed_spread_separate(self):
        runs = {
            "s0": [record("a", "A", 0, 0), record("b", "A", 0, 0)],
            "s1": [record("a", "A", 0, 1), record("b", "A", 0, 1)],
        }
        result = summarize_runs(runs, num_resamples=40)
        self.assertEqual(result["mean"]["iou"], .5)
        self.assertEqual(result["ci"]["iou"], [.5, .5])
        self.assertAlmostEqual(result["seed_std"]["iou"], math.sqrt(.5))
        baseline = {"deterministic": [record("a", "A", 0, .2), record("b", "A", 0, .2)]}
        delta = paired_comparison(runs, baseline, num_resamples=40)
        self.assertAlmostEqual(delta["mean"]["iou"], .3)
        np.testing.assert_allclose(delta["paired_ci"]["iou"], [.3, .3])
        self.assertEqual(summarize_runs(baseline, num_resamples=10)["seed_std"]["iou"], None)
        json.dumps(result, allow_nan=False)
        json.dumps(delta, allow_nan=False)

    def test_stratification_preserves_category_macro_and_pairing(self):
        values = {"a": 0., "b": 0., "c": 1.}
        cats = {"a": "large", "b": "large", "c": "small"}
        self.assertEqual(bootstrap_ci(values, 30, categories=cats), (.5, .5))
        rows = [record("a", "A", "one", .2), record("b", "A", "one", .8)]
        result = paired_comparison({"model": rows}, {"baseline": list(reversed(rows))}, num_resamples=30)
        self.assertEqual(result["paired_ci"]["iou"], [0, 0])

    def test_original_bootstrap_signature_and_deterministic_vector_ci(self):
        values = np.array([[0., 1.], [.5, .5], [1., 0.]])
        actual = bootstrap_ci(values, 35, .1, 7)
        rng = np.random.default_rng(7)
        draws = [values[rng.choice(3, 3, replace=True)].mean(axis=0) for _ in range(35)]
        expected = np.quantile(draws, [.05, .95], axis=0)
        np.testing.assert_array_equal(actual, expected)
        json.dumps(actual, allow_nan=False)

    def test_rejects_duplicate_or_mismatched_targets_and_metrics(self):
        row = record("a", "A", 0, .5)
        for rows in [[], [row, row], [row, record("a", "B", 1, .5)]]:
            with self.assertRaises(ValueError):
                aggregate_target_records(rows)
        with self.assertRaises(ValueError):
            summarize_runs({0: [row], 1: [record("a", "A", 1, .5)]})
        with self.assertRaises(ValueError):
            paired_comparison({0: [row]}, {0: [record("a", "A", 1, .5)]})
        bad = record("a", "A", 0, .5)
        bad["metrics"] = {"recall": .5}
        with self.assertRaises(ValueError):
            paired_comparison({0: [row]}, {0: [bad]})
        with self.assertRaises(ValueError):
            summarize_runs({0: [row], "0": [row]})
        for values, n, alpha in [([], 10, .05), ([0, np.nan], 10, .05), ([1], 0, .05), ([1], 10, 1)]:
            with self.assertRaises(ValueError):
                bootstrap_ci(values, n, alpha)

    def test_saved_development_scores_and_paired_ci(self):
        # Optional independent audit fixture outside the repository. Its saved
        # per-object values are already target means, so wrap one record/object.
        release = Path(__file__).resolve().parents[2] / "selection-repair-audit" / "release" / "outputs" / "pre_aws_validation"
        path = release / "baselines" / "grid_results.json"
        if not path.exists():
            self.skipTest("Saved development audit fixture is not present")
        grid = json.loads(path.read_text())
        reported = json.loads((release / "paired_vs_smoothing.json").read_text())
        def wrap(method):
            return {str(s): [record(oid, v["category"], "object_mean", v["values"][0]) for oid, v in run["objects"].items()]
                    for s, run in enumerate(grid[method]["0.5"])}
        learned, smooth = wrap("repair290"), wrap("smooth16")
        self.assertAlmostEqual(summarize_runs(learned, 2000, seed=444)["mean"]["iou"], .38957371840815497, places=13)
        self.assertAlmostEqual(summarize_runs(smooth, 2000, seed=444)["mean"]["iou"], .3805377091825648, places=13)
        comparison = paired_comparison(learned, smooth, 2000, seed=444)
        self.assertAlmostEqual(comparison["mean"]["iou"], reported["iou_delta"], places=13)
        np.testing.assert_allclose(comparison["paired_ci"]["iou"], reported["object_bootstrap_ci"], atol=1e-14, rtol=0)


class RunLogTests(unittest.TestCase):
    def test_append_only_json_provenance_and_config_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "isolated.jsonl"
            cfg = {"split": "synthetic-test", "threshold": .5, "nested": {"seed": 0}}
            first = log_test_run("synthetic logger verification", cfg, {"data_opened": False}, log_path=path)
            initial_bytes = path.read_bytes()
            cfg["nested"]["seed"] = 99
            second = log_test_run("synthetic logger repeat", {"split": "synthetic-test", "seed": 1}, log_path=path)
            self.assertTrue(path.read_bytes().startswith(initial_bytes))
            lines = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(lines, [first, second])
            self.assertEqual(first["config"]["nested"]["seed"], 0)
            self.assertIsNotNone(datetime.fromisoformat(first["time"]).utcoffset())
            self.assertRegex(first["commit"], r"^[0-9a-f]{40}$|^[0-9a-f]{64}$")
            self.assertEqual(len(first["config_sha256"]), 64)
            self.assertIsInstance(first["git_dirty"], bool)

    def test_invalid_provenance_or_unavailable_git_prevents_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "absent.jsonl"
            for reason, config in [("", {"seed": 0}), ("reason", {}), ("reason", {"x": np.nan})]:
                with self.assertRaises(ValueError):
                    log_test_run(reason, config, log_path=path)
                self.assertFalse(path.exists())
            with patch("srepair.eval.run_log._git_state", side_effect=RuntimeError("no commit")):
                with self.assertRaises(RuntimeError):
                    log_test_run("reason", {"seed": 0}, log_path=path)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
