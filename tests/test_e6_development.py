"""C orchestration tests: fake artifacts/processes only, no real training."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from srepair.eval.e6_development import (EXPECTED_PARAMETERS, execute_plan,
    load_json, prepare_plan, sha256, validate_product, write_json)


MODULE = "srepair.eval.e6_development"


class E6DevelopmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.objects = self.root / "objects"
        (self.objects / "val1").mkdir(parents=True)
        write_json(self.objects / "val1/meta.json", {"object_id": "val1", "split": "val", "seen": True,
                   "set_targets": ["back"], "instance_targets": ["left", "right"]})
        self.manifest = self.root / "manifest.json"
        write_json(self.manifest, {"objects": [
            {"object_id": "train1", "split": "train", "seen": True},
            {"object_id": "val1", "split": "val", "seen": True},
            {"object_id": "poison_test_no_folder", "split": "test", "seen": False}]})

    def tearDown(self):
        self.tmp.cleanup()

    def plan(self, **kwargs):
        return prepare_plan(self.objects, self.manifest, self.root / "output", **kwargs)

    def fake_run(self, item, log_path, timeout_seconds):
        cfg = item["config"]
        out = Path(cfg["output"])
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "config.json", cfg)
        audit = {"updates": cfg["steps"], "parameters": EXPECTED_PARAMETERS[cfg["backbone"]],
                 "test_arrays_read": False, "manifest_sha256": sha256(self.manifest),
                 "train_ids": ["train1"], "val_ids": ["val1"], "train_ids_sha256": "train_ids",
                 "source_counts": {"real": cfg["steps"] * 4, "sim": 0, "legacy": 0},
                 "sample_schedule_sha256": f"schedule_{cfg['protocol']}_{cfg['steps']}",
                 "train_files_sha256": {"points": "same"}, "val_files_sha256": {"points": "same"}}
        result = {"status": "complete", "parameters": EXPECTED_PARAMETERS[cfg["backbone"]],
                  "trace": [{"step": cfg["steps"], "loss": 1.0, "elapsed_seconds": 0.01 * cfg["steps"]}]}
        write_json(out / "audit.json", audit)
        write_json(out / "results.json", result)
        (out / "checkpoint.pt").write_bytes(b"fake checkpoint; never loaded")
        Path(log_path).write_text("retained stdout and stderr\n")
        return {"wall_seconds": 1. + .01 * cfg["steps"], "returncode": 0}

    def test_plan_is_four_matched_fresh_runs_and_never_reads_test(self):
        plan = self.plan()
        self.assertEqual(plan["val_targets"], {"text": 1, "click": 2})
        full = [x for x in plan["runs"] if x["stage"] == "development"]
        self.assertEqual(len(full), 4)
        self.assertEqual({x["config"]["protocol"] for x in full}, {"text", "click"})
        self.assertFalse(plan["resume_benchmarks"])
        for a, b in ((full[0], full[1]), (full[2], full[3])):
            ca, cb = a["config"].copy(), b["config"].copy()
            for key in ("backbone", "output"):
                ca.pop(key); cb.pop(key)
            self.assertEqual(ca, cb)
        self.assertFalse(any("checkpoint" in key for x in plan["runs"] for key in x["config"]))
        with self.assertRaises(FileExistsError):
            self.plan()

    def test_execute_all_runs_and_match_schedules(self):
        plan = self.plan()
        with patch(MODULE + ".check_device", return_value={"device": "cuda", "gpu": "fake"}), \
             patch(MODULE + ".run_process", side_effect=self.fake_run) as run:
            status = execute_plan(plan)
        self.assertEqual(status["status"], "complete")
        self.assertEqual(run.call_count, 6)
        self.assertEqual(len(status["completed"]), 6)
        self.assertEqual(status["matched_protocols"], ["text", "click"])
        with self.assertRaises(FileExistsError):
            execute_plan(plan)

    def test_cuda_failure_never_launches_cpu(self):
        plan = self.plan()
        with patch(MODULE + ".check_device", side_effect=RuntimeError("CUDA unavailable")), \
             patch(MODULE + ".run_process") as run:
            with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                execute_plan(plan)
        self.assertFalse(run.called)
        self.assertEqual(load_json(self.root / "output/status.json")["status"], "failed")

    def test_budget_gate_retains_benchmarks_and_does_not_reduce_steps(self):
        plan = self.plan(max_seconds=130)
        with patch(MODULE + ".check_device", return_value={}), \
             patch(MODULE + ".run_process", side_effect=self.fake_run) as run:
            status = execute_plan(plan)
        self.assertEqual(status["status"], "budget_blocked")
        self.assertEqual(run.call_count, 2)
        self.assertFalse((self.root / "output/development").exists())
        self.assertTrue(all(x["config"]["steps"] == 1500 for x in plan["runs"] if x["stage"] == "development"))

    def test_schedule_mismatch_stops_before_second_protocol(self):
        plan = self.plan()
        def broken(item, log, timeout):
            runtime = self.fake_run(item, log, timeout)
            if item["stage"] == "development" and item["config"]["backbone"] == "pointnet2":
                path = Path(item["config"]["output"]) / "audit.json"
                value = load_json(path); value["sample_schedule_sha256"] = "different"
                write_json(path, value)
            return runtime
        with patch(MODULE + ".check_device", return_value={}), \
             patch(MODULE + ".run_process", side_effect=broken) as run:
            with self.assertRaisesRegex(ValueError, "sample_schedule"):
                execute_plan(plan)
        self.assertEqual(run.call_count, 4)

    def test_product_rejects_wrong_steps_parameters_and_test_access(self):
        plan = self.plan()
        item = plan["runs"][0]
        self.fake_run(item, self.root / "fake.log", 10)
        path = Path(item["config"]["output"]) / "audit.json"
        original = load_json(path)
        for key, value in (("updates", 99), ("parameters", -1), ("test_arrays_read", True)):
            with self.subTest(key=key):
                changed = dict(original, **{key: value}); write_json(path, changed)
                with self.assertRaises(ValueError):
                    validate_product(item, plan)
        write_json(path, original)

    def test_changed_config_fails_before_any_subprocess(self):
        plan = self.plan()
        path = Path(plan["runs"][0]["config_file"])
        cfg = load_json(path); cfg["steps"] = 2; write_json(path, cfg)
        with patch(MODULE + ".check_device", return_value={}), patch(MODULE + ".run_process") as run:
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                execute_plan(plan)
        self.assertFalse(run.called)

    def test_timeout_records_budget_blocked_without_retry(self):
        plan = self.plan()
        with patch(MODULE + ".check_device", return_value={}), \
             patch(MODULE + ".run_process", side_effect=TimeoutError("deadline")) as run:
            status = execute_plan(plan)
        self.assertEqual(status["status"], "budget_blocked")
        self.assertEqual(run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
