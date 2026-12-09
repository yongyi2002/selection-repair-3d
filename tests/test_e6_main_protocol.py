"""Offline orchestration checks for inherited B main protocol; no AWS/training."""
import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from srepair.eval import e6_development as e6
from srepair.preprocess.e7_subsets import train_ids_sha256


class MainProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        self.objects = self.data / "objects"
        for oid in ("train1", "val1"):
            (self.objects / oid).mkdir(parents=True)
            (self.objects / oid / "dino_feat.npy").write_bytes(b"fake DINO; not loaded")
            (self.objects / oid / "feat_vis.npy").write_bytes(b"fake visibility; not loaded")
        e6.write_json(self.objects / "val1/meta.json", {
            "object_id": "val1", "split": "val", "seen": True,
            "set_targets": ["set1"], "instance_targets": ["left", "right"]})
        self.rows = [{"object_id": oid, "split": split, "seen": True}
                     for oid, split in (("train1", "train"), ("val1", "val"), ("sealed", "test"))]
        self.manifest = self.data / "bulk500.json"
        e6.write_json(self.manifest, {"objects": self.rows})
        self.pca = self.root / "pca.npz"
        self.pca.write_bytes(b"fake PCA artifact; never loaded")
        self.pa = {"pca_sha256": e6.sha256(self.pca), "manifest_sha256": e6.sha256(self.manifest),
                   "train_ids_sha256": train_ids_sha256(["train1"]),
                   "centered": True, "whiten": False, "feature_scale": 10.6931,
                   "feature_scale_method": "std of PC1 over visible train points", "feature_scale_ddof": 0,
                   **{key+"_sha256": {"train1": e6.sha256(self.objects/"train1"/(key+".npy"))}
                      for key in ("dino_feat", "feat_vis")}}
        e6.write_json(self.pca.with_suffix(".json"), self.pa)
        self.handoff = self.root / "handoff"
        for protocol in ("text", "click"):
            for seed in (0, 1, 2):
                for arm in e6.ARMS:
                    experiment, source, dino = e6.ARM_SETTINGS[arm]
                    folder = self.handoff / f"{experiment}/{protocol}/{arm}/seed{seed}"
                    folder.mkdir(parents=True)
                    cfg = e6.ExperimentConfig(manifest="original_manifest", objects="original_objects",
                        output="original_output", protocol=protocol, seed=seed, steps=4000, dino=dino,
                        source=source, output_thresholds=[.1, .2, .3, .4, .5, .6, .7], log_every=1000).to_dict()
                    e6.write_json(folder/"config.json", cfg)
                    e6.write_json(folder/"results.json", {"status": "complete", "parameters": 15009})
                    if dino != "none":
                        e6.write_json(folder/"pca.json", self.pa)

    def tearDown(self):
        self.tmp.cleanup()

    def plan(self, **kwargs):
        return e6.prepare_plan(self.objects, self.manifest, self.root/"output",
                               b_handoff=self.handoff, pca=self.pca, **kwargs)

    def fake_run(self, item, log_path, timeout_seconds):
        cfg = item["config"]
        out = Path(cfg["output"]); out.mkdir(parents=True)
        e6.write_json(out/"config.json", cfg)
        params = (e6.DINO_PARAMETERS if cfg["dino"] != "none" else e6.EXPECTED_PARAMETERS)[cfg["backbone"]]
        e6.write_json(out/"audit.json", {
            "updates": cfg["steps"], "parameters": params, "test_arrays_read": False,
            "manifest_sha256": e6.sha256(self.manifest), "train_ids": ["train1"], "val_ids": ["val1"],
            "train_ids_sha256": train_ids_sha256(["train1"]),
            "source_counts": {k: cfg["steps"]*4 if cfg["source"] == k else 0 for k in ("real", "sim", "legacy")},
            "sample_schedule_sha256": f"{cfg['protocol']}_{cfg['seed']}_{cfg['steps']}",
            "train_files_sha256": {"same": "train"}, "val_files_sha256": {"same": "val"}})
        e6.write_json(out/"results.json", {"status": "complete", "parameters": params,
            "trace": [{"step": cfg["steps"], "loss": .5, "elapsed_seconds": .01*cfg["steps"]}]})
        shutil.copyfile(self.pca, out/"pca.npz")
        e6.write_json(out/"pca.json", self.pa)
        (out/"checkpoint.pt").write_bytes(b"fake; never loaded")
        Path(log_path).write_text("offline mock")
        return {"wall_seconds": 1+.01*cfg["steps"], "returncode": 0}

    def test_main_inherits_nine_click_runs_and_exact_hyperparameters(self):
        plan = self.plan()
        full = [r for r in plan["runs"] if r["stage"] == "development"]
        self.assertEqual(len(plan["runs"]), 10)
        self.assertEqual(len(full), 9)
        self.assertEqual([r["name"] for r in full], plan["full_study"])
        for item in full:
            cfg = item["config"]
            self.assertEqual((cfg["steps"], cfg["head"], cfg["threads"]), (4000, "direct", 4))
            self.assertFalse(cfg["parameter_matched"])
            self.assertEqual(cfg["dino"], e6.ARM_SETTINGS[item["arm"]][2])
            self.assertEqual(cfg["output_thresholds"], [.1, .2, .3, .4, .5, .6, .7])
            self.assertEqual(cfg["pca"], str(self.pca.resolve()) if cfg["dino"] != "none" else None)
        self.assertFalse(plan["pretrained_weights"])
        self.assertFalse(plan["test_evaluated"])

    def test_refuses_wrong_pca_or_shortened_budget(self):
        with self.assertRaisesRegex(ValueError, "4000"):
            self.plan(steps=1500)
        self.pca.write_bytes(b"different fitted PCA")
        with self.assertRaisesRegex(ValueError, "PCA bytes differ"):
            self.plan()
        self.assertFalse((self.root/"output").exists())

    def test_text_is_gated_and_requires_recorded_confirmation(self):
        with self.assertRaisesRegex(ValueError, "Text runs are gated"):
            self.plan(protocols=["text"])
        plan = self.plan(protocols=["text"], text_v2_confirmation="test-only no-V3 confirmation")
        self.assertEqual(len(plan["runs"]), 10)
        self.assertTrue(all(r["config"]["protocol"] == "text" for r in plan["runs"]))

    def test_single_seed_protocol_job_stays_provisional(self):
        plan = self.plan(protocols=["click"], seeds=[2], arms=["b_dino"])
        self.assertEqual(len(plan["runs"]), 2)
        self.assertEqual(plan["benchmark_protocol"], "click")
        with patch.object(e6, "check_device", return_value={}), patch.object(e6, "run_process", side_effect=self.fake_run):
            status = e6.execute_plan(plan)
        self.assertEqual(status["status"], "complete")
        self.assertFalse(status["fully_matched"])
        self.assertTrue(status["provisional"])
        self.assertEqual(status["b_reference_comparisons"]["development__click__b_dino__pointnet2__seed2"]["status"], "audit_missing")

    def test_budget_admits_one_run_without_requiring_whole_study(self):
        plan = self.plan(max_seconds=200)
        with patch.object(e6, "check_device", return_value={}), \
             patch.object(e6, "run_process", side_effect=self.fake_run) as run, \
             patch.object(e6, "estimate_one", side_effect=[40, 80]):
            status = e6.execute_plan(plan)
        self.assertEqual(status["status"], "budget_blocked")
        self.assertEqual(run.call_count, 2)  # benchmark and one complete 4000-step run
        self.assertEqual(status["completed"][-1], "development__click__b_dino__pointnet2__seed0")
        self.assertTrue(all(r["config"]["steps"] == 4000 for r in plan["runs"] if r["stage"] == "development"))

    def test_benchmark_only_does_not_claim_full_study(self):
        plan = self.plan(benchmark_only=True)
        self.assertEqual(len(plan["runs"]), 1)
        with patch.object(e6, "check_device", return_value={}), patch.object(e6, "run_process", side_effect=self.fake_run):
            status = e6.execute_plan(plan)
        self.assertTrue(status["benchmark_only"])
        self.assertFalse(status["fully_matched"])

    def test_payload_includes_original_pca_and_trainval_dino_only(self):
        path = e6.REPO/"scripts/package_c_e6.py"
        spec = importlib.util.spec_from_file_location("package_c_e6", path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        files, main = module.main_assets(self.data, self.handoff, self.pca, self.rows[:2])
        self.assertIn("data/pca/full_train.npz", files)
        self.assertIn("data/objects/train1/dino_feat.npy", files)
        self.assertIn("data/objects/val1/dino_feat.npy", files)
        self.assertIn("data/objects/train1/sim_prompt_click.npy", files)
        self.assertIn("data/objects/train1/sim_prompt_text.npy", files)
        self.assertFalse(any("sealed" in name for name in files))
        self.assertEqual(main["steps"], 4000)
        self.pca.write_bytes(b"wrong PCA")
        with self.assertRaisesRegex(ValueError, "original PCA"):
            module.main_assets(self.data, self.handoff, self.pca, self.rows[:2])


if __name__ == "__main__":
    unittest.main()
