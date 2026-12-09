"""Synthetic-only admission and data-contract tests for the supplementary batch."""
import copy
import gzip
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

_path = Path(__file__).resolve().parents[1] / "scripts/run_segment_vote_supplement.py"
_spec = importlib.util.spec_from_file_location("segment_supplement", _path)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


class SupplementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.objects = self.root / "objects"
        self.objects.mkdir()
        self.out = self.root / "output"
        self.log = self.root / "log.jsonl"
        self.plan_path = self.root / "plan.json"
        self.release_path = self.root / "release.json"
        self.refs = self.root / "refs.json.gz"
        self.refs.write_bytes(gzip.compress(b'{}'))
        self.row = self.object("fixture", True, "val")
        self.plan = {"status": "proposed", "points": 32,
            "settings": copy.deepcopy(runner.SETTINGS),
            "code_sha256": {str(_path.relative_to(runner.ROOT)): runner.file_sha256(_path)},
            "objects": {"val": [self.row], "test": [self.row]},
            "expected_counts": {"val": {"objects": 1, "seen": 1, "unseen": 0}},
            "paths": {"test_output": str(self.out), "test_batch_log": str(self.log)},
            "reference_sha256": runner.file_sha256(self.refs)}
        self.write_plan()
        self.git = patch.object(runner, "git_identity", return_value=("a" * 40, ""))
        self.git.start()
        self.addCleanup(self.git.stop)

    def object(self, oid, seen, split):
        folder = self.objects / oid
        folder.mkdir()
        # Two flat bands supply a meaningful point graph without real data.
        x = np.linspace(0, 1, 16)
        points = np.concatenate([np.column_stack([x, np.zeros(16), x * 0]),
                                 np.column_stack([x, np.ones(16), x * 0])])
        mask = np.zeros((2, 32), dtype=np.uint8)
        mask[0, :16] = 1
        mask[1, 16:] = 1
        raw = mask.astype(np.float32) * .9
        meta = {"object_id": oid, "category": "FixtureA" if seen else "FixtureB",
                "seen": seen, "split": split, "prompt_version": "v2",
                "set_targets": [{"name": "lower"}, {"name": "upper"}],
                "instance_targets": [{"name": "lower"}, {"name": "upper"}]}
        (folder / "meta.json").write_text(json.dumps(meta))
        arrays = {"points.npy": points, "raw_prompt_text_logit.npy": raw,
                  "raw_prompt_click_logit.npy": raw,
                  "feat_vis.npy": np.ones(32, dtype=np.uint8),
                  "prompt_vis_click.npy": np.ones((2, 32), dtype=np.uint8),
                  "gt_mask_set.npy": mask, "gt_mask_instance.npy": mask}
        for name, value in arrays.items():
            np.save(folder / name, value)
        return {"object_id": oid, "category": meta["category"], "seen": seen,
                "files": {name: runner.file_sha256(folder / name) for name in runner.FILES}}

    def write_plan(self):
        self.plan_path.write_text(json.dumps(self.plan))

    def release(self):
        self.plan["status"] = "confirmed"
        self.write_plan()
        self.release_path.write_text(json.dumps({"status": "released",
            "plan_sha256": runner.file_sha256(self.plan_path), "execution_commit": "a" * 40,
            "a_confirmation": "synthetic A fixture", "c_confirmation": "synthetic C fixture"}))

    def preflight(self, mode="test", release=True):
        return runner.preflight(self.plan_path, mode=mode, objects=self.objects,
            output=self.out, batch_log=self.log, references=self.refs,
            release_path=self.release_path if release else None)

    def test_proposed_plan_cannot_read_or_start_test(self):
        with patch.object(runner.np, "load", side_effect=AssertionError("must not load")):
            with self.assertRaisesRegex(ValueError, "not confirmed"):
                self.preflight()
        self.assertFalse(self.out.exists())
        self.assertFalse(self.log.exists())

    def test_missing_or_mismatched_release_denied(self):
        self.plan["status"] = "confirmed"
        self.write_plan()
        with self.assertRaisesRegex(ValueError, "separate test release"):
            self.preflight(release=False)
        self.release()
        data = json.loads(self.release_path.read_text())
        data["plan_sha256"] = "0" * 64
        self.release_path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "plan hash"):
            self.preflight()

    def test_dirty_checkout_and_missing_confirmation_denied(self):
        self.release()
        with patch.object(runner, "git_identity", return_value=("a" * 40, " M source.py\n")):
            with self.assertRaisesRegex(ValueError, "clean"):
                self.preflight()
        release = json.loads(self.release_path.read_text())
        release["c_confirmation"] = ""
        self.release_path.write_text(json.dumps(release))
        with self.assertRaisesRegex(ValueError, "c_confirmation"):
            self.preflight()

    def test_preexisting_batch_and_output_are_never_reused(self):
        self.release()
        self.log.write_text("old evidence")
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.preflight()
        self.assertEqual(self.log.read_text(), "old evidence")
        self.log.unlink()
        self.out.mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.preflight()

    def test_source_hash_and_fixed_setting_changes_denied(self):
        self.plan["code_sha256"][next(iter(self.plan["code_sha256"]))] = "0" * 64
        self.write_plan()
        with self.assertRaisesRegex(ValueError, "Code hash"):
            self.preflight(mode="rehearse")
        self.plan["settings"]["max_angle_deg"] = 20
        self.write_plan()
        with self.assertRaisesRegex(ValueError, "Settings"):
            self.preflight(mode="rehearse")

    def test_changed_point_identity_is_logged_failure_and_not_retried(self):
        path = self.objects / "fixture/points.npy"
        points = np.load(path)
        points[0, 0] += .01
        np.save(path, points)
        with self.assertRaisesRegex(ValueError, "Input hash"):
            runner.run_batch(self.plan_path, mode="rehearse", objects=self.objects,
                             output=self.out, batch_log=self.log)
        events = [json.loads(line)["event"] for line in self.log.read_text().splitlines()]
        self.assertEqual(events, ["started", "failed"])
        with self.assertRaisesRegex(ValueError, "already exists"):
            runner.run_batch(self.plan_path, mode="rehearse", objects=self.objects,
                             output=self.out, batch_log=self.log)

    def test_synthetic_rehearsal_preserves_float32_order_and_coverage(self):
        other = self.object("not_selected_test_fixture", False, "test")
        self.plan["objects"]["test"] = [other]
        self.write_plan()
        original = runner.np.load
        def guarded(path, *args, **kwargs):
            if "not_selected_test_fixture" in str(path):
                raise AssertionError("rehearsal touched a test fixture")
            return original(path, *args, **kwargs)
        with patch.object(runner.np, "load", side_effect=guarded):
            receipt = runner.run_batch(self.plan_path, mode="rehearse", objects=self.objects,
                                       output=self.out, batch_log=self.log)
        self.assertEqual(receipt["targets"], {"text": 2, "click": 2})
        records = json.loads((self.out / "records.json").read_text())
        for protocol in runner.PROTOCOLS:
            for method in runner.METHODS:
                a = np.load(self.out / "predictions" / method / protocol / "fixture.npy")
                self.assertEqual(a.shape, (2, 32))
                self.assertEqual(a.dtype, np.float32)
                self.assertEqual([r["target_id"] for r in records[protocol][method]], ["0", "1"])
        self.assertEqual([json.loads(line)["event"] for line in self.log.read_text().splitlines()],
                         ["started", "finished"])

    def test_metadata_target_or_split_change_rejected_even_if_hash_updated(self):
        folder = self.objects / "fixture"
        meta = json.loads((folder / "meta.json").read_text())
        meta["split"] = "test"
        (folder / "meta.json").write_text(json.dumps(meta))
        self.row["files"]["meta.json"] = runner.file_sha256(folder / "meta.json")
        with self.assertRaisesRegex(ValueError, "split/prompt"):
            runner.checked_inputs(self.objects, self.row, "val", 32)

    def test_reference_seed_and_target_alignment_are_enforced(self):
        def row(oid="o", seen=True):
            return {"object_id": oid, "category": "A" if seen else "B", "target_id": "0",
                    "seen": seen, "metrics": {k: .5 for k in runner.METRICS}}
        base = [row(), row("u", False)]
        records = {p: {m: copy.deepcopy(base) for m in runner.METHODS} for p in runner.PROTOCOLS}
        methods = {m: {"runs": {s: copy.deepcopy(base) for s in
                   (("seed0", "seed1", "seed2") if m == "main" else ("deterministic",))}}
                   for m in ("raw", "smooth16", "main", "pointsam_mask")}
        refs = {"protocols": {p: {"methods": copy.deepcopy(methods)} for p in runner.PROTOCOLS}}
        refs["protocols"]["text"]["methods"]["main"]["runs"].pop("seed2")
        with self.assertRaisesRegex(ValueError, "seed set"):
            runner.summaries(records, refs, mode="test")
        refs["protocols"]["text"]["methods"] = copy.deepcopy(methods)
        refs["protocols"]["text"]["methods"]["raw"]["runs"]["deterministic"][0]["target_id"] = "9"
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            runner.summaries(records, refs, mode="test")

    def test_gzip_reference_reader(self):
        self.assertEqual(runner.read_json(self.refs), {})

    def test_runtime_version_mismatch_denied_before_arrays(self):
        self.plan["runtime"] = {"package_versions": {"numpy": "0.0.0"}}
        self.write_plan()
        with patch.object(runner.np, "load", side_effect=AssertionError("must not load")):
            with self.assertRaisesRegex(ValueError, "Package version"):
                self.preflight(mode="rehearse")
        self.plan["runtime"] = {"python_major_minor": [1, 0]}
        self.write_plan()
        with self.assertRaisesRegex(ValueError, "Python major/minor"):
            self.preflight(mode="rehearse")

    def test_required_aws_rehearsal_proof_is_hash_bound_and_complete(self):
        self.plan["runtime"] = {"aws_full_val_rehearsal_required_before_test": True}
        self.plan["paths"]["aws_val_output"] = str(self.root / "aws_val")
        self.plan["expected_val_targets"] = {"text": 2, "click": 2}
        self.release()
        with self.assertRaisesRegex(ValueError, "receipt hash is required"):
            self.preflight()
        proof = {"mode": "rehearse", "complete": True,
                 "plan_sha256": runner.file_sha256(self.plan_path),
                 "head": "a" * 40, "git_status_porcelain": "",
                 "code_sha256": self.plan["code_sha256"],
                 "counts": {"objects": 1, "seen": 1, "unseen": 0},
                 "targets": {"text": 2, "click": 2}}
        path = Path(self.plan["paths"]["aws_val_output"]) / "receipt.json"
        path.parent.mkdir()
        path.write_text(json.dumps(proof))
        release = json.loads(self.release_path.read_text())
        release["aws_rehearsal_receipt_sha256"] = "0" * 64
        self.release_path.write_text(json.dumps(release))
        with self.assertRaisesRegex(ValueError, "receipt hash mismatch"):
            self.preflight()
        release["aws_rehearsal_receipt_sha256"] = runner.file_sha256(path)
        self.release_path.write_text(json.dumps(release))
        # A matched hash admits a completed full-coverage proof, without arrays.
        with patch.object(runner.np, "load", side_effect=AssertionError("must not load")):
            self.preflight()
        for key, bad_value, message in [
                ("complete", False, "did not complete"),
                ("counts", {"objects": 0, "seen": 0, "unseen": 0}, "coverage mismatch"),
                ("targets", {"text": 1, "click": 2}, "target coverage mismatch"),
                ("head", "b" * 40, "checkout mismatch"),
                ("code_sha256", {}, "code mismatch")]:
            bad = {**proof, key: bad_value}
            path.write_text(json.dumps(bad))
            release["aws_rehearsal_receipt_sha256"] = runner.file_sha256(path)
            self.release_path.write_text(json.dumps(release))
            with self.assertRaisesRegex(ValueError, message):
                self.preflight()

    def test_explicit_direct_user_authorization_is_exactly_bound(self):
        self.plan["authorization_mode"] = "user_direct"
        self.plan["user_authorization"] = "Synthetic user: run the fixed batch once without rehearsal."
        self.plan["runtime"] = {"aws_full_val_rehearsal_required_before_test": False}
        self.release()
        release = json.loads(self.release_path.read_text())
        release["authorization_mode"] = "user_direct"
        release.pop("a_confirmation")
        release.pop("c_confirmation")
        self.release_path.write_text(json.dumps(release))
        with self.assertRaisesRegex(ValueError, "user authorization is required"):
            self.preflight()
        release["user_authorization"] = "A different instruction"
        self.release_path.write_text(json.dumps(release))
        with self.assertRaisesRegex(ValueError, "authorization differs"):
            self.preflight()
        release["user_authorization"] = self.plan["user_authorization"]
        self.release_path.write_text(json.dumps(release))
        with patch.object(runner.np, "load", side_effect=AssertionError("must not load")):
            self.preflight()
        # Direct mode must be explicitly registered; a release alone cannot
        # bypass the unchanged team-confirmation/rehearsal workflow.
        self.plan["authorization_mode"] = "team"
        self.write_plan()
        release["plan_sha256"] = runner.file_sha256(self.plan_path)
        self.release_path.write_text(json.dumps(release))
        with self.assertRaisesRegex(ValueError, "mode differs"):
            self.preflight()


if __name__ == "__main__":
    unittest.main()
