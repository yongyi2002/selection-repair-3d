"""Prediction identity and split isolation checks using temporary toy objects."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from srepair.eval.predictions import write_prediction, read_prediction
from srepair.eval.evaluate import discover_objects, load_protocol, main


def make_object(root, oid="toy", split="val"):
    folder = root / oid
    folder.mkdir()
    meta = {"object_id": oid, "category": "Chair", "split": split, "seen": True,
            "training_ready": False, "set_targets": [{"name": "leg"}],
            "instance_targets": [{"instance_id": 3, "name": "leg"}]}
    (folder / "meta.json").write_text(json.dumps(meta))
    np.save(folder / "points.npy", np.array([[0, 0, 0], [0, 1, 0], [1, .5, 0]], dtype=np.float32))
    np.save(folder / "gt_mask_set.npy", np.array([[1, 1, 0]], dtype=np.uint8))
    np.save(folder / "feat_vis.npy", np.array([1, 1, 0], dtype=np.uint8))
    np.save(folder / "raw_prompt_text_logit.npy", np.array([[.8, .1, 0]], dtype=np.float32))
    return folder, meta


class PredictionHandoffTests(unittest.TestCase):
    def test_round_trip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); folder, _ = make_object(root)
            p = np.array([[.1, .7, .3]], dtype=np.float32)
            write_prediction(root / "pred", folder, "text", p)
            np.testing.assert_array_equal(read_prediction(root / "pred", folder, "text"), p)
            with self.assertRaises(FileExistsError):
                write_prediction(root / "pred", folder, "text", p)

    def test_point_reordering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); folder, _ = make_object(root)
            write_prediction(root / "pred", folder, "text", np.zeros((1, 3), dtype=np.float32))
            x = np.load(folder / "points.npy"); np.save(folder / "points.npy", x[::-1])
            with self.assertRaisesRegex(ValueError, "points_sha256"):
                read_prediction(root / "pred", folder, "text")

    def test_bad_scores_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); folder, _ = make_object(root)
            for p in (np.array([[np.nan, 0, 0]]), np.ones((3, 1)), np.array([[1.2, 0, 0]])):
                with self.assertRaises(ValueError):
                    write_prediction(root / "pred", folder, "text", p)

    def test_prompt_version_mixing_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); folder, _ = make_object(root)
            write_prediction(root / "pred", folder, "text", np.zeros((1, 3), dtype=np.float32))
            np.save(folder / "raw_prompt_text_logit.npy", np.array([[.2, .1, 0]], dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "real_prompt_sha256"):
                read_prediction(root / "pred", folder, "text")

    def test_test_targets_are_never_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); val, _ = make_object(root)
            test, _ = make_object(root, "sealed", "test")
            # Corrupt test arrays; discovery and val evaluation must not open them.
            (test / "gt_mask_set.npy").write_bytes(b"deliberately not a numpy array")
            found = discover_objects(root)
            self.assertEqual([p.name for p, _ in found], [val.name])
            with self.assertRaises(ValueError):
                discover_objects(root, "test")

    def test_intermediate_requires_explicit_evaluation_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, meta = make_object(Path(tmp))
            with self.assertRaisesRegex(ValueError, "intermediate"):
                load_protocol(folder, meta, "text")
            result = load_protocol(folder, meta, "text", allow_intermediate=True)
            self.assertEqual(result[2].shape, (1, 3))

    def test_full_toy_evaluation_including_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); objects = root / "objects"; objects.mkdir()
            make_object(objects)
            main(["--objects", str(objects), "--output", str(root / "out"), "--protocol", "text",
                  "--allow-intermediate-prompts", "--bootstrap", "20", "--threshold", ".9", "--edits"])
            state = json.loads((root / "out/status.json").read_text())
            self.assertTrue(state["complete"])
            self.assertFalse(state["test_evaluated"])
            controls = json.loads((root / "out/text/gt_edit_controls.json").read_text())
            self.assertTrue(all(r["evaluation"]["success"] for r in controls))
            summary = json.loads((root / "out/text/summary.json").read_text())
            self.assertEqual(summary["raw"]["mean"]["harm_all"], 0.0)
            self.assertEqual(summary["raw"]["mean"]["repair_all"], 0.0)

    def test_external_threshold_is_explicit_and_does_not_change_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); objects = root / "objects"; objects.mkdir()
            folder, _ = make_object(objects)
            write_prediction(root / "model/text", folder, "text", np.array([[.6,.6,.4]],dtype=np.float32))
            main(["--objects",str(objects),"--output",str(root/"out"),"--protocol","text",
                  "--allow-intermediate-prompts","--bootstrap","20","--edits",
                  "--prediction",f"learned={root/'model'}","--method-threshold","learned=.7"])
            config=json.loads((root/'out/config.json').read_text())
            self.assertEqual(config['method_thresholds'],{'raw':.5,'smooth16':.5,'learned':.7})
            summary=json.loads((root/'out/text/summary.json').read_text())
            self.assertEqual(summary['learned']['mean']['iou'],0.)
            self.assertEqual(summary['raw']['mean']['iou'],.5)
            edits=json.loads((root/'out/text/edit_summary.json').read_text())
            self.assertEqual(edits['learned/stretch/hard']['summary']['mean']['completion'],0.)
            self.assertEqual(edits['learned/stretch/hard']['summary']['mean']['empty_selection'],1.)
            self.assertEqual(edits['learned/stretch/hard']['summary']['mean']['success'],0.)
            self.assertGreater(edits['learned/stretch/soft']['summary']['mean']['completion'],0.)

    def test_raw_and_smoothing_thresholds_use_the_same_calibrated_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); objects=root/'objects';objects.mkdir()
            make_object(objects)
            main(['--objects',str(objects),'--output',str(root/'out'),'--protocol','text',
                  '--allow-intermediate-prompts','--bootstrap','20','--edits',
                  '--method-threshold','raw=.1','--method-threshold','smooth16=.7'])
            config=json.loads((root/'out/config.json').read_text())
            self.assertEqual(config['method_thresholds'],{'raw':.1,'smooth16':.7})
            summary=json.loads((root/'out/text/summary.json').read_text())
            self.assertEqual(summary['raw']['mean']['iou'],1.)
            self.assertEqual(summary['raw']['mean']['harm_all'],0.)
            self.assertEqual(summary['raw']['mean']['repair_all'],0.)
            self.assertEqual(summary['smooth16']['mean']['harm_all'],2/3)


if __name__ == "__main__":
    unittest.main()
