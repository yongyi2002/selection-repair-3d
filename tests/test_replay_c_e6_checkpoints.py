"""Small offline checks for strict loading and frozen-threshold differences."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('replay_c_e6_checkpoints', ROOT/'scripts/replay_c_e6_checkpoints.py')
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


class CheckpointReplayTest(unittest.TestCase):
    def test_real_torch_load_and_strict_missing_key_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root/'manifest.json'; manifest.write_text('{}')
            config = replay.ExperimentConfig(manifest=str(manifest), objects=str(root/'objects'),
                output=str(root/'original'), steps=4000, dino='none', backbone='small', threads=4,
                transforms=['identity']).to_dict()
            model = replay.experiment.build_model(replay.ExperimentConfig(**config))
            audit = {'updates': 4000, 'manifest_sha256': replay.sha(manifest), 'train_ids_sha256': 'a'*64,
                     'parameters': replay.experiment.parameter_count(model)}
            for name, value in [('config.json', config), ('audit.json', audit), ('results.json', {'output_threshold': .3})]:
                (root/name).write_text(json.dumps(value))
            state = {'format_version': 1, 'config': config, 'model': model.state_dict(), 'steps_completed': 4000,
                     'manifest_sha256': audit['manifest_sha256'], 'train_ids_sha256': audit['train_ids_sha256'],
                     'output_threshold': .3, 'pca_sha256': None, 'dino_feature_scale': None}
            torch.save(state, root/'checkpoint.pt')
            actual, cfg, pca, proof = replay.load_model(root, root/'objects', manifest, root/'new')
            self.assertTrue(proof['strict_state_dict_load'])
            self.assertTrue(proof['torch_load_weights_only'])
            self.assertEqual(proof['output_threshold'], .3)
            self.assertEqual(cfg.threads, 4)
            self.assertIsNone(pca)
            x = torch.rand(1, 8, 9)
            model.eval()
            with torch.no_grad():
                torch.testing.assert_close(actual(x), model(x), rtol=0, atol=0)
            state['model'].pop(next(iter(state['model'])))
            torch.save(state, root/'checkpoint.pt')
            with self.assertRaisesRegex(RuntimeError, 'Missing key'):
                replay.load_model(root, root/'objects', manifest, root/'bad')

    def test_small_probability_delta_can_change_frozen_mask_and_target_iou(self):
        old = np.array([[.3, .1]], dtype=np.float32)
        new = old.copy(); new[0, 0] = np.nextafter(np.float32(.3), np.float32(0))
        difference = replay.compare_arrays(old, new, .3)
        self.assertTrue(difference['allclose_atol_1e-6_rtol_1e-5'])
        self.assertEqual(difference['frozen_threshold_mask_differences'], 1)
        truth = {'objects': {'a': {'category': 'chair', 'mask': np.array([[1, 0]])}}}
        before, _ = replay.frozen_metrics({'a': old}, truth, .3)
        after, aggregate = replay.frozen_metrics({'a': new}, truth, .3)
        details, maximum = replay.compare_target_metrics(before, after)
        self.assertEqual(maximum, {'iou': 1., 'precision': 1., 'recall': 1.})
        self.assertEqual(aggregate['category_macro']['iou'], 0.)
        self.assertEqual(details[0]['delta']['iou'], -1.)


if __name__ == '__main__':
    unittest.main()
