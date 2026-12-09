import importlib.util
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('registered_pointsam', ROOT / 'scripts/run_registered_pointsam.py')
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


class FakeBackend:
    def __init__(self): self.calls = []
    def encode(self, xyz, rgb): self.xyz = xyz
    def predict(self, coords, labels, mask):
        self.calls.append((np.array(coords), np.array(labels), None if mask is None else np.array(mask)))
        return np.array([[-1., 1., 0.], [1., -1., 1.]], np.float32), np.array([.9, .1], np.float32)


class RegisteredPointSamTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.folder = self.root / 'objects' / 'val_fake'
        self.folder.mkdir(parents=True)
        self.meta = {'object_id': 'val_fake', 'category': 'Chair', 'split': 'val', 'seen': True,
                     'set_targets': [{'name': 'arm', 'instance_ids': [7]}],
                     'instance_targets': [{'name': 'arm', 'instance_id': 7}], 'prompt_version': 'v2'}
        (self.folder / 'meta.json').write_text(json.dumps(self.meta))
        self.points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], np.float32)
        for name, array in {'points': self.points, 'feat_vis': np.ones(3, np.uint8),
                'raw_prompt_text_logit': np.array([[.1, .5, .9]], np.float32),
                'raw_prompt_click_logit': np.array([[.8, .2, .1]], np.float32),
                'prompt_vis_click': np.ones((1, 3), np.uint8)}.items():
            np.save(self.folder / (name + '.npy'), array, allow_pickle=False)
        clicks = {'instances': [{'instance_id': 7, 'views': [2], 'per_view': [
                  {'view': 2, 'clicks': [{'xyz': [.25, .4, .1], 'point_index': 99999}]}]}]}
        (self.folder / 'clicks.json').write_text(json.dumps(clicks))
        # Poison files make any accidental GT load observable.
        for name in ('gt_mask_set.npy', 'gt_mask_instance.npy'):
            (self.folder / name).write_bytes(b'not-an-array-never-read')

    def arguments(self, *extra):
        return ['--data', str(self.root / 'objects'), '--out', str(self.root / 'out'),
                '--source', str(self.root / 'source'), '--checkpoint', str(self.root / 'checkpoint'),
                '--execution-config', str(self.root / 'execution.json'), '--portable', *extra]

    def test_only_text_mask_and_exact_click_are_executed_without_gt(self):
        backend = FakeBackend(); loaded = []; original_load = np.load
        def observed(path, *a, **kw):
            loaded.append(Path(path).name); return original_load(path, *a, **kw)
        calls = []; original_adapter = module.PointSamAdapter
        class MaskOnlyAdapter(original_adapter):
            def text(self, p, vis, mode='mask', top_k=4):
                calls.append(mode); self_mode = mode
                if self_mode != 'mask': raise AssertionError('Unregistered text adapter')
                return super().text(p, vis, mode=mode, top_k=top_k)
        with patch.object(module, 'PointSamAdapter', MaskOnlyAdapter), patch.object(module, 'lifted_rgb',
                return_value=(np.full((3, 3), .5, np.float32), {'source': 'test fixture'})), patch.object(np, 'load', side_effect=observed):
            result = module.predict_object(self.folder, self.root / 'object_out', backend, split='val',
                                           bundle_root=self.root / 'predictions')
        self.assertEqual(calls, ['mask']); self.assertEqual(len(backend.calls), 2)
        self.assertIsNotNone(backend.calls[0][2]); self.assertIsNone(backend.calls[1][2])
        norm = original_adapter(backend); norm.set_pointcloud(self.points, np.full((3, 3), .5, np.float32))
        np.testing.assert_allclose(backend.calls[1][0], norm.normalization.apply([[.25, .4, .1]]))
        self.assertFalse(any(name.startswith('gt_') for name in loaded))
        self.assertEqual(set(result['predictions']), {'text_mask', 'click'})
        self.assertEqual([p.name for p in (self.root / 'predictions').iterdir()], ['mask'])
        self.assertEqual({p.name for p in (self.root / 'object_out').glob('*.npy')},
                         {'text_mask_logits.npy', 'click_logits.npy'})
        self.assertFalse(result['unregistered_adapter_executed'])

    def test_wrong_split_and_missing_test_access_stop_before_array_loading(self):
        for split in ('test', 'train', None):
            with self.subTest(split=split):
                meta = dict(self.meta)
                if split is None: meta.pop('split')
                else: meta['split'] = split
                (self.folder / 'meta.json').write_text(json.dumps(meta))
                with patch.object(np, 'load', side_effect=AssertionError('Array opened')) as loader:
                    with self.assertRaises(ValueError):
                        module.predict_object(self.folder, self.root / 'unused', FakeBackend(), split='val',
                                              bundle_root=self.root / 'unused_bundle')
                    loader.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'Test access requires'):
            module.predict_object(self.folder, self.root / 'unused', FakeBackend(), split='test',
                                  bundle_root=self.root / 'unused_bundle')

    def test_unregistered_topk_and_train_cli_are_refused(self):
        for extra in (['--split', 'val', '--top-k', '4'], ['--split', 'train']):
            with self.subTest(extra=extra), patch('sys.stderr', new_callable=io.StringIO), patch.object(module, 'execution_api') as api:
                with self.assertRaises(SystemExit): module.main(self.arguments(*extra))
                api.assert_not_called()

    def test_production_requires_gates_before_input_discovery_or_weight_read(self):
        api = SimpleNamespace(validate=Mock(return_value={'execution_commit': 'c' * 40}),
                              check_gates=Mock(side_effect=ValueError('gate incomplete')))
        base = self.arguments('--split', 'test', '--test-reason', 'frozen batch',
                              '--manifest', str(self.root / 'manifest.json'))
        with (patch.object(module, 'execution_api', return_value=api),
              patch.object(module, 'train_pilot_folders') as discover,
              patch.object(module, 'file_sha256') as digest):
            with self.assertRaisesRegex(ValueError, 'both rehearsal gates'): module.main(base)
            with self.assertRaisesRegex(ValueError, 'gate incomplete'):
                module.main(base + ['--gate-summary', str(self.root / 'gates.json')])
            discover.assert_not_called(); digest.assert_not_called()
            self.assertEqual(api.check_gates.call_count, 1)


if __name__ == '__main__': unittest.main()
