"""Behavioral regression checks for B's split gates, controls and handoff contract."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from srepair.model.configuration import E1_TRANSFORMS, ExperimentConfig
from srepair.model.data import ObjectStore, fit_feature_scale, prepare_pca, read_manifest, training_rows
from srepair.model.experiment import (build_model, infer, parameter_count, run,
                                      select_output_threshold, summarize)
from srepair.model.pointnet2 import PointNet2RepairNet, interpolate
from srepair.model.predict import predict
from srepair.model.suites import configurations, select_binary_configs
from srepair.preprocess.e7_subsets import file_sha256, train_ids_sha256
from srepair.preprocess.dino_pca import project

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('fake_object', REPO / 'tests/make_fake_object.py')
fake = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fake)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.objects = self.root / 'objects'
        self.rows = []
        for i, split in enumerate(('train', 'train', 'val', 'val')):
            oid = f'{split}_{i}'
            folder = self.objects / oid
            fake.make(folder, seed=i, n=96)
            meta = json.loads((folder / 'meta.json').read_text())
            meta.update(split=split, prompt_version='v2', training_ready=True,
                        simulator='spatial-empirical-v2.1')
            (folder / 'meta.json').write_text(json.dumps(meta))
            for protocol in ('text', 'click'):
                np.save(folder / f'sim_prompt_legacy_{protocol}.npy',
                        np.load(folder / f'sim_prompt_{protocol}.npy'))
            self.rows.append({k: meta[k] for k in ('object_id', 'category', 'split', 'seen')})
        # No test folder exists: any accidental held-out object read must fail.
        self.rows += [{'object_id': 'poison_seen_test', 'category': 'chair', 'seen': True, 'split': 'test'},
                      {'object_id': 'poison_unseen_test', 'category': 'guitar', 'seen': False, 'split': 'test'}]
        self.manifest = self.root / 'manifest.json'
        self.manifest.write_text(json.dumps({'objects': self.rows}))
        self.cfg = ExperimentConfig(str(self.manifest), str(self.objects), str(self.root / 'run'),
                                    steps=2, batch_size=2, points=96, neighbors=8,
                                    threads=1, log_every=2, output_thresholds=[0.4, 0.5, 0.6])
        self.train_rows = training_rows(self.cfg, read_manifest(self.manifest))
        self.val_rows = [r for r in self.rows if r['split'] == 'val']

    def tearDown(self):
        self.temp.cleanup()

    def test_pending_simulator_rejected_before_sim_array_read(self):
        path = self.objects / self.train_rows[0]['object_id'] / 'meta.json'
        meta = json.loads(path.read_text())
        meta['simulator'] = 'pending'
        path.write_text(json.dumps(meta))
        with patch('numpy.load', side_effect=AssertionError('No arrays may be read')):
            with self.assertRaisesRegex(ValueError, 'pending'):
                ObjectStore(replace(self.cfg, source='sim'), self.train_rows, 'train')
            with self.assertRaisesRegex(ValueError, 'pending'):
                ObjectStore(replace(self.cfg, source='mixed'), self.train_rows, 'train')

    def test_click_uses_instances_and_target_visibility(self):
        store = ObjectStore(replace(self.cfg, protocol='click'), self.train_rows, 'train')
        oid = store.ids[0]
        obj = store.object(oid)
        self.assertEqual(len(store.targets[oid]), 3)
        x, _ = store.features(oid, 0)
        np.testing.assert_array_equal(x[:, 4], obj['vis'][0])
        self.assertTrue(np.all(x[~obj['vis'][0], 3] == 0))
        text = ObjectStore(self.cfg, self.train_rows, 'train')
        self.assertEqual(len(text.targets[oid]), 2)

    def test_rank_invariance_in_all_prompt_channels_and_output(self):
        store = ObjectStore(replace(self.cfg, representation='rank'), self.val_rows, 'val')
        model = build_model(store.config)
        base, _ = infer(model, store)
        for change in E1_TRANSFORMS[1:6]:
            changed, diagnostic = infer(model, store, change)
            self.assertTrue(all(r['max_input_change'] == 0 for r in diagnostic))
            for oid in base:
                np.testing.assert_array_equal(base[oid], changed[oid])

    def test_matched_capacity_and_shuffled_feature_control(self):
        reference = replace(self.cfg, dino='pca64')
        control = replace(self.cfg, parameter_matched=True)
        self.assertLess(abs(parameter_count(build_model(reference)) / parameter_count(build_model(control)) - 1), 0.01)
        components = np.eye(384)[:64]
        pca = np.zeros(384), components, 2.0
        normal = ObjectStore(reference, self.train_rows, 'train', pca)
        shuffled = ObjectStore(replace(reference, dino='shuffled'), self.train_rows, 'train', pca)
        oid = normal.ids[0]
        a, b = normal.object(oid), shuffled.object(oid)
        vis = a['feat_vis']
        self.assertFalse(np.array_equal(a['dino'][vis], b['dino'][vis]))
        np.testing.assert_array_equal(np.sort(a['dino'][vis], axis=0), np.sort(b['dino'][vis], axis=0))
        self.assertTrue(np.all(b['dino'][~vis] == 0))
        np.testing.assert_array_equal(shuffled.features(oid, 0)[0][:, :9], normal.features(oid, 0)[0][:, :9])

    def test_pca_exact_subset_and_input_hashes_are_enforced(self):
        output = self.root / 'pca_fit'
        output.mkdir()
        cfg = replace(self.cfg, dino='pca64')
        _, audit = prepare_pca(cfg, self.train_rows, output)
        self.assertEqual(audit['train_ids'], [r['object_id'] for r in self.train_rows])
        reuse = self.root / 'pca_reuse'
        reuse.mkdir()
        cfg = replace(cfg, pca=str(output / 'pca.npz'))
        prepare_pca(cfg, self.train_rows, reuse)
        with self.assertRaisesRegex(ValueError, 'exact training subset'):
            prepare_pca(cfg, self.train_rows[:1], reuse)
        path = self.objects / self.train_rows[0]['object_id'] / 'dino_feat.npy'
        a = np.load(path)
        a[0, 0] += 1
        np.save(path, a)
        with self.assertRaisesRegex(ValueError, 'input hash'):
            prepare_pca(cfg, self.train_rows, reuse)

    def test_nested_subset_interface(self):
        ids = [self.train_rows[0]['object_id']]
        selection = self.root / 'subsets.json'
        selection.write_text(json.dumps({'manifest_sha256': file_sha256(self.manifest),
            'subsets': {'p025': ids}, 'train_ids_sha256': {'p025': train_ids_sha256(ids)}}))
        cfg = replace(self.cfg, train_ids={'file': str(selection), 'key': 'p025'})
        self.assertEqual([r['object_id'] for r in training_rows(cfg, self.rows)], ids)
        valid = json.loads(selection.read_text())
        for missing in ({}, {'other_key': train_ids_sha256(ids)}, None):
            bad = dict(valid)
            if missing is None:
                del bad['train_ids_sha256']
            else:
                bad['train_ids_sha256'] = missing
            selection.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'train_ids_sha256 entry is required'):
                training_rows(cfg, self.rows)
        selection.write_text(json.dumps(valid))
        bad = json.loads(selection.read_text())
        bad['subsets']['p025'] = ['poison_seen_test']
        bad['train_ids_sha256']['p025'] = train_ids_sha256(['poison_seen_test'])
        selection.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError, 'nontrain'):
            training_rows(cfg, self.rows)

    def test_feature_scale_matches_numpy_and_preserves_external_pca_bytes(self):
        output = self.root / 'scale_fit'
        output.mkdir()
        cfg = replace(self.cfg, dino='pca64')
        pca, audit = prepare_pca(cfg, self.train_rows, output)
        mean, components, scale = pca
        visible_projected = []
        for row in self.train_rows:
            folder = self.objects / row['object_id']
            features = np.load(folder / 'dino_feat.npy')
            visible = np.load(folder / 'feat_vis.npy').astype(bool)
            visible_projected.append(project(features, visible, mean, components)[visible])
        visible_projected = np.concatenate(visible_projected)
        expected = np.std(visible_projected[:, 0].astype('float64'), ddof=0)
        self.assertAlmostEqual(scale, expected, places=12)
        self.assertEqual(audit['feature_scale'], scale)
        self.assertEqual(audit['feature_scale_ddof'], 0)
        self.assertEqual(audit['feature_scale_visible_train_points'], len(visible_projected))
        self.assertEqual(audit['feature_scale_method'], 'std of PC1 over visible train points')
        self.assertEqual(audit['whiten'], False)
        store = ObjectStore(cfg, self.train_rows, 'train', pca)
        oid = store.ids[0]
        folder = self.objects / oid
        features, visible = np.load(folder / 'dino_feat.npy'), np.load(folder / 'feat_vis.npy')
        np.testing.assert_array_equal(store.object(oid)['dino'], project(features, visible, mean, components) / scale)
        before = (output / 'pca.npz').read_bytes()
        # Even if the source carries a stale scale, always recompute it from
        # this run's admitted training subset, never reuse the source scalar.
        stale_audit = dict(audit, feature_scale=12345.)
        (output / 'pca.json').write_text(json.dumps(stale_audit))
        reuse = self.root / 'scale_reuse'
        reuse.mkdir()
        reused, reused_audit = prepare_pca(replace(cfg, pca=str(output / 'pca.npz')), self.train_rows, reuse)
        self.assertEqual(reused[2], scale)
        self.assertEqual((reuse / 'pca.npz').read_bytes(), before)
        self.assertEqual(reused_audit['pca_sha256'], file_sha256(output / 'pca.npz'))
        self.assertEqual(reused_audit['source_pca_sha256'], file_sha256(output / 'pca.npz'))

    def test_feature_scale_is_train_only_and_rejects_zero_variance(self):
        mean, components = np.zeros(384), np.eye(384)[:64]
        with patch('numpy.load', side_effect=AssertionError('Must reject before arrays')):
            with self.assertRaisesRegex(ValueError, 'seen train'):
                fit_feature_scale(self.val_rows, self.objects, mean, components)
        for row in self.train_rows:
            path = self.objects / row['object_id'] / 'dino_feat.npy'
            features = np.load(path)
            features[:, 0] = 0
            np.save(path, features)
        with self.assertRaisesRegex(ValueError, 'finite and positive'):
            fit_feature_scale(self.train_rows, self.objects, mean, components)

    def test_dino_scale_checkpoint_replay_and_mismatch_rejection(self):
        cfg = replace(self.cfg, dino='pca64')
        result = run(cfg)
        checkpoint = Path(cfg.output) / 'checkpoint.pt'
        state = torch.load(checkpoint, weights_only=True)
        pca_audit = json.loads((Path(cfg.output) / 'pca.json').read_text())
        self.assertEqual(state['dino_feature_scale'], pca_audit['feature_scale'])
        replay = self.root / 'dino_replay'
        repeated = predict(checkpoint, replay)
        self.assertEqual(result['evaluation']['identity'], repeated['identity'])
        for row in self.val_rows:
            filename = Path('val/identity') / (row['object_id'] + '.npy')
            np.testing.assert_array_equal(np.load(Path(cfg.output) / filename), np.load(replay / filename))
        pca_audit['feature_scale'] *= 2
        (Path(cfg.output) / 'pca.json').write_text(json.dumps(pca_audit))
        with self.assertRaisesRegex(ValueError, 'feature scale'):
            predict(checkpoint, self.root / 'invalid_scale')
        self.assertFalse((self.root / 'invalid_scale').exists())

    def test_resume_matches_uninterrupted_training(self):
        # Mixed sources and augmentation exercise every training RNG stream.
        for backbone, dino in (('small', 'none'), ('pointnet2', 'pca64')):
            base = replace(self.cfg, source='mixed', representation='augment',
                           backbone=backbone, dino=dino, log_every=1)
            full = replace(base, steps=6, output=str(self.root / f'{backbone}_full'))
            half = replace(base, steps=3, output=str(self.root / f'{backbone}_half'))
            resumed = replace(base, steps=6, output=str(self.root / f'{backbone}_resumed'))
            expected = run(full)
            run(half)
            result = run(resumed, resume_from=half.output)
            a = torch.load(Path(full.output) / 'checkpoint.pt', weights_only=True)['model']
            b = torch.load(Path(resumed.output) / 'checkpoint.pt', weights_only=True)['model']
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assertTrue(torch.equal(a[key], b[key]), (backbone, key))
            full_audit = json.loads((Path(full.output) / 'audit.json').read_text())
            resumed_audit = json.loads((Path(resumed.output) / 'audit.json').read_text())
            for key in ('sample_schedule_sha256', 'source_counts', 'updates'):
                self.assertEqual(full_audit[key], resumed_audit[key])
            self.assertEqual(resumed_audit['resumed_from']['steps_completed'], 3)
            self.assertNotIn('resumed_from', full_audit)
            self.assertEqual(expected['evaluation'], result['evaluation'])
            self.assertEqual([r['step'] for r in result['trace']], list(range(1, 7)))
            for row in self.val_rows:
                filename = Path('val/identity') / (row['object_id'] + '.npy')
                np.testing.assert_array_equal(np.load(Path(full.output) / filename),
                                              np.load(Path(resumed.output) / filename))

    def test_resume_rejects_incompatible_runs_before_writing(self):
        prior = replace(self.cfg, output=str(self.root / 'prior'))
        run(prior)
        cases = [(replace(self.cfg, steps=4, lr=0.01, output=str(self.root / 'lr')), 'differs in'),
                 (replace(self.cfg, steps=2, output=str(self.root / 'short')), 'must exceed'),
                 (replace(self.cfg, steps=4, dino='pca64', output=str(self.root / 'dino')), 'differs in')]
        for cfg, message in cases:
            with self.assertRaisesRegex(ValueError, message):
                run(cfg, resume_from=prior.output)
            self.assertFalse(Path(cfg.output).exists())
        with self.assertRaisesRegex(ValueError, 'new output'):
            run(replace(self.cfg, steps=4, output=prior.output), resume_from=prior.output)
        (Path(prior.output) / 'train_state.pt').unlink()
        with self.assertRaisesRegex(ValueError, 'missing'):
            run(replace(self.cfg, steps=4, output=str(self.root / 'nostate')), resume_from=prior.output)

    def test_simulator_provenance_is_recorded_and_mixed_values_are_rejected(self):
        provenance = {'version': 'spatial-empirical-v2.1', 'calibration_sha256': 'a' * 64}
        for row in self.train_rows + self.val_rows:
            path = self.objects / row['object_id'] / 'meta.json'
            meta = json.loads(path.read_text())
            meta['simulator_provenance'] = {'calibration_sha256': provenance['calibration_sha256']}
            path.write_text(json.dumps(meta))
        run(self.cfg)
        audit = json.loads((Path(self.cfg.output) / 'audit.json').read_text())
        self.assertEqual(audit['simulator'], provenance)
        self.assertEqual(audit['val_simulator'], provenance)
        path = self.objects / self.train_rows[0]['object_id'] / 'meta.json'
        meta = json.loads(path.read_text())
        meta['simulator_provenance']['calibration_sha256'] = 'b' * 64
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, 'calibration hashes'):
            ObjectStore(self.cfg, self.train_rows, 'train')
        # All-missing provenance remains acceptable for real prompts.
        for row in self.train_rows:
            path = self.objects / row['object_id'] / 'meta.json'
            meta = json.loads(path.read_text())
            del meta['simulator_provenance']
            meta.pop('simulator', None)
            path.write_text(json.dumps(meta))
        store = ObjectStore(self.cfg, self.train_rows, 'train')
        self.assertEqual(store.simulator, {'version': None, 'calibration_sha256': None})

    def test_object_caches_are_independent_and_do_not_reread(self):
        first = ObjectStore(self.cfg, self.train_rows, 'train')
        second = ObjectStore(self.cfg, self.val_rows, 'val')
        oid = first.ids[0]
        value = first.object(oid)
        second.object(second.ids[0])
        second._cache.clear()
        with patch.object(first, '_array', side_effect=AssertionError('Unexpected reread')):
            self.assertIs(first.object(oid), value)
        self.assertIsNot(first._cache, second._cache)

    def test_fixed_budget_mixture_and_prediction_reload(self):
        real_cfg = replace(self.cfg, transforms=['identity', 'power_2'])
        run(real_cfg)
        mixed_cfg = replace(real_cfg, source='mixed', output=str(self.root / 'mixed'))
        run(mixed_cfg)
        real_audit = json.loads((Path(real_cfg.output) / 'audit.json').read_text())
        mixed_audit = json.loads((Path(mixed_cfg.output) / 'audit.json').read_text())
        self.assertEqual(real_audit['sample_schedule_sha256'], mixed_audit['sample_schedule_sha256'])
        self.assertEqual(mixed_audit['updates'], real_cfg.steps)
        self.assertEqual(mixed_audit['source_counts'], {'real': 2, 'sim': 2, 'legacy': 0})
        self.assertFalse(real_audit['test_arrays_read'])
        replay = self.root / 'replay'
        predict(Path(real_cfg.output) / 'checkpoint.pt', replay)
        for oid in [r['object_id'] for r in self.val_rows]:
            for change in real_cfg.transforms:
                filename = Path('val') / change / (oid + '.npy')
                a = np.load(Path(real_cfg.output) / filename)
                b = np.load(replay / filename)
                self.assertEqual(a.shape, (2, 96))
                self.assertEqual(a.dtype, np.float32)
                np.testing.assert_array_equal(a, b)
        with self.assertRaises(FileExistsError):
            run(real_cfg)

    def test_test_gates_and_threshold_gate_precede_loading(self):
        rows = [r for r in self.rows if r['split'] == 'test']
        with self.assertRaises(ValueError):
            ObjectStore(self.cfg, rows, 'test')
        with self.assertRaisesRegex(ValueError, 'test-reason'):
            predict('/missing.pt', self.root / 'test', split='test')
        store = ObjectStore(self.cfg, self.train_rows, 'train')
        with self.assertRaisesRegex(ValueError, 'seen val'):
            select_output_threshold(store, {}, [0.5])

    def test_test_run_is_logged_before_opening_any_test_object(self):
        run(self.cfg)
        with patch('srepair.eval.run_log.log_test_run') as log:
            def stop_before_objects(*args, **kwargs):
                log.assert_called_once()
                self.assertEqual(log.call_args.kwargs['extra']['output_threshold'],
                                 json.loads((Path(self.cfg.output) / 'results.json').read_text())['output_threshold'])
                raise RuntimeError('Stopped before any held-out file read')
            with patch('srepair.model.predict.ObjectStore', side_effect=stop_before_objects):
                with self.assertRaisesRegex(RuntimeError, 'held-out'):
                    predict(Path(self.cfg.output) / 'checkpoint.pt', self.root / 'never_test',
                            split='test', test_reason='Synthetic log-order test; no test arrays opened')

    def test_source_experiments_validate_on_real_prompts_only(self):
        for row in self.val_rows:
            (self.objects / row['object_id'] / 'sim_prompt_text.npy').unlink()
        store = ObjectStore(replace(self.cfg, source='sim'), self.val_rows, 'val')
        for oid in store.ids:
            self.assertEqual(set(store.object(oid)['prompts']), {'real'})

    def test_dataset_status_pending_and_prompt_version_gates(self):
        (self.root / 'status.json').write_text(json.dumps({'simulator': 'pending'}))
        with self.assertRaisesRegex(ValueError, 'pending'):
            ObjectStore(replace(self.cfg, source='sim'), self.train_rows, 'train')
        (self.root / 'status.json').unlink()
        path = self.objects / self.train_rows[0]['object_id'] / 'meta.json'
        meta = json.loads(path.read_text())
        meta['prompt_version'] = 'v1'
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, 'Prompt version'):
            ObjectStore(self.cfg, self.train_rows, 'train')

    def test_macro_average_is_not_target_weighted(self):
        records = []
        for oid, category, scores in [('a', 'chair', [0., 0., 0.]),
                                      ('b', 'chair', [1.]), ('c', 'table', [1.])]:
            records.extend(dict(object_id=oid, category=category, seen=True,
                                iou=s, precision=s, recall=s) for s in scores)
        self.assertEqual(summarize(records)['category_macro']['iou'], 0.75)

    def test_suite_counts_budgets_and_arms(self):
        for experiment, expected in [('E1', 24), ('E2', 24), ('E3', 24), ('cross', 16)]:
            plan = configurations(self.cfg, experiment)
            self.assertEqual(len(plan), expected)
            self.assertTrue(all(c.steps == self.cfg.steps and c.batch_size == self.cfg.batch_size
                                and c.optimizer == self.cfg.optimizer for c in plan.values()))
            self.assertEqual({c.protocol for c in plan.values()}, {'text', 'click'})
        e2 = configurations(self.cfg, 'E2', [0])
        self.assertEqual(e2['click/d_shuffled/seed0'].dino, 'shuffled')
        self.assertTrue(e2['text/c_parameter_matched/seed0'].parameter_matched)

    def test_binary_input_threshold_selection_averages_all_seeds(self):
        plan = configurations(self.cfg, 'E1', [0, 1], binary_thresholds=[0.3, 0.5])
        self.assertEqual(len(plan), 20)
        rows = []
        for name, cfg in plan.items():
            if cfg.representation == 'binary':
                rows.append({'run': name, 'status': 'complete', 'seed': cfg.seed,
                             'seen_val': {'iou': 0.7 if cfg.binary_threshold == 0.3 else 0.6}})
        self.assertEqual(select_binary_configs(rows)['text']['binary_threshold'], 0.3)
        rows[0]['status'] = 'missing'
        self.assertIn('pending', select_binary_configs(rows)['text']['status'])


class PointNetTests(unittest.TestCase):
    def test_forward_backward_and_point_permutation(self):
        torch.set_num_threads(1)
        torch.manual_seed(4)
        model = PointNet2RepairNet(73, (12, 4), (0.5, 1.), 8)
        x = torch.randn(2, 32, 73)
        result = model(x)
        self.assertEqual(tuple(result.shape), (2, 32))
        result.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        model.eval()
        order = torch.randperm(32)
        with torch.no_grad():
            torch.testing.assert_close(model(x[:, order]), model(x)[:, order], atol=2e-6, rtol=1e-5)

    def test_interpolation_preserves_constant_fields_and_tiny_cloud(self):
        torch.set_num_threads(1)
        xyz = torch.randn(1, 7, 3)
        result = interpolate(xyz, xyz[:, :2], torch.ones(1, 2, 4))
        torch.testing.assert_close(result, torch.ones(1, 7, 4))
        model = PointNet2RepairNet(9, (256, 64), (0.2, 0.4), 32)
        self.assertTrue(torch.isfinite(model(torch.randn(1, 2, 9))).all())


if __name__ == '__main__':
    unittest.main()
