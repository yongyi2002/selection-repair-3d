"""Single-object demo inference must reproduce batch predictions without reading ground truth."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import torch

from srepair.demo.single_object import FrozenRepairModel, check_against_batch, load_cached_object
from srepair.model.configuration import ExperimentConfig
from srepair.model.experiment import run

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('fake_object', REPO / 'tests/make_fake_object.py')
fake = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fake)


class SingleObjectTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.objects = self.root / 'objects'
        rows = []
        for i, split in enumerate(('train', 'train', 'val', 'val')):
            oid = f'{split}_{i}'
            folder = self.objects / oid
            fake.make(folder, seed=i, n=96)
            meta = json.loads((folder / 'meta.json').read_text())
            meta.update(split=split, prompt_version='v2', training_ready=True,
                        simulator='spatial-empirical-v2.1')
            (folder / 'meta.json').write_text(json.dumps(meta))
            rows.append({k: meta[k] for k in ('object_id', 'category', 'split', 'seen')})
        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps({'objects': rows}))
        self.cfg = ExperimentConfig(str(manifest), str(self.objects), str(self.root / 'run'),
                                    steps=2, batch_size=2, points=96, neighbors=8,
                                    threads=1, log_every=2, output_thresholds=[0.4, 0.5, 0.6])

    def tearDown(self):
        self.temp.cleanup()

    def train(self, name, **changes):
        cfg = replace(self.cfg, output=str(self.root / name), **changes)
        run(cfg)
        return Path(cfg.output)

    def test_matches_batch_predictions_bitwise(self):
        cases = {'text_small_dino': dict(protocol='text', dino='pca64'),
                 'click_pointnet2_dino': dict(protocol='click', backbone='pointnet2', dino='pca64'),
                 'click_small_shuffled': dict(protocol='click', dino='shuffled'),
                 'text_rank_no_dino': dict(protocol='text', representation='rank')}
        for name, changes in cases.items():
            with self.subTest(name):
                out = self.train(name, **changes)
                report = check_against_batch(out / 'checkpoint.pt', out, self.objects)
                self.assertEqual(report['objects'], 2)
                self.assertTrue(report['all_bitwise_equal'], report)
                self.assertEqual(report['max_abs_diff'], 0.0)

    def test_masks_use_frozen_threshold_and_ground_truth_is_not_read(self):
        out = self.train('click', protocol='click', dino='pca64')
        model = FrozenRepairModel(out / 'checkpoint.pt')
        saved = json.loads((out / 'results.json').read_text())['output_threshold']
        self.assertEqual(model.threshold, saved)
        folder = self.objects / 'val_2'
        for gt in folder.glob('gt_mask_*.npy'):
            gt.unlink()
        arrays, _ = load_cached_object(self.objects, 'val_2', 'click')
        result = model.predict(**arrays, object_id='val_2')
        np.testing.assert_array_equal(result['masks'], result['probabilities'] >= saved)
        self.assertEqual(set(result['seconds']), {'prepare', 'model'})

    def test_invalid_inputs_are_rejected(self):
        text = FrozenRepairModel(self.train('text', protocol='text', dino='pca64') / 'checkpoint.pt')
        click = FrozenRepairModel(self.train('click', protocol='click') / 'checkpoint.pt')
        t_arrays, _ = load_cached_object(self.objects, 'val_2', 'text')
        c_arrays, _ = load_cached_object(self.objects, 'val_2', 'click')
        c_arrays.pop('dino_feat', None)
        with self.assertRaisesRegex(ValueError, 'dino_feat: required'):
            text.predict(**{k: v for k, v in t_arrays.items() if k != 'dino_feat'})
        with self.assertRaisesRegex(ValueError, 'vis: the text protocol'):
            text.predict(**t_arrays, vis=np.ones_like(t_arrays['prompts']))
        with self.assertRaisesRegex(ValueError, 'vis: required'):
            click.predict(**{k: v for k, v in c_arrays.items() if k != 'vis'})
        outside = dict(c_arrays, prompts=c_arrays['prompts'].copy())
        hidden = ~c_arrays['vis'].astype(bool)
        self.assertTrue(hidden.any())
        outside['prompts'][hidden] = 0.5
        with self.assertRaisesRegex(ValueError, 'outside protocol visibility'):
            click.predict(**outside)
        with self.assertRaisesRegex(ValueError, r'values must lie in \[0, 1\]'):
            click.predict(**dict(c_arrays, prompts=c_arrays['prompts'] + 2))

    def test_only_val_split_objects_are_accepted(self):
        folder = self.objects / 'val_3'
        for name, split in (('held_out', 'test'), ('train_copy', 'train'), ('no_split', None)):
            with self.subTest(split=split):
                meta = json.loads((folder / 'meta.json').read_text())
                if split is None:
                    meta.pop('split')
                else:
                    meta['split'] = split
                copy = self.objects / name
                shutil.copytree(folder, copy)
                (copy / 'meta.json').write_text(json.dumps(meta))
                with self.assertRaisesRegex(ValueError, 'must come from the val split'):
                    load_cached_object(self.objects, name, 'text')
        arrays, meta = load_cached_object(self.objects, 'val_3', 'text')
        self.assertEqual(meta['split'], 'val')


if __name__ == '__main__':
    unittest.main()
