"""Fold assignment and fold-config rules for the edit-learning cross-fit."""
import json
from pathlib import Path
import tempfile
import unittest

from srepair.edit.crossfit import FOLDS, assign_folds, build_split, fold_config
from srepair.model.configuration import ExperimentConfig
from srepair.model.data import training_rows

MANIFEST = Path(__file__).resolve().parents[2] / 'handoff_data/sim_v21_repro/bulk500.json'


def rows(counts):
    out = []
    for category, n in counts.items():
        out += [{'object_id': f'{category}_{i:03d}', 'category': category, 'split': 'train', 'seen': True}
                for i in range(n)]
    out.append({'object_id': 'val_000', 'category': 'Chair', 'split': 'val', 'seen': True})
    return out


class FoldRules(unittest.TestCase):
    def test_stratified_balanced_deterministic(self):
        r = rows({'Chair': 72, 'Lamp': 50, 'Mug': 30, 'Sofa': 36})
        a = assign_folds(r)
        self.assertEqual(a, assign_folds(list(reversed(r))))
        self.assertNotIn('val_000', a)
        sizes = [sum(1 for f in a.values() if f == k) for k in range(FOLDS)]
        self.assertLessEqual(max(sizes) - min(sizes), 1)
        for c in ('Chair', 'Lamp', 'Mug', 'Sofa'):
            per = [sum(1 for o, f in a.items() if f == k and o.startswith(c)) for k in range(FOLDS)]
            self.assertLessEqual(max(per) - min(per), 1, c)

    def test_unseen_train_rejected(self):
        with self.assertRaises(ValueError):
            assign_folds([{'object_id': 'x', 'category': 'Bed', 'split': 'train', 'seen': False}])

    @unittest.skipUnless(MANIFEST.exists(), 'local manifest not present')
    def test_real_split_hashes_load_in_trainer(self):
        split = build_split(MANIFEST)
        self.assertEqual(split['n_train_objects'], 290)
        heldout = [set(split['subsets'][f'fold{k}_heldout']) for k in range(FOLDS)]
        self.assertEqual(sum(map(len, heldout)), 290)
        self.assertEqual(len(set().union(*heldout)), 290)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'folds.json'
            path.write_text(json.dumps(split))
            manifest_rows = json.loads(MANIFEST.read_text())['objects']
            for k in range(FOLDS):
                cfg = ExperimentConfig(manifest=str(MANIFEST), objects='unused', output='unused',
                                       train_ids={'file': str(path), 'key': f'fold{k}_fit'})
                fit = {r['object_id'] for r in training_rows(cfg, manifest_rows)}
                self.assertEqual(fit, set().union(*heldout) - heldout[k])

    def test_fold_config_only_changes_allowed_keys(self):
        base = ExperimentConfig(manifest='m', objects='o', output='b', dino='pca64', pca='p.npz').to_dict()
        cfg = fold_config(base, 'folds.json', 2, 'runs/fold2')
        self.assertEqual(cfg.train_ids, {'file': 'folds.json', 'key': 'fold2_fit'})
        self.assertIsNone(cfg.pca)
        self.assertEqual(cfg.steps, base['steps'])


if __name__ == '__main__':
    unittest.main()
