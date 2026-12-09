"""Threshold selection matches B exactly and cannot read sealed test targets."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from srepair.eval.calibrate import calibrate, choose_threshold, score_threshold
from srepair.eval.predictions import write_prediction
from srepair.model.experiment import select_output_threshold


class CalibrationTests(unittest.TestCase):
    def test_exact_objective_matches_B_with_unequal_categories_and_empty_gt(self):
        data = {'a': {'category': 'A', 'targets': np.array([[1, 0, 0], [0, 1, 0]])},
                'b': {'category': 'A', 'targets': np.array([[1, 1, 0]])},
                'c': {'category': 'B', 'targets': np.array([[0, 0, 0]])}}
        probabilities = {'a': np.array([[.2, .1, .1], [.6, .4, .1]], dtype=np.float32),
                         'b': np.array([[.3, .3, .2]], dtype=np.float32),
                         'c': np.array([[.2, .1, .1]], dtype=np.float32)}
        store = SimpleNamespace(split='val', ids=sorted(data), config=SimpleNamespace(coverage_threshold=.1),
                                rows={k: {'category': v['category'], 'seen': True} for k, v in data.items()})
        store.object = lambda oid: {'targets': data[oid]['targets'], 'prompts': {'real': probabilities[oid]},
                                    'vis': np.ones_like(probabilities[oid], dtype=bool)}
        candidates = [.1, .2, .3, .4, .5, .6, .7]
        expected, table = select_output_threshold(store, probabilities, candidates)
        ours = [{'threshold': t, 'seen_val_category_macro_iou': score_threshold(data, probabilities, t)[0]['category_macro']['iou']}
                for t in candidates]
        self.assertEqual(ours, table)
        self.assertEqual(choose_threshold(ours), expected)
        summary, records = score_threshold(data, probabilities, .5)
        empty = next(r for r in records if r['object_id'] == 'c')
        self.assertEqual([empty[k] for k in ('iou', 'precision', 'recall')], [1., 1., 1.])

    def test_ties_prefer_point_five_then_lower_float_key(self):
        table = lambda ts: [{'threshold': t, 'seen_val_category_macro_iou': 1.} for t in ts]
        self.assertEqual(choose_threshold(table([.3, .5, .7])), .5)
        self.assertEqual(choose_threshold(table([.4, .6])), .4)

    def test_val_only_scan_keeps_all_candidates_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); objects = root / 'objects'; objects.mkdir()
            folder = objects / 'val'; folder.mkdir()
            meta = {'object_id': 'val', 'category': 'Chair', 'split': 'val', 'seen': True,
                    'training_ready': True, 'prompt_version': 'v2', 'set_targets': [{'name': 'back'}]}
            (folder / 'meta.json').write_text(json.dumps(meta))
            np.save(folder/'points.npy', np.array([[0,0,0],[0,1,0],[1,0,0]], dtype=np.float32))
            np.save(folder/'gt_mask_set.npy', np.array([[1,1,0]], dtype=np.uint8))
            np.save(folder/'feat_vis.npy', np.ones(3, dtype=np.uint8))
            p = np.array([[.2,.3,.1]],dtype=np.float32)
            np.save(folder/'raw_prompt_text_logit.npy',p)
            write_prediction(root/'pred/text',folder,'text',p)
            sealed=objects/'sealed';sealed.mkdir()
            (sealed/'meta.json').write_text(json.dumps(dict(meta,object_id='sealed',split='test')))
            (sealed/'gt_mask_set.npy').write_bytes(b'poison test array')
            choices=calibrate(objects,{'raw':root/'pred'},root/'out',protocols=('text',))
            self.assertEqual(choices['text']['raw']['threshold'],.2)
            self.assertEqual(len(choices['text']['raw']['candidates']),7)
            self.assertEqual(choices['text']['raw']['empty_gt_targets'],0)
            status=json.loads((root/'out/status.json').read_text())
            self.assertFalse(status['test_evaluated'])
            with self.assertRaises(FileExistsError):
                calibrate(objects,{'raw':root/'pred'},root/'out',protocols=('text',))
            with self.assertRaises(ValueError):
                calibrate(objects,{'raw':root/'pred'},root/'bad',protocols=('test',))

    def test_reference_candidate_mismatch_fails_before_data_or_output(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); ref=root/'reference.json'
            ref.write_text(json.dumps({'output_thresholds':[.3,.5,.7]}))
            with self.assertRaisesRegex(ValueError,'Candidate set differs'):
                calibrate(root/'absent',{'x':root/'absent'},root/'out',reference_configs=[ref])
            self.assertFalse((root/'out').exists())


if __name__ == '__main__':
    unittest.main()
