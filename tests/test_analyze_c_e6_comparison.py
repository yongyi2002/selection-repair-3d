"""Offline comparison checks using synthetic fixtures, never real E6 results."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


ROOT = Path(__file__).parents[1]
analysis = module('analyze_c_e6_comparison', ROOT/'scripts/analyze_c_e6_comparison.py')
fixture_module = module('e6_export_fixture', ROOT/'tests/test_summarize_c_e6_runs.py')


def synthetic_records():
    data = {p: {b: {a: {} for a in analysis.ARMS} for b in analysis.BACKBONES} for p in analysis.PROTOCOLS}
    for protocol in analysis.PROTOCOLS:
        for backbone in analysis.BACKBONES:
            for arm in analysis.ARMS:
                for seed in analysis.SEEDS:
                    offset = (.05 if backbone == 'pointnet2' else 0) + {'b_dino': .06, 'a_no_dino': .02, 'sim': 0}[arm] + (seed-1)*.01
                    rows = []
                    # Unequal category/object/target counts expose incorrect pooling.
                    for oid, category, value, targets in [('a', 'A', .2, 1), ('b', 'B', .4, 1), ('c', 'B', .4, 2), ('d', 'B', .4, 3)]:
                        rows.extend({'object_id': oid, 'category': category, 'target_id': i,
                                     'metrics': {k: value+offset for k in analysis.inventory.METRICS}} for i in range(targets))
                    data[protocol][backbone][arm][str(seed)] = rows
    return data


class E6ComparisonTest(unittest.TestCase):
    def test_incomplete_inventory_writes_no_formal_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'summary.json').write_text(json.dumps({'study_complete': False, 'completed_full_runs': 17, 'expected_full_runs': 18}))
            with self.assertRaisesRegex(ValueError, '18/18'):
                analysis.main(['--summary', str(root/'summary.json'), '--roots', str(root), '--b-reference', str(root/'missing'),
                               '--objects', str(root/'objects'), '--manifest', str(root/'manifest.json'),
                               '--json', str(root/'result.json'), '--markdown', str(root/'result.md')])
            self.assertFalse((root/'result.json').exists())
            self.assertFalse((root/'result.md').exists())

    def test_category_macro_seed_spread_and_all_14_paired_contrasts(self):
        data = synthetic_records()
        groups, contrasts = analysis.aggregate_comparisons(data, num_resamples=50)
        self.assertEqual(len(contrasts), 14)
        group = groups['text']['small']['sim']
        self.assertAlmostEqual(group['mean']['iou'], .3)  # Not .35 (object pooled).
        self.assertAlmostEqual(group['seed_std']['iou'], .01)
        self.assertEqual(group['n_objects'], 4)
        self.assertEqual(group['n_seeds'], 3)
        self.assertTrue(group['bootstrap']['seeds_averaged_first'])
        self.assertFalse(group['bootstrap']['seed_uncertainty_in_ci'])
        for row in contrasts:
            expected = .05 if row['contrast'].startswith('PointNet++') else (.04 if row['contrast'].startswith('Real DINO') else .02)
            self.assertAlmostEqual(row['statistics']['mean']['iou'], expected)
            np.testing.assert_allclose(row['statistics']['paired_ci']['iou'], [expected, expected], atol=1e-12)
            self.assertEqual(row['statistics']['n_objects'], 4)
            self.assertAlmostEqual(row['same_seed_delta_sd']['iou'], 0)
        del data['text']['small']['b_dino']['2']
        with self.assertRaisesRegex(ValueError, 'exactly seeds'):
            analysis.aggregate_comparisons(data, num_resamples=1)

    def test_realistic_55_object_export_hashes_and_object_means(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, folder = fixture_module.fixture(Path(tmp))
            metrics_path = folder/'val/identity/metrics.json'
            metrics = analysis.load(metrics_path)
            rows = [{'object_id': r['object_id'], 'category': r['category'], 'target_id': r['target_index'],
                     'metrics': {k: r[k] for k in analysis.inventory.METRICS}} for r in metrics['targets']]
            aggregate = analysis.aggregate_target_records(rows)
            saved = {k: aggregate[k] for k in ('n_objects', 'n_targets', 'category_macro')}
            saved['objects'] = {oid: {'category': r['category'], 'seen': True, 'n_targets': r['n_targets'], **r['metrics']}
                                for oid, r in aggregate['objects'].items()}
            saved['categories'] = {cat: {'n_objects': r['n_objects'], **r['metrics']} for cat, r in aggregate['categories'].items()}
            metrics['all'] = saved
            fixture_module.write(metrics_path, metrics)
            results = analysis.load(folder/'results.json'); results['evaluation']['identity']['all'] = saved
            fixture_module.write(folder/'results.json', results)
            rows, signature, evidence = analysis.read_run(folder, 'text', 'b_dino', 'pointnet2', 0)
            self.assertEqual(len(rows), 239); self.assertEqual(len(signature), 55)
            self.assertEqual(evidence['output_threshold'], .5)
            self.assertFalse(evidence['checkpoint_loaded'])
            # Compensating per-target edits preserve macro IoU but corrupt object means.
            tampered = copy.deepcopy(metrics)
            for row in tampered['targets']:
                if row['target_index'] == 0 and row['object_id'] in ('val000', 'val006'):
                    row['iou'] += .1 if row['object_id'] == 'val000' else -.1
            fixture_module.write(metrics_path, tampered)
            with self.assertRaisesRegex(ValueError, 'Object mean mismatch'):
                analysis.read_run(folder, 'text', 'b_dino', 'pointnet2', 0)
            fixture_module.write(metrics_path, metrics)
            np.save(folder/'val/identity/val000.npy', np.full((5, 2048), .7, np.float32))
            with self.assertRaisesRegex(ValueError, 'Prediction SHA mismatch'):
                analysis.read_run(folder, 'text', 'b_dino', 'pointnet2', 0)

    def test_independent_numpy_counts_handle_empty_and_exact_threshold(self):
        probabilities=np.array([[0,0,0,0], [0,0,.9,0], [.5,.2,.5,.1], [.9,0,0,0], [0,0,0,0]],np.float32)
        targets=np.array([[0,0,0,0], [1,1,0,0], [1,1,0,0], [0,0,0,0], [1,0,0,0]],bool)
        got=analysis.numpy_binary_metrics(probabilities,targets,.5)
        expected=np.array([[1,1,1], [0,0,0], [1/3,.5,.5], [0,0,0], [0,0,0]])
        np.testing.assert_allclose(got,expected,atol=1e-15)

    def test_gt_scan_verifies_all_thresholds_ties_and_saved_target_metrics(self):
        targets=[{'name':'first'},{'name':'second'}]
        probabilities={'object':np.full((2,4),.9,np.float32)}
        gt={'protocol':'text','manifest_sha256':'a'*64,'objects':{'object':{
            'category':'Chair','targets':targets,'mask':np.array([[1,1,0,0],[1,1,1,1]],bool),
            'filename':'gt_mask_set.npy','gt_sha256':'b'*64,'meta_sha256':'c'*64,'points_sha256':'d'*64}}}
        exported={'protocol':'text','output_threshold':.5,'objects':{'object':{'category':'Chair','targets':targets}}}
        audit={'manifest_sha256':'a'*64,'val_files_sha256':{'object/gt_mask_set.npy':'b'*64,'object/meta.json':'c'*64,'object/points.npy':'d'*64}}
        metrics={'targets':[{'object_id':'object','target_index':0,'iou':.5,'precision':.5,'recall':1},
                            {'object_id':'object','target_index':1,'iou':1,'precision':1,'recall':1}]}
        result={'output_threshold':.5,'threshold_selection':[{'threshold':t,'seen_val_category_macro_iou':.75} for t in (.1,.2,.3,.4,.5,.6,.7)]}
        records,check=analysis.verify_probability_gt(probabilities,gt,exported,metrics,result,audit)
        self.assertEqual(len(records),2);self.assertEqual(len(check['threshold_scan']),7)
        self.assertEqual(check['selected_threshold'],.5)
        self.assertEqual(check['max_absolute_target_metric_error'],0)
        self.assertEqual(check['max_absolute_threshold_iou_error'],0)
        changed=copy.deepcopy(result);changed['threshold_selection'][0]['seen_val_category_macro_iou']=.74
        with self.assertRaisesRegex(ValueError,'threshold scores'):
            analysis.verify_probability_gt(probabilities,gt,exported,metrics,changed,audit)
        with self.assertRaisesRegex(ValueError,'tie-rule'):
            analysis.verify_probability_gt(probabilities,gt,dict(exported,output_threshold=.3),metrics,dict(result,output_threshold=.3),audit)
        changed=copy.deepcopy(metrics);changed['targets'][0]['recall']=.8
        with self.assertRaisesRegex(ValueError,'target metrics'):
            analysis.verify_probability_gt(probabilities,gt,exported,changed,result,audit)


if __name__ == '__main__':
    unittest.main()
