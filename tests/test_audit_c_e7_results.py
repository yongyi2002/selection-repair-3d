"""Synthetic E7 audit checks; no real run, model training or test data is used."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch


PATH = Path(__file__).resolve().parents[1] / 'scripts/audit_c_e7_results.py'
SPEC = importlib.util.spec_from_file_location('e7_audit', PATH)
MOD = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(MOD)


class E7AuditTests(unittest.TestCase):
    def test_nine_full_runs_cannot_be_replaced_by_benchmark_or_partial(self):
        ids = MOD.registered_ids()
        frozen = {'schema': 'synthetic', 'runs': []}
        runtime = {'schema': 'synthetic', 'runs': [
            {'stage': 'benchmark', 'name': 'benchmark_p100_seed0', 'config': {'steps': 100}}] + [
            {'stage': 'development', 'name': name} for name in ids]}
        status = {'status': 'complete', 'completed': ids, 'completed_count': 9,
                  'unfinished_runs': [], 'test_evaluated': False, 'same_instance': True}
        self.assertEqual(len(MOD.check_registry(runtime, status, frozen)), 9)
        bad = copy.deepcopy(runtime); bad['runs'][-1] = bad['runs'][0]
        with self.assertRaisesRegex(ValueError, 'nine full runs'):
            MOD.check_registry(bad, status, frozen)
        partial = dict(status, completed=ids[:-1], completed_count=8)
        with self.assertRaisesRegex(ValueError, 'all nine'):
            MOD.check_registry(runtime, partial, frozen)

    def test_original_cloud_paths_verified_not_rewritten(self):
        planned = {'manifest': 'data/bulk500.json', 'objects': 'data/objects',
                   'output': 'outputs/c_e7_aws/development/run', 'pca': 'data/pca/p025.npz',
                   'train_ids': {'file': 'data/splits/e7_subsets.json', 'key': 'p025'},
                   'steps': 4000, 'seed': 1}
        original = {k: '/opt/payload/' + v if isinstance(v,str) else copy.deepcopy(v) for k,v in planned.items()}
        original['train_ids']['file'] = '/opt/payload/data/splits/e7_subsets.json'
        before = copy.deepcopy(original)
        MOD.bind_config(original, planned)
        self.assertEqual(original, before)
        with self.assertRaisesRegex(ValueError, 'Training settings'):
            MOD.bind_config(dict(original, steps=100), planned)
        with self.assertRaisesRegex(ValueError, 'config path'):
            MOD.bind_config(dict(original, pca='/opt/payload/data/pca/p100.npz'), planned)

    def test_pca_is_bound_to_each_subset_not_forced_to_full_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            np.savez(root/'pca.npz', mean=np.zeros(384), components=np.zeros((64,384)))
            digest = MOD.sha(root/'pca.npz')
            cfg = {'seed':0}; ids = ['toy-train']; subset = {'train_ids':ids,'train_ids_sha256':'ids',
              'pca_sha256':digest,'feature_scale':10.8,'visible_train_points':20}
            plan = {'subsets':{'p025':subset},'manifest_sha256':'manifest'}
            pca = {**subset,'manifest_sha256':'manifest','source_pca_sha256':digest,
                   'centered':True,'whiten':False,'feature_scale_visible_train_points':20}
            MOD.write(root/'pca.json',pca)
            state = {'format_version':1,'config':cfg,'steps_completed':4000,'manifest_sha256':'manifest',
                     'train_ids_sha256':'ids','output_threshold':.4,'pca_sha256':digest,
                     'dino_feature_scale':10.8,'model':{'tiny':torch.zeros(1)}}
            torch.save(state,root/'checkpoint.pt')
            proof = MOD.checkpoint_state(root,cfg,{'pca':pca},{'output_threshold':.4},plan,'p025')
            self.assertEqual(proof['pca_sha256'],digest)
            bad = copy.deepcopy(plan); bad['subsets']['p025']['pca_sha256'] = 'wrong-full-PCA'
            with self.assertRaisesRegex(ValueError,'Checkpoint/provenance'):
                MOD.checkpoint_state(root,cfg,{'pca':pca},{'output_threshold':.4},bad,'p025')

    def test_seed_collapse_precedes_paired_category_bootstrap(self):
        def rows(a,b):
            return [{'object_id':o,'category':'Toy','target_id':0,
                     'metrics':dict.fromkeys(MOD.METRICS,v)} for o,v in [('a',a),('b',b)]]
        data={}
        for subset,offset in [('p025',0),('p050',.1),('p100',.2)]:
            data[subset] = {'0':rows(0+offset,.6+offset),'1':rows(.6+offset,0+offset),
                            '2':rows(.3+offset,.3+offset)}
        plan={'subsets':{s:{'train_ids':list(range(MOD.COUNTS[s]))} for s in MOD.SUBSETS}}
        groups,pairs,curve=MOD.aggregate_curve(data,plan,resamples=25)
        np.testing.assert_allclose(groups['p025']['ci']['iou'],[.3,.3])
        np.testing.assert_allclose(pairs[0]['paired_ci']['iou'],[.1,.1])
        self.assertEqual([r['train_objects'] for r in curve],[74,145,290])
        self.assertTrue(groups['p025']['bootstrap']['seeds_averaged_first'])
        del data['p050']['2']
        with self.assertRaisesRegex(ValueError,'three complete seeds'):
            MOD.aggregate_curve(data,plan,resamples=25)

    def test_hash_paths_cannot_open_unadmitted_or_escaping_objects(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve()
            self.assertEqual(MOD.checked_path(root,'train-id/points.npy',{'train-id'}),root/'train-id/points.npy')
            for relative in ['sealed-test/points.npy','train-id/../../points.npy','/absolute.npy']:
                with self.assertRaises(ValueError): MOD.checked_path(root,relative,{'train-id'})


if __name__=='__main__': unittest.main()
