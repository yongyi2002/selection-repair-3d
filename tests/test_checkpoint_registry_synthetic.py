import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/run_checkpoint_registry_synthetic.py'
spec=importlib.util.spec_from_file_location('registry_rehearsal',SCRIPT)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class RegistryRehearsalTests(unittest.TestCase):
    def fixture(self,root):
        model=root/'src/srepair/model';model.mkdir(parents=True)
        (model/'predict.py').write_text('# frozen fake source\n')
        cfg={'seed':0,'protocol':'text','steps':4000,'transforms':['identity','power_2'],
             'threads':4,'output_thresholds':[.1,.2,.3],'dino':'none','representation':'binary'}
        cp=root/'checkpoint.pt'
        torch.save({'format_version':1,'config':cfg,'steps_completed':4000,'manifest_sha256':'a'*64,
                    'model':{'w':torch.tensor([1.,2.])},'output_threshold':.2},cp)
        audit={'manifest_sha256':'a'*64,'updates':4000,'test_arrays_read':False,
               'model_code_sha256':{'predict.py':m.sha(model/'predict.py')}}
        m.write(root/'audit.json',audit)
        return {'id':'r0','method':'binary','protocol':'text','seed':'0','checkpoint':str(cp),
                'expected_original_sha256':m.sha(cp),'expected_updates':4000,'expected_config_sha256':m.native.digest(cfg),
                'expected_transforms':cfg['transforms'],'implementation_root':str(root),
                'training_audit':str(root/'audit.json'),'training_audit_sha256':m.sha(root/'audit.json')}

    def test_derivative_keeps_full_transform_config_and_tensors(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);item=self.fixture(root)
            row=m.inspect_item(item,'a'*64)
            proof=m.base.derive_checkpoint(item['checkpoint'],root/'copy/checkpoint.pt','b'*64)
            state=torch.load(root/'copy/checkpoint.pt',weights_only=True)
            self.assertEqual(state['config']['transforms'],['identity','power_2'])
            self.assertTrue(proof['model_tensors_equal'])
            self.assertEqual(row['threshold'],.2)
            self.assertEqual(m.sha(item['checkpoint']),item['expected_original_sha256'])
            self.assertEqual(set(proof['changed_fields']),{'manifest_sha256'})

    def test_seed_source_or_condition_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);item=self.fixture(root)
            for field,value in [('seed','1'),('expected_transforms',['identity']),('expected_original_sha256','c'*64)]:
                changed=copy.deepcopy(item);changed[field]=value
                with self.assertRaises(ValueError):m.inspect_item(changed,'a'*64)
            (root/'src/srepair/model/predict.py').write_text('# changed\n')
            with self.assertRaisesRegex(ValueError,'source differs'):m.inspect_item(item,'a'*64)

    def test_preflight_inspects_all_paths_and_records_failure(self):
        items=[{'id':f'r{i}','method':'m','protocol':'text','seed':str(i),'checkpoint':f'/fake/{i}'} for i in range(3)]
        registry={'schema':'srepair_checkpoint_rehearsal_v1','source_manifest_sha256':'a'*64,'runs':items}
        calls=[]
        def inspect(item,sha):
            calls.append(item['id'])
            if item['id']=='r1':raise ValueError('missing checkpoint')
            return {'id':item['id'],'status':'ready'}
        with patch.object(m,'inspect_item',side_effect=inspect):rows=m.preflight(registry,'a'*64)
        self.assertEqual(calls,['r0','r1','r2'])
        self.assertEqual([r['status'] for r in rows],['ready','blocked','ready'])

    def test_production_log_guard(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'production.jsonl'
            m.assert_unchanged({}, {str(p):None})
            p.write_text('{}\n')
            with self.assertRaisesRegex(ValueError,'Production test log changed'):m.assert_unchanged({}, {str(p):None})

if __name__=='__main__':unittest.main()
