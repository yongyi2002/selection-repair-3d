import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

path=Path(__file__).resolve().parents[1]/'scripts/merge_native_synthetic_batches.py'
spec=importlib.util.spec_from_file_location('merge_native_batches',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class NativeMergeTests(unittest.TestCase):
    def receipt(self,root,method,representation,conditions):
        manifest=root/'manifest.json'
        manifest.write_text('{"synthetic_test":true}\n')
        path=root/(method+'.json')
        row={'protocol':'text','method':method,'seed':'0','checkpoint':method+'/checkpoint.pt','source_root':method+'/exports',
             'expected_checkpoint_sha256':m.native.digest(method),
             'source_log_path':'log.jsonl'}
        document={'schema':'srepair_native_test_batch_v1','synthetic_test':True,
            'manifest':{'path':'manifest.json','sha256':m.native.file_sha256(manifest)},
            'protocols':{'text':{'objects':{'oid':{'shape':[1,2],'targets':[{}],'category':'Chair','seen':True}},
                'input_sha256':{'oid/points.npy':'a'*64},'methods':{method:{'seeds':['0'],'conditions':conditions,
                'representation':representation}},'comparisons':[]}},'runs':[row]}
        path.write_text(json.dumps(document));return path

    def test_genuine_raw_conditions_merge_and_paths_resolve(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=self.receipt(root,'augment','augment',['identity','power_2'])
            b=self.receipt(root,'raw','raw',['identity','power_2'])
            result=m.merge_receipts([a,b],{'text':[{'method':'augment','baseline':'raw'}]})
            self.assertEqual(len(result['runs']),2)
            self.assertEqual(result['protocols']['text']['comparisons'],[{'method':'augment','baseline':'raw'}])
            self.assertEqual(result['runs'][0]['checkpoint'],str((root/'augment/checkpoint.pt').resolve()))
            self.assertEqual(len(result['source_batch_receipts']),2)

    def test_checkpoint_alias_cannot_be_counted_twice(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=self.receipt(root,'augment','augment',['identity'])
            b=self.receipt(root,'raw','raw',['identity'])
            document=json.loads(b.read_text());document['runs'][0]['checkpoint']='augment/checkpoint.pt'
            b.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError,'Duplicate checkpoint path'):m.merge_receipts([a,b],{})
            document['runs'][0]['checkpoint']='raw/checkpoint.pt'
            document['runs'][0]['expected_checkpoint_sha256']=m.native.digest('augment')
            b.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError,'Duplicate checkpoint bytes'):m.merge_receipts([a,b],{})

    def test_identity_raw_substitution_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=self.receipt(root,'augment','augment',['identity','power_2'])
            b=self.receipt(root,'raw','raw',['identity'])
            with self.assertRaisesRegex(ValueError,'lacks a required matched condition'):
                m.merge_receipts([a,b],{'text':[{'method':'augment','baseline':'raw'}]})
            with self.assertRaisesRegex(ValueError,'multiple source receipts'):
                m.merge_receipts([a,a],{})

if __name__=='__main__':unittest.main()
