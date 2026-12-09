"""Synthetic-only checks for the 30-run controls auditor."""
import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
import numpy as np

spec=importlib.util.spec_from_file_location('controls_audit',Path(__file__).parents[1]/'scripts/audit_c_controls.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def put(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))

def zip_fixture(path,extra=False):
    name='E1/text/rank/seed0/checkpoint.pt';data=b'fake'
    with zipfile.ZipFile(path,'w') as z:
        z.writestr(name,data);z.writestr(a.HASH_FILE,json.dumps({name:hashlib.sha256(data).hexdigest()}))
        if extra:z.writestr('E1/unlisted.npy',b'unlisted')


class ControlsTests(unittest.TestCase):
    def test_unsafe_paths(self):
        for n in ['../E1/file','/E1/file','E1/../file','E1\\file','E1//file','other/file']:
            with self.subTest(n=n),self.assertRaises(ValueError):a.safe_member(n)

    def test_archive_and_reuse_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);z=p/'controls.zip';zip_fixture(z);dest=p/'new'
            ev=a.extract(z,dest);self.assertEqual(ev['listed_files_verified'],1)
            self.assertEqual(a.verify_extraction(z,dest)['archive_sha256'],a.sha(z))
            with self.assertRaises(ValueError):a.extract(z,dest)
            (dest/'E1/text/rank/seed0/checkpoint.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'artifact changed'):a.verify_extraction(z,dest)

    def test_unlisted_artifacts_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);zip_fixture(p/'bad.zip',extra=True)
            with self.assertRaisesRegex(ValueError,'Unlisted'):a.extract(p/'bad.zip',p/'out')
            self.assertFalse((p/'out').exists())

    def test_receipt_cannot_rewrite_original_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);z=p/'controls.zip';zip_fixture(z);dest=p/'new';a.extract(z,dest)
            target='E1/text/rank/seed0/checkpoint.pt';(dest/target).write_bytes(b'changed')
            receipt=a.load(dest/'extraction_receipt.json');receipt['all_file_sha256'][target]=a.sha(dest/target)
            put(dest/'extraction_receipt.json',receipt)
            with self.assertRaisesRegex(ValueError,'disagrees with archive'):a.verify_extraction(z,dest)

    def test_every_checkpoint_transform_required(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);ev={'run_id':'r','conditions':['identity','power_2'],'output_threshold':.3,'checkpoint_sha256':'a'*64}
            gt={'objects':{'o':{'category':'Chair','targets':[{'name':'part'}]}}}
            root=p/'replay/r';put(root/'results.json',{'identity':{},'power_2':{}})
            for c in ev['conditions']:
                folder=root/'val'/c;folder.mkdir(parents=True);np.save(folder/'o.npy',np.zeros((1,2048),dtype=np.float32))
                put(folder/'config.json',{'transform':c,'output_threshold':.3,'checkpoint_sha256':'a'*64,
                     'config':{'transforms':ev['conditions']},'objects':{'o':{'category':'Chair','targets':[{'name':'part'}],
                       'seen':True,'shape':[1,2048],'sha256':a.sha(folder/'o.npy')}}})
            result=a.check_replay_conditions(p,p,ev,gt)
            self.assertEqual(result['arrays_per_condition'],{'identity':1,'power_2':1})
            self.assertEqual(result['old_new_probability_comparison_conditions'],['identity'])
            put(root/'results.json',{'identity':{}})
            with self.assertRaisesRegex(ValueError,'omitted'):a.check_replay_conditions(p,p,ev,gt)

if __name__=='__main__':unittest.main()
