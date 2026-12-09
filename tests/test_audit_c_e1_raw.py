"""Synthetic integrity and fixed-threshold tests for the E1/raw handoff audit."""
import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import numpy as np

spec=importlib.util.spec_from_file_location('e1_raw_audit',Path(__file__).parents[1]/'scripts/audit_c_e1_raw.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

class E1RawTests(unittest.TestCase):
    def test_safe_paths(self):
        for p in ['/E1/a','E1/../a','E1\\a','E1//a','E2/a']:
            with self.subTest(p=p),self.assertRaises(ValueError):a.member(p)

    def test_archive_hash_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);z=root/'in.zip';name='E1/text/raw/seed0/checkpoint.pt';content=b'fake'
            with zipfile.ZipFile(z,'w') as f:
                f.writestr(name,content);f.writestr(a.HASH,json.dumps({name:hashlib.sha256(content).hexdigest()}))
            evidence=a.extract(z,root/'out');self.assertEqual(evidence['listed_files_verified'],1)
            self.assertEqual(a.verify_extraction(z,root/'out')['archive_sha256'],a.sha(z))
            (root/'out'/name).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'artifact changed'):a.verify_extraction(z,root/'out')

    def test_raw_validator_spec_restored_even_on_failure(self):
        original=a.controls.ARMS
        def inspect(*args):
            self.assertEqual(a.controls.ARMS['raw'],('E1','raw','none',False,11937))
            raise ValueError('fixture')
        with patch.object(a.controls,'audit_one',side_effect=inspect):
            with self.assertRaisesRegex(ValueError,'fixture'):a.audit_raw('placeholder')
        self.assertIs(a.controls.ARMS,original);self.assertNotIn('raw',a.controls.ARMS)

    def test_condition_cannot_refit_threshold(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            export={'format_version':1,'protocol':'text','split':'val','transform':'power_2','evaluation_source':'real',
                'output_threshold':.2,'checkpoint_sha256':'a'*64,'point_order':'points.npy',
                'row_order':'meta.json/set_targets','dtype':'float32'}
            (path/'config.json').write_text(json.dumps(export));(path/'metrics.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'binding mismatch'):
                a.frozen_gt(path,'power_2',{'protocol':'text'},.3,'a'*64,{})

if __name__=='__main__':unittest.main()
