"""Small synthetic path/integrity/source tests; no training or real data."""
import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

spec=importlib.util.spec_from_file_location('text_e7_audit',Path(__file__).parents[1]/'scripts/audit_c_text_e7.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

class TextE7Tests(unittest.TestCase):
    def test_paths(self):
        for p in ['/text_e7/x','text_e7/../x','text_e7\\x','text_e7//x','other/x']:
            with self.subTest(p=p),self.assertRaises(ValueError):a.member(p)

    def test_archive_integrity_and_alias(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);z=root/'source.zip';values={'README.txt':b'fixture'}
            values.update({f'configs/e7_{s}_seed{k}.json':b'{}' for s in a.SUBSETS for k in range(3)})
            name='runs/e7_p025/seed0/checkpoint.pt';values[name]=b'fake'
            values['FILES_SHA256.json']=json.dumps({name:hashlib.sha256(b'fake').hexdigest()}).encode()
            with zipfile.ZipFile(z,'w') as f:
                for n,v in values.items():f.writestr('text_e7/'+n,v)
            extracted,e=a.extract(z,root/'out');self.assertEqual(e['listed_files_verified'],1)
            self.assertEqual(a.verify_extraction(z,root/'out')[1]['archive_sha256'],a.sha(z))
            (extracted/name).write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError,'artifact changed'):a.verify_extraction(z,root/'out')

    def test_exact_original_implementation_revision(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'src/srepair/model/predict.py';p.parent.mkdir(parents=True);p.write_bytes(b'original')
            with patch.object(a.subprocess,'check_output',return_value=b'original') as call:
                self.assertEqual(a.code_hashes(root),{'predict.py':a.sha(p)})
                self.assertIn(a.COMMIT+':src/srepair/model/predict.py',call.call_args.args[0])
            with patch.object(a.subprocess,'check_output',return_value=b'old79'):
                with self.assertRaisesRegex(ValueError,'original source commit'):a.code_hashes(root)

if __name__=='__main__':unittest.main()
