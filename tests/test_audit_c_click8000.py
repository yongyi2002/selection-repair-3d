"""Synthetic checks for the independent handoff audit; no dataset access."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

spec=importlib.util.spec_from_file_location('click8000_audit',Path(__file__).parents[1]/'scripts/audit_c_click8000.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def archive(path, *, corrupt=False, extra=False):
    files={'README.txt':b'info','summarize.py':b'raise RuntimeError("never execute")'}
    files.update({f'configs/{arm}_seed{s}.json':b'{}' for arm in a.ARMS for s in range(3)})
    files['runs/main_dino/seed0/checkpoint.pt']=b'fake'
    checks={'runs/main_dino/seed0/checkpoint.pt':hashlib.sha256(b'wrong' if corrupt else b'fake').hexdigest()}
    files['FILES_SHA256.json']=json.dumps(checks).encode()
    if extra: files['runs/extra.npy']=b'unlisted'
    with zipfile.ZipFile(path,'w') as z:
        for k,v in files.items():z.writestr('click8000/'+k,v)


class AuditTest(unittest.TestCase):
    def test_path_guard(self):
        for name in ['../evil','/click8000/evil','click8000/../evil','click8000\\evil','click8000//evil']:
            with self.subTest(name=name),self.assertRaises(ValueError):a.safe_member(name)

    def test_archive_hash_and_fresh_destination(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);z=p/'data.zip';archive(z)
            root,ev=a.safe_extract(z,p/'extract')
            self.assertTrue((root/'summarize.py').is_file());self.assertFalse(ev['archive_code_executed'])
            self.assertEqual(ev['listed_files_verified'],1)
            with self.assertRaises(ValueError):a.safe_extract(z,p/'extract')

    def test_bad_archive_before_extract(self):
        for flag in ['corrupt','extra']:
            with self.subTest(flag=flag),tempfile.TemporaryDirectory() as d:
                p=Path(d);z=p/'data.zip';archive(z,**{flag:True})
                with self.assertRaises(ValueError):a.safe_extract(z,p/'extract')
                self.assertFalse((p/'extract').exists())

    def test_stratified_seed_average_and_no_mug(self):
        def record(oid,cat,v):return dict(object_id=oid,category=cat,target_id=0,metrics=dict(iou=v,precision=v,recall=v))
        data={arm:{str(s):[record('m','Mug',.2),record('c','Chair',.4)] for s in range(3)} for arm in a.ARMS}
        for s in range(3):data['main_dino'][str(s)]=[record('m','Mug',.9),record('c','Chair',.5+.1*s)]
        groups,pairs,cats,nomug=a.aggregate(data,20)
        self.assertEqual(groups['main_dino']['n_objects'],2);self.assertEqual(groups['main_dino']['n_seeds'],3)
        self.assertAlmostEqual(groups['main_dino']['mean']['iou'],.75)
        self.assertEqual(nomug['n_objects'],1);self.assertAlmostEqual(nomug['mean']['iou'],.2)
        self.assertAlmostEqual(pairs['main_dino__minus__no_dino']['mean']['iou'],.45)
        self.assertAlmostEqual(cats['Mug']['mean']['iou'],.7)
        del data['main_dino']['2']
        with self.assertRaises(ValueError):a.aggregate(data,20)

if __name__=='__main__':unittest.main()
