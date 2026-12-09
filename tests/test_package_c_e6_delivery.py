"""Temporary synthetic archives only; never package real E6/B weights here."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
import zipfile


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


ROOT = Path(__file__).parents[1]
pack = module('package_c_e6_delivery', ROOT/'scripts/package_c_e6_delivery.py')
fixture_module = module('e6_delivery_fixture', ROOT/'tests/test_summarize_c_e6_runs.py')


class E6DeliveryPackageTest(unittest.TestCase):
    def test_partial_inventory_is_rejected_before_creating_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            summary=root/'summary.json'
            summary.write_text(json.dumps({'study_complete':False,'expected_full_runs':18,'completed_full_runs':13,'test_arrays_read':False}))
            with self.assertRaisesRegex(ValueError,'18/18'):
                pack.main(['--summary',str(summary),'--output',str(root/'must_not_exist.zip')])
            self.assertFalse((root/'must_not_exist.zip').exists())

    def test_allowlist_archive_manifest_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,folder=fixture_module.fixture(root/'job')
            summary=pack.inventory.summarize([root/'job'])
            row=next(r for r in summary['runs'] if r['status']=='complete_artifacts')
            # These are deliberately present beside valid products, but forbidden in delivery.
            for name in ('benchmark/checkpoint.pt','data/gt_mask_set.npy','B_weights.pt'):
                path=folder/name;path.parent.mkdir(exist_ok=True);path.write_bytes(b'must not be included')
            files,generated=pack.collect_run(row,'a'*64)
            generated['README.md']=b'SYNTHETIC ONE-RUN PACKAGING FIXTURE ONLY\n'
            delivery={'source_summary_sha256':'a'*64,'registered_full_runs':1,'prediction_arrays':55}
            output=root/'fixture.zip'
            checkpoint='E6_pointnet2/text/b_dino/seed0/checkpoint.pt'
            os.utime(files[checkpoint],(0,0))  # Real source tar products use epoch timestamps.
            before_mtime={name:path.stat().st_mtime_ns for name,path in files.items()}
            before={name:pack.sha(path) for name,path in files.items()}
            result=pack.write_archive(output,files,generated,delivery)
            self.assertEqual(result['full_runs'],1)
            self.assertEqual(result['prediction_arrays'],55)
            self.assertEqual(result['zip_sha256'],pack.sha(output))
            self.assertTrue(Path(str(output)+'.sha256').read_text().startswith(result['zip_sha256']+'  fixture.zip'))
            with zipfile.ZipFile(output) as archive:
                names=archive.namelist()
                self.assertEqual(set(names),set(files)|set(generated)|{'MANIFEST.json'})
                self.assertFalse(any('/benchmark/' in n or '/data/' in n or 'B_weights' in n for n in names))
                manifest=json.loads(archive.read('MANIFEST.json'))
                self.assertTrue(manifest['manifest_self_excluded'])
                self.assertEqual(set(manifest['files']),set(names)-{'MANIFEST.json'})
                for name in files:
                    self.assertEqual(manifest['files'][name]['sha256'],before[name])
                self.assertIn('E6_pointnet2/text/b_dino/seed0/pca.npz',names)
                self.assertIn('E6_pointnet2/text/b_dino/seed0/delivery_metadata.json',names)
                self.assertEqual(archive.getinfo(checkpoint).date_time[:3],(1980,1,1))
            old_sha=pack.sha(output)
            with self.assertRaisesRegex(ValueError,'overwrite'):
                pack.write_archive(output,files,generated,delivery)
            self.assertEqual(pack.sha(output),old_sha)
            self.assertEqual({name:pack.sha(path) for name,path in files.items()},before)
            self.assertEqual({name:path.stat().st_mtime_ns for name,path in files.items()},before_mtime)


if __name__=='__main__':
    unittest.main()
