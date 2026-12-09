import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('synthetic_test_rehearsal', ROOT/'scripts/run_synthetic_test_rehearsal.py')
driver = importlib.util.module_from_spec(spec); spec.loader.exec_module(driver)


class SyntheticRehearsalTest(unittest.TestCase):
    def test_selection_never_falls_back_to_real_test_and_copies_only_val(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); objects = root/'source'; objects.mkdir()
            rows = []
            for oid, category, split, seen in [('v1', 'A', 'val', True), ('v2', 'B', 'val', True), ('sealed', 'C', 'test', False)]:
                row = dict(object_id=oid, category=category, split=split, seen=seen)
                rows.append(row); folder = objects/oid; folder.mkdir()
                driver.write(folder/'meta.json', row)
                if split == 'val':
                    for name in driver.ARRAYS: (folder/name).write_bytes(b'copy bytes only; no array parsing here')
                else: (folder/'DO_NOT_READ').write_bytes(b'sealed sentinel')
            manifest = root/'manifest.json'; driver.write(manifest, {'objects': rows})
            new_manifest, selected, hashes, changes = driver.prepare_data(objects, manifest, root/'synthetic')
            self.assertEqual({r['object_id'] for r in selected}, {'v1', 'v2'})
            self.assertEqual({r['seen'] for r in selected}, {False, True})
            self.assertTrue(all(r['split'] == 'test' for r in selected))
            self.assertFalse(any('/sealed/' in p for p in hashes))
            self.assertEqual(driver.load(objects/'v2/meta.json')['split'], 'val')
            self.assertTrue(all(c['array_bytes_unchanged'] for c in changes))
            with self.assertRaisesRegex(ValueError, 'two distinct seen-validation'):
                driver.choose_validation_objects({'objects': [rows[0], rows[2]]})

    def test_synthetic_checkpoint_changes_only_manifest_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source = root/'checkpoint.pt'
            original = {'format_version': 1, 'config': {'dino': 'none', 'manifest': '/original/manifest.json'},
                        'manifest_sha256': 'a'*64, 'model': {'weight': torch.tensor([[1., 2.]])},
                        'output_threshold': .3, 'steps_completed': 4000}
            torch.save(original, source); old_sha = driver.sha(source)
            proof = driver.derive_checkpoint(source, root/'synthetic/checkpoint.pt', 'b'*64)
            changed = torch.load(root/'synthetic/checkpoint.pt', weights_only=True)
            self.assertEqual(proof['changed_fields'], {'manifest_sha256': {'source': 'a'*64, 'synthetic': 'b'*64}})
            self.assertTrue(proof['model_tensors_equal'])
            self.assertEqual(changed['config'], original['config'])
            self.assertEqual(changed['output_threshold'], .3)
            self.assertEqual(driver.sha(source), old_sha)
            torch.testing.assert_close(changed['model']['weight'], original['model']['weight'], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
