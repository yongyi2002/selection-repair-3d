"""Relocation must retain audit claims and reject modified/escaping products."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('build_c_e6_replay_inventory', ROOT/'scripts/build_c_e6_replay_inventory.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class ReplayInventoryTest(unittest.TestCase):
    def test_only_folder_changes_in_original_template(self):
        template = {'roots': ['/unavailable/old/aws/root'], 'plans': [{'sha256': 'a'*64}],
                    'runs': [{'run_id': 'one', 'folder': '/unavailable/old/run',
                              'category_macro': {'iou': .42}, 'completion_evidence': {'checkpoint_sha256': 'b'*64},
                              'input_verification': {'checked_actual_files': True}}]}
        original = copy.deepcopy(template)
        actual = builder.relocate_only_folders(template, {'one': Path('/new/models/one')}, {'local_inputs_checked': False})
        self.assertEqual(template, original)
        self.assertEqual(actual['runs'][0]['folder'], '/new/models/one')
        actual['runs'][0]['folder'] = original['runs'][0]['folder']; actual.pop('relocation')
        self.assertEqual(actual, original)

    def test_member_hash_corruption_and_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root/'checkpoint.pt').write_bytes(b'not deserialized')
            manifest = {'algorithm': 'sha256', 'files': {'checkpoint.pt': {
                'bytes': (root/'checkpoint.pt').stat().st_size, 'sha256': builder.sha(root/'checkpoint.pt')}}}
            self.assertEqual(len(builder.verify_package_files(root, manifest)), 1)
            (root/'checkpoint.pt').write_bytes(b'changed weights')
            with self.assertRaisesRegex(ValueError, 'checksum/size'):
                builder.verify_package_files(root, manifest)
            manifest['files'] = {'../checkpoint.pt': {'bytes': 1, 'sha256': '0'*64}}
            with self.assertRaisesRegex(ValueError, 'Unsafe package'):
                builder.verify_package_files(root, manifest)


if __name__ == '__main__':
    unittest.main()
