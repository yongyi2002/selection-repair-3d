"""Fail-closed tests for the metadata-only test-preparation delivery."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/package_c_test_preparation.py'
SPEC = importlib.util.spec_from_file_location('package_c_test_preparation', SCRIPT)
pack = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pack)


def readiness():
    return dict(schema='srepair_synthetic_checkpoint_readiness_v1', checkpoint_count=93,
                condition_cells=285, all_available_registered_paths_verified=True,
                synthetic_only=True, production_registry_frozen=False, real_test_arrays_read=False,
                training_performed=False, new_inference_performed=False, input_batches=[{}, {}, {}],
                runs=[dict(id=str(i), original_checkpoint='/cp/' + str(i),
                           original_checkpoint_sha256=f'{i:064x}',
                           status='path_verified_and_synthetic_forward_complete',
                           condition_count=9 if i < 24 else 1) for i in range(93)])


class PackageReadinessTests(unittest.TestCase):
    def test_partial_counts_and_missing_candidate_are_rejected(self):
        value = readiness()
        self.assertEqual(len(pack.validate_readiness(value)), 93)
        for key, changed in [('checkpoint_count', 87), ('condition_cells', 284),
                             ('production_registry_frozen', True), ('real_test_arrays_read', True)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                pack.validate_readiness({**value, key: changed})
        with self.assertRaisesRegex(ValueError, 'Missing'):
            pack.validate_readiness({**value, 'runs': value['runs'][:-1]})

    def test_duplicate_checkpoint_alias_and_unfinished_are_rejected(self):
        for key in ('id', 'original_checkpoint', 'original_checkpoint_sha256'):
            value = readiness(); value['runs'][1][key] = value['runs'][0][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                pack.validate_readiness(value)
        value = readiness(); value['runs'][2]['status'] = 'pending'
        with self.assertRaises(ValueError):
            pack.validate_readiness(value)

    def test_incomplete_validation_audit_is_rejected(self):
        for kind, (schema, count, flag) in pack.AUDITS.items():
            value = dict(schema=schema, study_complete=True, expected_full_runs=count,
                         completed_full_runs=count, test_arrays_read=False,
                         final_test_arrays_read=False, training_repeated=False, runs=[])
            value[flag] = True
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, 'Missing'):
                pack.validate_audit(value, kind)
            value['study_complete'] = False
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                pack.validate_audit(value, kind)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'Current-main'):
                pack.package(root, root / 'readiness', root / 'delivery', [root / 'peer.md'])
            self.assertFalse((root / 'delivery').exists())
        for partial in ({}, {'schema': 'srepair_current_main_synthetic_v1', 'complete': True,
                             'learned_checkpoint_count': 6, 'aggregated_tasks': 8}):
            with self.assertRaisesRegex(ValueError, 'Current-main'):
                pack.validate_current_main(partial)

    def test_allowlist_rejects_arrays_pca_weights_and_signed_urls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for name in ('data.npy', 'pca.npz', 'pca.json', 'checkpoint.pt'):
                (root / name).write_bytes(b'{}')
                with self.subTest(name=name), self.assertRaises(ValueError):
                    pack.add({}, 'evidence', root, name)
            (root / 'bad.log').write_text('https://example.test/a?X-Amz-Signature=private')
            with self.assertRaisesRegex(ValueError, 'private cloud'):
                pack.add({}, 'evidence', root, 'bad.log')
            (root / 'audit.json').write_text('{"complete": true}')
            files = {}; pack.add(files, 'evidence', root, 'audit.json')
            self.assertEqual(list(files), ['evidence/audit.json'])


if __name__ == '__main__':
    unittest.main()
