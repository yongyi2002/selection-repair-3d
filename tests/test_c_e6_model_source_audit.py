"""Source-audit negative cases; synthetic files and mocked read-only Git only."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location('audit_c_e6_model_source',
    Path(__file__).parents[1] / 'scripts/audit_c_e6_model_source.py')
source = importlib.util.module_from_spec(spec); spec.loader.exec_module(source)


class ModelSourceAuditTest(unittest.TestCase):
    def test_complete_36_run_coverage_and_changed_audit_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = {'pointnet2.py': 'a'*64}; rows = []
            for p in ('text', 'click'):
                for b in ('small', 'pointnet2'):
                    for a in ('b_dino', 'a_no_dino', 'sim'):
                        for seed in range(3):
                            folder = Path(tmp) / f'{p}_{b}_{a}_{seed}'; folder.mkdir()
                            (folder/'audit.json').write_text(json.dumps({'updates': 4000, 'test_arrays_read': False, 'model_code_sha256': code}))
                            config = dict(protocol=p, backbone=b, seed=seed, steps=4000,
                                          source='sim' if a == 'sim' else 'real', dino='pca64' if a == 'b_dino' else 'none')
                            (folder/'config.json').write_text(json.dumps(config))
                            rows.append(dict(protocol=p, backbone=b, arm=a, seed=seed, folder=str(folder), updates=4000,
                                             file_sha256={f: source.sha(folder/f) for f in ('audit.json', 'config.json')}))
            comparison = dict(status='complete_development_comparison', e6_completed_full_runs=18,
                              b_reference_runs=18, test_evaluated=False, runs=rows)
            self.assertEqual(len(source.audit_runs(comparison, code)), 36)
            bad = copy.deepcopy(comparison); bad['runs'][-1] = bad['runs'][0]
            with self.assertRaisesRegex(ValueError, 'coverage'):
                source.audit_runs(bad, code)
            bad = copy.deepcopy(comparison); bad['runs'][-1]['folder'] = bad['runs'][0]['folder']
            with self.assertRaisesRegex(ValueError, 'distinct'):
                source.audit_runs(bad, code)
            path = Path(rows[0]['folder'])/'audit.json'; path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Audit changed'):
                source.audit_runs(comparison, code)

    def test_hash_dictionaries_reject_missing_added_and_changed_files(self):
        expected = {'pointnet2.py': 'a'*64, 'train.py': 'b'*64}
        for actual in ({'pointnet2.py': 'a'*64}, {**expected, 'extra.py': 'c'*64}, {**expected, 'train.py': 'c'*64}):
            with self.assertRaises(ValueError):
                source.same_mapping(expected, actual, 'run')

    def test_non_python_worktree_and_untracked_changes_are_not_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp); folder = repo/source.MODEL; folder.mkdir(parents=True)
            path = folder/'README.md'; path.write_text('original')
            name = path.relative_to(repo).as_posix()
            expected = {name: {'sha256': source.sha(path), 'git_mode': '100644', 'git_blob': 'a'*40}}
            index = SimpleNamespace(stdout=f'100644 {"a"*40} 0\t{name}\0'.encode())
            with patch.object(source, 'git', return_value=index):
                self.assertTrue(source.audit_worktree(repo, expected)['index_matches'])
                path.write_text('changed')
                with self.assertRaisesRegex(ValueError, 'modified'):
                    source.audit_worktree(repo, expected)
                path.write_text('original'); (folder/'unexpected.json').write_text('{}')
                with self.assertRaisesRegex(ValueError, 'added'):
                    source.audit_worktree(repo, expected)

    def test_existing_output_is_never_replaced(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(source, 'audit') as audit:
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                source.main(['--publication', tmp, '--comparison', 'unused', '--output', tmp])
            audit.assert_not_called()

    def test_runtime_cache_is_explicitly_recorded_without_hiding_source_additions(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp); folder = repo/source.MODEL; folder.mkdir(parents=True)
            path = folder/'pointnet2.py'; path.write_text('original')
            name = path.relative_to(repo).as_posix()
            expected = {name: {'sha256': source.sha(path), 'git_mode': '100644', 'git_blob': 'a'*40}}
            index = SimpleNamespace(stdout=f'100644 {"a"*40} 0\t{name}\0'.encode())
            cache = folder/'__pycache__'; cache.mkdir()
            (cache/'pointnet2.cpython-312.pyc').write_bytes(b'synthetic cache; never loaded')
            with patch.object(source, 'git', return_value=index):
                result = source.audit_worktree(repo, expected)
                self.assertEqual(result['runtime_bytecode_cache_count'], 1)
                self.assertEqual(result['files'], 1); self.assertEqual(result['physical_file_count'], 2)
                (cache/'unknown.cpython-312.pyc').write_bytes(b'unexpected module')
                with self.assertRaisesRegex(ValueError, 'added'):
                    source.audit_worktree(repo, expected)


if __name__ == '__main__':
    unittest.main()
