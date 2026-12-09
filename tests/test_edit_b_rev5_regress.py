"""Revision-5 zero-weight regression gate: the formal run passes; C's counterexamples and other weakened runs fail."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r5_fixtures import CODE4, CODE5, NEW, PLAN, full_config, population, rev4_runs, stage, write_run  # noqa: E402


class Regression(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.rows = population()
        rev4_runs(self.tmp / 'rev4', self.rows)
        self.r5 = self.tmp / 'r5'
        self.r5.mkdir()
        (self.r5 / 'r5_base.json').write_text(json.dumps({'revision4_runs': str(self.tmp / 'rev4')}))
        for net in 'AB':
            self.write(net, 'old')
            self.write(net, 'new')

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def folder(self, net, side):
        return self.r5 / 'regress' / f'{side}_{net}'

    def write(self, net, side, cfg=None, steps=1000, **kw):
        f = self.folder(net, side)
        if f.exists():
            shutil.rmtree(f)
        cfg = cfg or full_config(net, 0, steps, str(f), revision5=side == 'new')
        commit, code = (stage.R5_REV4_COMMIT, CODE4) if side == 'old' else (NEW, CODE5)
        kw.setdefault('commit', commit)
        kw.setdefault('code', code)
        write_run(f, cfg, kw.pop('rows', self.rows), steps, **kw)

    def report(self, commit=NEW, source=(NEW, False, CODE5)):
        return stage.r5_regression_report(self.r5, commit, source=source)

    def assertRejected(self, fragment, **kw):
        r = self.report(**kw)
        self.assertFalse(r['passed'])
        self.assertTrue(any(fragment in p for p in r['problems']), r['problems'])

    def test_formal_run_passes(self):
        r = self.report()
        self.assertTrue(r['passed'], r['problems'])
        self.assertTrue(r['B']['state_dict_byte_identical'] and r['B']['val_rows_file_byte_identical'])
        self.assertEqual((r['B']['val_rows'], r['B']['val_objects'], r['B']['val_targets']), (22032, 55, 459))
        self.assertEqual((r['new_commit_full'], r['new_code_sha256']), (NEW, CODE5))

    # C's counterexamples (b6bfa73, regression_review/FALSE_ACCEPTANCE_RESULTS.json)
    def test_c_checkpoint_and_trace_declare_20_updates(self):
        for side in ('old', 'new'):
            cfg = full_config('A', 0, 1000, str(self.folder('A', side)), revision5=side == 'new')
            self.write('A', side, cfg=cfg, ckpt_updates=20, ckpt_config=dict(cfg, steps=20), trace_end=20)
        self.assertRejected('training trace ends at 20')
        self.assertRejected('checkpoint records 20 updates')

    def test_c_trace_incomplete_at_500(self):
        for side in ('old', 'new'):
            self.write('B', side, trace_end=500)
        self.assertRejected('training trace ends at 500')

    def test_c_native_hashes_not_bound(self):
        self.write('A', 'new', hash_override={'checkpoint_sha256': '0' * 64, 'val_rows_sha256': '1' * 64})
        self.assertRejected('results.json hashes differ')

    def test_c_new_source_hash_not_verified(self):
        self.write('A', 'new', code={'b_train.py': 'something else'})
        self.assertRejected('A/new: code hashes differ')

    def test_c_dtype_differs(self):
        self.write('A', 'new', weight=torch.tensor([0.5, -1.25], dtype=torch.float64))
        r = self.report()
        self.assertFalse(r['passed'])
        self.assertTrue(r['A']['state_dict_numeric_equal'])
        self.assertFalse(r['A']['state_dict_byte_identical'])

    def test_c_signed_zero(self):
        self.write('B', 'old', weight=torch.tensor([0.0], dtype=torch.float32))
        self.write('B', 'new', weight=torch.tensor([-0.0], dtype=torch.float32))
        r = self.report()
        self.assertFalse(r['passed'])
        self.assertTrue(r['B']['state_dict_numeric_equal'])
        self.assertFalse(r['B']['state_dict_byte_identical'])

    def test_c_shared_plan_not_revision_4(self):
        other = dict(PLAN, plan_sha256='q' * 64)
        for side in ('old', 'new'):
            self.write('B', side, plan=other)
        self.assertRejected('source plan differs from the revision-4 plan')

    # Further rejections
    def test_rejects_short_training(self):
        self.write('A', 'new', steps=20)
        self.assertRejected('config steps=20')

    def test_rejects_smoke_limits(self):
        self.write('B', 'old', cfg=full_config('B', 0, 1000, str(self.folder('B', 'old')), revision5=False, val_limit=2))
        self.assertRejected('config val_limit=2')

    def test_rejects_incomplete_coverage(self):
        self.write('B', 'new', rows=self.rows[:-16])
        self.assertRejected('expected 22032 unique')

    def test_rejects_duplicated_rows(self):
        self.write('A', 'old', rows=self.rows[:-1] + self.rows[:1])
        self.assertRejected('unique')

    def test_rejects_dirty_run(self):
        self.write('B', 'new')
        res = json.loads((self.folder('B', 'new') / 'results.json').read_text())
        res['audit']['working_tree_dirty'] = True
        (self.folder('B', 'new') / 'results.json').write_text(json.dumps(res))
        self.assertRejected('working tree was dirty')

    def test_rejects_checkout_not_at_announced_commit(self):
        self.assertRejected('not the clean announced commit', source=('f' * 40, False, CODE5))
        self.assertRejected('not the clean announced commit', source=(NEW, True, CODE5))

    def test_rejects_wrong_old_commit(self):
        self.write('A', 'old', commit='f' * 40)
        self.assertRejected('expected ' + stage.R5_REV4_COMMIT)

    def test_rejects_old_code_drift(self):
        self.write('A', 'old', code={'b_train.py': 'other'})
        self.assertRejected('A/old: code hashes differ')

    def test_rejects_short_commit_prefix(self):
        self.assertFalse(self.report(commit='0123')['passed'])

    def test_rejects_nonzero_weights(self):
        self.write('B', 'new', cfg=full_config('B', 0, 1000, str(self.folder('B', 'new')), alpha=0.5))
        self.assertRejected('config alpha=0.5')

    def test_rejects_old_config_with_new_fields(self):
        self.write('A', 'old', cfg=full_config('A', 0, 1000, str(self.folder('A', 'old')), revision5=True))
        self.assertRejected('not run with revision-4 code')

    def test_rejects_different_settings(self):
        self.write('B', 'new', cfg=full_config('B', 0, 1000, str(self.folder('B', 'new')), batch_size=8))
        self.assertRejected('configs differ')

    def test_rejects_unequal_weights_with_text(self):
        self.write('A', 'new', weight=torch.tensor([0.5, -1.0]))
        self.assertRejected('not byte identical')

    def test_rejects_missing_checkpoint(self):
        (self.folder('B', 'new') / 'updates_1000' / 'checkpoint.pt').unlink()
        self.assertRejected('checkpoint or val_rows.json missing')

    def test_command_exits_nonzero(self):
        self.write('A', 'new', trace_end=500)
        args = type('Args', (), {'r5': str(self.r5), 'new_commit': NEW})()
        original = stage.r5_current_source
        stage.r5_current_source = lambda repo: (NEW, False, CODE5)
        try:
            with self.assertRaises(SystemExit) as e:
                stage.r5regress(args)
        finally:
            stage.r5_current_source = original
        self.assertIn('FAILED', str(e.exception))
        self.assertFalse(json.loads((self.r5 / 'regression.json').read_text())['passed'])


if __name__ == '__main__':
    unittest.main()
