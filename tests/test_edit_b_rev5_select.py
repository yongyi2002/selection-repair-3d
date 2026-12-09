"""Revision-5 screening: complete candidates are re-aggregated and selected; incomplete batches never select."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r5_fixtures as fx  # noqa: E402
from r5_fixtures import CODE5, METRICS, NEW, full_config, population, rev4_runs, stage, write_run  # noqa: E402

GOOD = dict(METRICS)
BAD_LD = dict(METRICS, local_distortion=0.05)


class Screening(unittest.TestCase):
    def setUp(self):
        self.points = stage.R5_POINTS
        stage.R5_POINTS = fx.POINTS
        self.tmp = Path(tempfile.mkdtemp())
        self.runs = rev4_runs(self.tmp / 'rev4', population())
        self.r5 = self.tmp / 'r5'
        (self.r5 / 'configs').mkdir(parents=True)
        (self.r5 / 'r5_base.json').write_text(json.dumps({'revision4_runs': str(self.runs), 'base': fx.base_config()}))
        (self.r5 / 'regression.json').write_text(json.dumps({'passed': True, 'new_commit_full': NEW,
                                                             'new_code_sha256': CODE5}))
        self.settings = [(a, b) for a in stage.R5_ALPHAS for b in stage.R5_BETAS]
        for a, b in self.settings:
            self.candidate(a, b, GOOD)

    def tearDown(self):
        stage.R5_POINTS = self.points
        shutil.rmtree(self.tmp)

    def generated(self, a, b, seed=0, kind='screen'):
        name = f'B_{stage.r5_tag(a, b)}_seed{seed}'
        out = self.r5 / kind / name
        g = dict(fx.base_config(), network='B', lr=3e-4, seed=seed, steps=20000, snapshots=[], alpha=a, beta=b,
                 save_coordinates=True, output=str(out), soft_train='st', soft_val='sv')
        (self.r5 / 'configs' / f'{kind}_{name}.json').write_text(json.dumps(g))
        return g, out

    def candidate(self, a, b, metrics, seed=0, kind='screen', cfg_over=None, rows=None, **kw):
        g, out = self.generated(a, b, seed, kind)
        if out.exists():
            shutil.rmtree(out)
        cfg = dict(full_config('B', seed, 20000, str(out)), **{k: g[k] for k in ('alpha', 'beta', 'save_coordinates')})
        cfg.update(cfg_over or {})
        write_run(out, cfg, rows or population(seed, metrics), cfg.get('steps', 20000), NEW, CODE5,
                  coordinates=kw.pop('coordinates', True), **kw)
        return out

    def select(self):
        return stage.r5select(types.SimpleNamespace(runs=str(self.runs), r5=str(self.r5)))

    def selection(self):
        return json.loads((self.r5 / 'r5_selection.json').read_text())

    def confirm_configs(self):
        return sorted(p.name for p in (self.r5 / 'configs').glob('confirm_*'))

    def assertIncomplete(self, fragment):
        with self.assertRaises(SystemExit):
            self.select()
        sel = self.selection()
        self.assertEqual(sel['decision'], 'incomplete')
        self.assertIsNone(sel['selected'])
        self.assertTrue(any(fragment in p for p in sel['problems']), sel['problems'])
        self.assertEqual(self.confirm_configs(), [])

    def test_complete_candidates_are_selected_from_reaggregated_rows(self):
        self.candidate(0.5, 0.5, BAD_LD)
        self.select()
        sel = self.selection()
        self.assertEqual((sel['decision'], sel['selected']), ('continue', {'alpha': 0.5, 'beta': 2.0}))
        self.assertEqual(sel['means_source'], 're-aggregated from val_rows.json')
        self.assertEqual(self.confirm_configs(), ['confirm_B_a0.5_b2_seed1.json', 'confirm_B_a0.5_b2_seed2.json'])

    def test_no_eligible_candidate_stops(self):
        for a, b in self.settings:
            self.candidate(a, b, BAD_LD)
        self.select()
        self.assertEqual(self.selection()['decision'], 'stop')
        self.assertEqual(self.confirm_configs(), [])

    # C's counterexamples (b6bfa73, loss_selection_review/PROBES.json)
    def test_c_mean_only_candidates(self):
        for a, b in self.settings:
            out = self.r5 / 'screen' / f'B_{stage.r5_tag(a, b)}_seed0'
            shutil.rmtree(out / 'updates_20000')
        self.assertIncomplete('checkpoint or val_rows.json missing')

    def test_c_wrong_candidate_configuration(self):
        for a, b in self.settings:
            self.candidate(a, b, GOOD, cfg_over=dict(steps=1000, network='A', seed=7, alpha=99.0, beta=99.0,
                                                    save_coordinates=False), rows=population(7))
        self.assertIncomplete('expected 20000')

    # Further incomplete cases: one bad candidate stops the whole batch, never a smaller selection.
    def test_one_candidate_missing_coordinates(self):
        out = self.r5 / 'screen' / 'B_a2_b2_seed0'
        (out / 'updates_20000' / 'coordinates' / 'obj07.npz').unlink()
        self.assertIncomplete('coordinate files differ')

    def test_coordinate_metadata_out_of_order(self):
        f = self.r5 / 'screen' / 'B_a2_b0.5_seed0' / 'updates_20000' / 'coordinates' / 'obj03.npz'
        z = dict(np.load(f))
        z['repair_seeds'] = z['repair_seeds'][::-1].copy()
        np.savez(f, **z)
        self.assertIncomplete('coordinate metadata differ')

    def test_coordinates_not_float64(self):
        f = self.r5 / 'screen' / 'B_a0.5_b2_seed0' / 'updates_20000' / 'coordinates' / 'obj10.npz'
        z = dict(np.load(f))
        z['raw_positions'] = z['raw_positions'].astype(np.float32)
        np.savez(f, **z)
        self.assertIncomplete('raw_positions is not finite float64')

    def test_saved_means_differ_from_rows(self):
        self.candidate(0.5, 0.5, GOOD, mean=dict(GOOD, balanced_error=0.1))
        self.assertIncomplete('saved means differ from the re-aggregated rows')

    def test_one_candidate_with_incomplete_rows(self):
        self.candidate(2.0, 0.5, GOOD, rows=population(0, GOOD)[:-16])
        self.assertIncomplete('expected 22032 unique')

    def test_candidate_from_another_commit(self):
        self.candidate(0.5, 0.5, GOOD)
        res_file = self.r5 / 'screen' / 'B_a0.5_b0.5_seed0' / 'results.json'
        res = json.loads(res_file.read_text())
        res['audit']['commit'] = 'f' * 40
        res_file.write_text(json.dumps(res))
        self.assertIncomplete('expected ' + NEW)

    def test_missing_generated_config(self):
        (self.r5 / 'configs' / 'screen_B_a2_b2_seed0.json').unlink()
        self.assertIncomplete('generated screening config missing')

    def test_failed_regression_blocks_selection(self):
        (self.r5 / 'regression.json').write_text(json.dumps({'passed': False}))
        with self.assertRaises(SystemExit):
            self.select()
        self.assertFalse((self.r5 / 'r5_selection.json').exists())

    def test_summary_validates_confirmation_runs(self):
        self.candidate(0.5, 0.5, BAD_LD)
        self.select()
        for seed in (1, 2):
            self.candidate(0.5, 2.0, GOOD, seed=seed, kind='confirm')
        stage.r5summary(types.SimpleNamespace(runs=str(self.runs), r5=str(self.r5)))
        summary = json.loads((self.r5 / 'r5_seen_val_summary.json').read_text())
        self.assertTrue(summary['complete'])
        self.assertAlmostEqual(summary['mean']['balanced_error'], GOOD['balanced_error'], places=12)

    def test_summary_rejects_incomplete_confirmation(self):
        self.candidate(0.5, 0.5, BAD_LD)
        self.select()
        self.candidate(0.5, 2.0, GOOD, seed=1, kind='confirm')
        self.candidate(0.5, 2.0, GOOD, seed=2, kind='confirm', coordinates=False)
        with self.assertRaises(SystemExit):
            stage.r5summary(types.SimpleNamespace(runs=str(self.runs), r5=str(self.r5)))
        self.assertFalse(json.loads((self.r5 / 'r5_seen_val_summary.json').read_text())['complete'])


if __name__ == '__main__':
    unittest.main()
