"""Offline selection preparation: synthetic bytes only; no AWS or training."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location('prepare_c_e6_continuation',
    Path(__file__).parents[1] / 'scripts/prepare_c_e6_continuation.py')
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class ContinuationPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.plan_path = self.root / 'export/outputs/c_e6_aws/plan.json'
        self.summary_path = self.root / 'summary.json'
        self.ids = prep.driver_module().registered_run_ids()
        self.val_ids = [f'val{i:03}' for i in range(55)]
        configs = {}
        for name in self.ids:
            p, arm, _, seed = name.split('__')
            configs[name] = dict(protocol=p, seed=int(seed[4:]), backbone='pointnet2', steps=4000,
                                 source='sim' if arm == 'sim' else 'real',
                                 dino='pca64' if arm == 'b_dino' else 'none')
        self.plan = {'mode': 'b_main_pca64', 'test_evaluated': False, 'val_ids': self.val_ids,
            'runs': [{'stage': 'benchmark', 'name': self.ids[0], 'config': {'steps': 100}}] +
                    [{'stage': 'development', 'name': n, 'config': configs[n]} for n in self.ids]}
        write(self.plan_path, self.plan)
        write(self.plan_path.parent / 'status.json', {'status': 'budget_blocked'})
        rows = []
        for i, name in enumerate(self.ids):
            if i >= 2:
                rows.append({'run_id': name, 'status': 'missing_or_incomplete',
                             'candidates': [{'status': 'not_present', 'errors': ['directory absent']}]})
                continue
            folder = self.plan_path.parent / 'development' / name
            write(folder / 'config.json', configs[name])
            write(folder / 'audit.json', {'updates': 4000})
            write(folder / 'results.json', {'status': 'complete'})
            (folder / 'checkpoint.pt').write_bytes(b'synthetic checkpoint; never loaded')
            pred = folder / 'val/identity'; pred.mkdir(parents=True)
            for oid in self.val_ids:
                (pred / (oid + '.npy')).write_bytes(b'synthetic prediction bytes ' + oid.encode())
            evidence = {'status': 'complete', 'updates': 4000,
                **{key: prep.sha(folder / filename) for key, filename in
                   (('audit_sha256', 'audit.json'), ('results_sha256', 'results.json'), ('checkpoint_sha256', 'checkpoint.pt'))}}
            rows.append({'run_id': name, 'status': 'complete_artifacts', 'errors': [], 'prediction_arrays': 55,
                'updates': 4000, 'test_arrays_read': False, 'reported_metric_aggregation_verified': True,
                'input_verification': {'checked_actual_files': True, 'point_order_checked_against_source': True},
                'b_reference_comparison': {'checked': True, 'audit_fields_match': True},
                'completion_evidence': evidence,
                'prediction_sha256': {oid: prep.sha(pred / (oid + '.npy')) for oid in self.val_ids}})
        self.summary = {'expected_full_runs': 18, 'completed_full_runs': 2, 'test_arrays_read': False,
                        'plans': [{'path': '/another/extraction/plan.json', 'sha256': prep.sha(self.plan_path)}],
                        'runs': list(reversed(rows))}
        write(self.summary_path, self.summary)

    def tearDown(self):
        self.temp.cleanup()

    def prepare(self):
        return prep.prepare(self.summary_path, self.plan_path, 'a' * 32)

    def test_budget_blocked_and_not_present_are_valid_and_order_is_original(self):
        selection, ledger = self.prepare()
        self.assertEqual(selection['completed_run_ids'], self.ids[:2])
        self.assertEqual(selection['run_ids'], self.ids[2:])
        self.assertEqual(set(selection['completion_audits']), set(self.ids[:2]))
        self.assertEqual(ledger['next_job_budget_usd'], '3.49')
        self.assertEqual(ledger['remaining_budget_usd_exact'], '3.496095890410959')
        self.assertEqual(ledger['source_runner_status'], 'budget_blocked')
        self.assertFalse(ledger['aws_operations_performed'])

    def test_invalid_or_conflicting_candidates_are_not_treated_as_missing(self):
        for status in ('incomplete_or_invalid', 'conflicting_complete_artifacts'):
            summary = copy.deepcopy(self.summary)
            summary['runs'][0]['candidates'][0]['status'] = status
            write(self.summary_path, summary)
            with self.assertRaisesRegex(ValueError, 'candidate requires review'):
                self.prepare()
        summary = copy.deepcopy(self.summary)
        summary['runs'][0]['status'] = 'conflicting_complete_artifacts'
        summary['runs'][0]['candidates'] = []
        write(self.summary_path, summary)
        with self.assertRaises(ValueError):
            self.prepare()

    def test_wrong_plan_or_running_snapshot_is_rejected(self):
        summary = copy.deepcopy(self.summary); summary['plans'][0]['sha256'] = '0'*64
        write(self.summary_path, summary)
        with self.assertRaisesRegex(ValueError, 'plan hashes'):
            self.prepare()
        write(self.summary_path, self.summary)
        write(self.plan_path.parent / 'status.json', {'status': 'running'})
        with self.assertRaisesRegex(ValueError, 'terminal status'):
            self.prepare()

    def test_changed_checkpoint_prediction_or_config_is_rejected(self):
        folder = self.plan_path.parent / 'development' / self.ids[0]
        for path in (folder/'checkpoint.pt', folder/'val/identity'/f'{self.val_ids[0]}.npy', folder/'config.json'):
            old = path.read_bytes()
            path.write_text('{}')
            with self.assertRaises(ValueError):
                self.prepare()
            path.write_bytes(old)

    def test_missing_strict_checks_or_4000_evidence_is_rejected(self):
        for field, value in (('input_verification', {'checked_actual_files': False}),
                             ('completion_evidence', {'status': 'complete', 'updates': 100})):
            summary = copy.deepcopy(self.summary)
            row = next(r for r in summary['runs'] if r['run_id'] == self.ids[0])
            row[field] = value
            write(self.summary_path, summary)
            with self.assertRaises(ValueError):
                self.prepare()

    def test_changed_count_duplicate_row_and_unexecuted_directory_are_rejected(self):
        for change in ('count', 'duplicate', 'directory'):
            summary = copy.deepcopy(self.summary)
            if change == 'count':
                summary['completed_full_runs'] = 3
            elif change == 'duplicate':
                summary['runs'][0] = summary['runs'][1]
            else:
                (self.plan_path.parent/'development'/self.ids[-1]).mkdir(parents=True)
            write(self.summary_path, summary)
            with self.assertRaises(ValueError):
                self.prepare()

    def test_budget_rejects_nonfinite_negative_and_over_cap(self):
        for prior, cap in (('NaN', '5'), ('-1', '5'), ('6', '5'), ('1', 'Infinity'), ('0', '0')):
            with self.assertRaises(ValueError):
                prep.cost_ledger(prior, cap)
        self.assertEqual(prep.cost_ledger('4.999', '5')['next_job_budget_usd'], '0.00')

    def test_cli_writes_offline_selection_ledger_and_refuses_overwrite(self):
        output = self.root / 'prepared/selection.json'
        argv = ['--summary', str(self.summary_path), '--source-plan', str(self.plan_path),
                '--source-job-id', 'a'*32, '--output', str(output)]
        prep.main(argv)
        self.assertEqual(prep.load(output)['run_ids'], self.ids[2:])
        self.assertEqual(prep.load(output.with_suffix('.budget.json'))['next_job_budget_usd'], '3.49')
        with self.assertRaises(FileExistsError):
            prep.main(argv)


if __name__ == '__main__':
    unittest.main()
