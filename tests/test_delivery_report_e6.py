"""Synthetic report fixtures only; no actual E6 report or training is produced."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from srepair.eval import delivery_report as report


def fixture():
    value = {'status': 'complete_development_comparison', 'e6_completed_full_runs': 18,
             'b_reference_runs': 18, 'formal_groups': 12, 'prespecified_contrasts': 14,
             'n_independent_objects': 55, 'seeds_per_group': 3, 'test_evaluated': False,
             'bootstrap': {'num_resamples': 5000, 'alpha': .05, 'seeds_averaged_first': True,
                           'seed_uncertainty_in_ci': False},
             'provenance': {'input_files_verified_in_supplied_audit': True,
                            'metrics_recomputed_from_gt': True, 'threshold_grids_independently_recomputed': 36,
                            'independent_inference_performed': False},
             'groups': {}, 'comparisons': [], 'runs': []}
    for protocol in report.PROTOCOLS:
        groups = value['groups'][protocol] = {}
        for backbone in report.E6_BACKBONES:
            groups[backbone] = {}
            for arm in report.E6_ARMS:
                mean = .30 + (.05 if backbone == 'pointnet2' else 0) + {'b_dino': .06, 'a_no_dino': .02, 'sim': 0}[arm]
                groups[backbone][arm] = {'n_seeds': 3, 'n_objects': 55, 'mean': {'iou': mean},
                    'ci': {'iou': [mean-.02, mean+.02]}, 'seed_std': {'iou': .01},
                    'seed_scores': {str(s): {'iou': mean + (s-1)*.01} for s in range(3)}}
                params = (15009 if arm == 'b_dino' else 11937) if backbone == 'small' else (178689 if arm == 'b_dino' else 172545)
                for seed in range(3):
                    value['runs'].append({'protocol': protocol, 'backbone': backbone, 'arm': arm,
                                          'seed': seed, 'updates': 4000, 'parameters': params, 'device': 'cpu'})
        pairs = [(('pointnet2', a), ('small', a)) for a in report.E6_ARMS]
        pairs += [((b, a), (b, c)) for b in report.E6_BACKBONES for a, c in [('b_dino', 'a_no_dino'), ('a_no_dino', 'sim')]]
        for (mb, ma), (bb, ba) in pairs:
            delta = groups[mb][ma]['mean']['iou'] - groups[bb][ba]['mean']['iou']
            value['comparisons'].append({'protocol': protocol, 'method': mb+'/'+ma, 'baseline': bb+'/'+ba,
                'statistics': {'n_objects': 55, 'method_n_seeds': 3, 'baseline_n_seeds': 3,
                               'mean': {'iou': delta}, 'paired_ci': {'iou': [delta-.01, delta+.01]}},
                'same_seed_delta_sd': {'iou': 0}})
    return value


class E6DeliveryReportTest(unittest.TestCase):
    def test_requires_full_audited_development_analysis(self):
        report.validate_e6_analysis(fixture())
        for mutate, message in [
            (lambda v: v.update(e6_completed_full_runs=17), '18/18'),
            (lambda v: v.update(test_evaluated=True), 'development scope'),
            (lambda v: v['provenance'].update(metrics_recomputed_from_gt=False), 'GT/threshold'),
            (lambda v: v['comparisons'].append(v['comparisons'][0]), 'duplicate'),
            (lambda v: v['runs'].__setitem__(-1, v['runs'][0]), '36 unique'),
            (lambda v: v['runs'][-1].update(updates=100), 'updates'),
            (lambda v: v['runs'][-1].update(device='cuda'), 'CPU'),
        ]:
            with self.subTest(message=message):
                value = fixture(); mutate(value)
                with self.assertRaisesRegex(ValueError, message):
                    report.validate_e6_analysis(value)

    def test_rejects_inconsistent_statistics_and_nonfinite_data(self):
        for mutate, message in [
            (lambda v: v['groups']['text']['small']['sim']['seed_std'].update(iou=.9), 'seed SD'),
            (lambda v: v['groups']['text']['small']['sim']['mean'].update(iou=float('nan')), 'IoU statistics'),
            (lambda v: v['comparisons'][0]['statistics']['mean'].update(iou=.8), 'disagrees'),
            (lambda v: v['comparisons'][0]['statistics']['paired_ci'].update(iou=[.1, -.1]), 'paired statistics'),
        ]:
            value = fixture(); mutate(value)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                report.validate_e6_analysis(value)

    def test_section_has_all_contrasts_two_portable_figures_and_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp); (output/'assets').mkdir(); (output/'evidence').mkdir()
            os.environ.setdefault('MPLCONFIGDIR', str(output/'.mpl'))
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            doc = report.Document()
            report.render_e6_analysis(doc, fixture(), output, plt, 'evidence/e6_execution_record.md')
            content = '\n'.join(doc.html); markdown = '\n'.join(doc.md)
            self.assertEqual(content.count('<figure>'), 2)
            self.assertEqual(len(list((output/'assets').glob('*.png'))), 2)
            self.assertEqual(markdown.count('| PointNet++ |'), 4)
            self.assertEqual(markdown.count('| B small network |'), 4)
            for text in ('18 registered', '4,000', 'seeds 0, 1 and 2', 'not parameter matched',
                         '55 independent', 'seed uncertainty', 'not final-test', 'c6i.xlarge CPU',
                         'independently recomputes', 'not independently repeat training'):
                self.assertIn(text, markdown)
            self.assertNotIn('Current user pause', content)
            self.assertNotIn('pending approval', content)
            for name in ('e6_analysis.json', 'e6_execution_plan.json', 'e6_execution_record.md'):
                (output/'evidence'/name).write_text('synthetic fixture')
            self.assertEqual(report.validate_offline(content, output)['embedded_figures'], 2)

    def test_completed_branch_omits_historical_hold_and_borrowing_evidence(self):
        # Stop before rendering the full report; only synthetic inputs are used.
        for complete in (False, True):
            with self.subTest(complete=complete), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); output = root/'render'; source = root/'main.json'; replay = root/'replay.json'
                plan = root/'plan.json'; hold = root/'hold.json'; proposal = root/'proposal.md'; record = root/'own.md'
                analysis = root/'analysis.json'
                report.write(source, {'test_evaluated': False})
                report.write(root/'status.json', {'status': 'complete'})
                report.write(replay, {'test_arrays_read': False, 'status': 'complete', 'replayed_runs': 18})
                (root/'AUDIT.md').write_text('synthetic fixture')
                report.write(plan, {'runs': [{'stage': 'development', 'config': {'steps': 4000, 'protocol': p}}
                                           for p in report.PROTOCOLS for _ in range(9)]})
                report.write(analysis, fixture()); record.write_text('synthetic own-account record')
                if not complete:
                    report.write(hold, {'plan_sha256': report.file_sha256(plan), 'status': 'execution_paused_by_user'})
                    proposal.write_text('synthetic historical proposal')
                with patch.object(report, 'plots', side_effect=RuntimeError('stop before report rendering')):
                    with self.assertRaisesRegex(RuntimeError, 'stop before report'):
                        report.render(source, replay, root/'unused_objects', output, execution_plan=plan,
                                      execution_hold=hold, execution_proposal=proposal,
                                      e6_analysis=analysis if complete else None,
                                      execution_record=record if complete else None)
                self.assertEqual((output/'evidence/e6_execution_hold.json').exists(), not complete)
                self.assertEqual((output/'evidence/e6_gpu_execution_proposal.md').exists(), not complete)
                self.assertEqual((output/'evidence/e6_analysis.json').exists(), complete)
                self.assertEqual((output/'evidence/e6_execution_record.md').exists(), complete)
                self.assertFalse((output/'REPORT.html').exists())


if __name__ == '__main__':
    unittest.main()
