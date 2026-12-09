import copy
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('analyze_c_e5_sensitivity', ROOT/'scripts/analyze_c_e5_sensitivity.py')
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


def evaluation(completion=.8, nrmse=.5, background=.002, height=1.):
    return {'valid': True, 'success': background <= .002*height and .8 <= completion <= 1.2 and nrmse <= .5,
            'empty_selection': False, 'completion': completion, 'target_nrmse': nrmse,
            'non_target_rms': background, 'object_height': height, 'non_target_rms_over_height': background/height,
            'failed_non_target_rms': background > .002*height,
            'thresholds': {'completion_range': [.8, 1.2], 'max_target_nrmse': .5, 'max_non_target_rms_ratio': .002}}


class SensitivityTest(unittest.TestCase):
    def test_inclusive_boundaries_and_invalid_or_empty_fail(self):
        for c in (.8, 1.2):
            e = evaluation(completion=c, height=2., background=.004)
            self.assertTrue(module.success_at(e, .002))
            e['target_nrmse'] = np.nextafter(.5, 1.).item()
            self.assertFalse(module.success_at(e, .05))
        e = evaluation(); e['non_target_rms'] = np.nextafter(.002, 1.).item()
        self.assertFalse(module.success_at(e, .002))
        for key, value in [('valid', False), ('empty_selection', True)]:
            e = evaluation(); e[key] = value
            self.assertFalse(module.success_at(e, .05))

    def test_base_exact_and_monotone_without_relaxing_target_constraints(self):
        e = evaluation(background=.007)
        row = {'object_id': 'x', 'category': 'A', 'target_id': '0', 'evaluation': e}
        module.validate_original(row)
        self.assertEqual([module.success_at(e, t) for t in module.TAUS], [False, False, True, True, True])
        e['success'] = True
        with self.assertRaisesRegex(ValueError, 'tau=0.002 success mismatch'):
            module.validate_original(row)
        e = evaluation(completion=.79, background=.02)
        self.assertFalse(any(module.success_at(e, t) for t in module.TAUS))

    def test_paired_seed_collapse_and_category_weighting(self):
        def records(seed, shift=0):
            rows = []
            # Unequal category/object/target counts must not turn into target weighting.
            for oid, category, value, count in [('a', 'A', .2, 1), ('b', 'B', .6, 2), ('c', 'B', .6, 3)]:
                for target in range(count):
                    rows.append({'object_id': oid, 'category': category, 'target_id': str(target),
                                 'metrics': {'completion': value+(seed-1)*.02+shift}})
            return rows
        small = {str(s): records(s) for s in range(3)}
        pn = {str(s): records(s, .1) for s in range(3)}
        result = module.stats.summarize_runs(module.collapse_seeds(small, 'repair_main'), num_resamples=30, seed=1)
        self.assertAlmostEqual(result['mean']['completion'], .4)
        self.assertEqual(result['n_objects'], 3)
        self.assertEqual(result['n_seeds'], 3)
        comparison = module.stats.paired_comparison(pn, small, num_resamples=30, seed=1)
        self.assertAlmostEqual(comparison['mean']['completion'], .1)
        np.testing.assert_allclose(comparison['paired_ci']['completion'], [.1, .1], atol=1e-12)
        deterministic = {str(s): records(1) for s in range(3)}
        self.assertEqual(set(module.collapse_seeds(deterministic, 'raw')), {'deterministic'})
        changed = copy.deepcopy(deterministic); changed['2'][0]['metrics']['completion'] += .1
        with self.assertRaisesRegex(ValueError, 'Deterministic baseline changed'):
            module.collapse_seeds(changed, 'raw')


if __name__ == '__main__':
    unittest.main()
