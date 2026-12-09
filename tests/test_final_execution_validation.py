"""Pre-input production gates: complete population, immutable provenance, no retuning."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('final_execution_validation_tests', ROOT / 'scripts/validate_final_execution.py')
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)


class FinalExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.commit = '1' * 40
        self.config_hash = '2' * 64
        self.configuration = {'execution_commit': self.commit, 'config_sha256': self.config_hash}
        self.gates = {'schema': 'srepair_final_rehearsal_gates_v1', 'execution_tag': api.TAG,
                      'execution_commit': self.commit, 'execution_config_sha256': self.config_hash}
        for mode in ('synthetic', 'val'):
            self.gates[mode] = {'complete': True}
            for name in ('native_summary', 'downstream_summary'):
                summary = {'complete': True, 'mode': mode, 'execution_tag': api.TAG,
                           'execution_commit': self.commit, 'execution_config_sha256': self.config_hash}
                summary.update({'checkpoint_count': 57, 'condition_cells': 249,
                                'reference_comparison': {'all_match': True, 'max_absolute_metric_error': 0.0}}
                               if name == 'native_summary' else {'task_count': 12})
                self.save(mode, name, summary)

    def save(self, mode, name, value):
        path = self.root / (mode + '_' + name + '.json')
        path.write_text(json.dumps(value))
        self.gates[mode][name] = {'path': str(path), 'sha256': api.sha(path)}

    def run_gate(self):
        path = self.root / 'gates.json'
        path.write_text(json.dumps(self.gates))
        with patch.object(api, 'validate', return_value=self.configuration):
            return api.check_gates(path, self.root / 'execution.json', self.commit)

    def test_complete_gates_pass_without_any_object_array(self):
        self.assertEqual(self.run_gate(), self.gates)
        self.assertFalse(list(self.root.rglob('*.npy')))

    def test_partial_population_is_rejected(self):
        ref = self.gates['synthetic']['native_summary']
        value = json.loads(Path(ref['path']).read_text())
        value['checkpoint_count'] = 56
        self.save('synthetic', 'native_summary', value)
        with self.assertRaisesRegex(ValueError, 'all registered'):
            self.run_gate()

    def test_failed_full_val_comparison_is_rejected(self):
        ref = self.gates['val']['native_summary']
        value = json.loads(Path(ref['path']).read_text())
        value['reference_comparison']['max_absolute_metric_error'] = .01
        self.save('val', 'native_summary', value)
        with self.assertRaisesRegex(ValueError, 'validation replay differs'):
            self.run_gate()

    def test_other_execution_or_changed_receipt_is_rejected(self):
        self.gates['execution_config_sha256'] = '3' * 64
        with self.assertRaisesRegex(ValueError, 'different freeze'):
            self.run_gate()
        self.gates['execution_config_sha256'] = self.config_hash
        Path(self.gates['val']['downstream_summary']['path']).write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Frozen file changed'):
            self.run_gate()

    def test_retuning_and_inventory_edits_fail_before_metadata_io(self):
        original = json.loads((ROOT / 'configs/final_test/execution.json').read_text())
        for changed in ('retuning', 'inventory'):
            value = copy.deepcopy(original)
            if changed == 'retuning':
                value['threshold_pca_or_training_changes_allowed'] = True
            else:
                value['inventory']['checkpoints'] = 56
            with self.subTest(changed=changed), patch.object(api, 'bound', side_effect=AssertionError('input binding must not be opened')):
                with self.assertRaises(ValueError):
                    api.validate(value, require_tag=False)


if __name__ == '__main__':
    unittest.main()
