import copy
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('validate_c_baselines_candidate', ROOT / 'scripts/validate_c_baselines_candidate.py')
check = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(check)


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.value = json.loads((ROOT / 'configs/final_test/c_baselines_candidate.json').read_text())

    def test_accepts_unsigned_six_and_rejects_test_authorization(self):
        self.assertEqual(check.validate(self.value)['settings'], 6)
        for key in ('formal_registry_frozen', 'formal_test_authorized', 'test_arrays_read'):
            value = copy.deepcopy(self.value); value[key] = True
            with self.subTest(key=key), self.assertRaises(ValueError): check.validate(value)

    def test_unknown_config_and_training_seed_rejected(self):
        for mutate in (lambda d: d.update(unknown_model='B'),
                       lambda d: d['settings'][0].update(method='learned'),
                       lambda d: d['settings'][0]['parameters'].update(unknown=True),
                       lambda d: d['pointsam'].update(unknown=True),
                       lambda d: d['settings'][2].update(training_seed=0),
                       lambda d: d['pointsam']['text_mask'].update(mode='topk')):
            value = copy.deepcopy(self.value); mutate(value)
            with self.assertRaises(ValueError): check.validate(value)

    def test_private_capability_and_false_tie_are_rejected(self):
        value = copy.deepcopy(self.value); value['limitations'].append('https://example.invalid/?X-Amz-Signature=secret')
        with self.assertRaisesRegex(ValueError, 'Sensitive'): check.validate(value)
        value = copy.deepcopy(self.value); value['settings'][0]['selection_tied'] = True
        with self.assertRaises(ValueError): check.validate(value)
        value = copy.deepcopy(self.value); value['settings'][0]['candidates'][0]['seen_val_category_macro_iou'] = value['settings'][0]['selected_validation_metrics']['iou']
        with self.assertRaisesRegex(ValueError, 'unique'): check.validate(value)

    def test_input_semantics_mutations_are_rejected(self):
        mutations = {
            'visibility': {'text': 'prompt_vis_click.npy', 'click': 'feat_vis.npy'},
            'target_order': {'text': 'meta.json instance_targets', 'click': 'meta.json set_targets'},
            'point_order': 'Resample the cloud before inference',
            'raw_scores': 'Binarize all scores at 0.5',
            'prediction_sidecar_fields': ['object_id'],
            'pointsam_extra_inputs': ['clicks.json'],
        }
        for key, changed in mutations.items():
            value = copy.deepcopy(self.value); value['input_contract'][key] = changed
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'input ordering'):
                check.validate(value)

    def test_point_sam_geometry_color_click_and_selection_mutations_are_rejected(self):
        mutations = {
            'coordinates': 'bbox center and bbox diagonal',
            'click_coordinates': 'Snap each click to its point_index',
            'point_rgb': 'neutral gray everywhere',
            'model_rgb': 'rgb01 unchanged',
            'candidate_selection': 'highest ground-truth IoU',
            'probability_export': 'binary logits > 0',
            'fps_initial_index': 1,
        }
        for key, changed in mutations.items():
            value = copy.deepcopy(self.value); value['pointsam'][key] = changed
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'Point-SAM geometry'):
                check.validate(value)

    def test_release_metadata_is_required_without_replacing_validation_hashes(self):
        for name in check.RELEASE_HASHES:
            value = copy.deepcopy(self.value); value['input_contract']['release_metadata_sha256'][name] = '0' * 64
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'release metadata'):
                check.validate(value)
        value = copy.deepcopy(self.value); del value['evidence']['a_release_calibration']
        with self.assertRaisesRegex(ValueError, 'release metadata'): check.validate(value)
        value = copy.deepcopy(self.value); value['input_contract']['validation_hash_inventory_sha256'] = check.RELEASE_HASHES['verified_hashes.json']
        with self.assertRaisesRegex(ValueError, 'validation evidence'): check.validate(value)


if __name__ == '__main__': unittest.main()
