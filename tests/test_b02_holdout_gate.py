"""Held-out admission gate of the B02 probability export (synthetic files only, no model, no real data)."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import types
import unittest

spec = importlib.util.spec_from_file_location(
    'b02', Path(__file__).resolve().parents[1] / 'scripts' / 'b_edit' / 'b02_holdout_probabilities.py')
b02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b02)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


class Gate(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.saved = (b02.HOLDOUT_LIST_SHA256, b02.HOLDOUT_INPUT_INDEX_SHA256, b02.HOLDOUT_POINT_MAPPING_SHA256)
        self.ids = ['obj0', 'obj1', 'obj2']
        self.objects = self.tmp / 'objects'
        index, listed, mapped = {}, [], []
        for i, oid in enumerate(self.ids):
            d = self.objects / oid
            d.mkdir(parents=True)
            for name in b02.READ_FILES:
                if name == 'meta.json':
                    data = json.dumps({'object_id': oid, 'category': 'Chair', 'split': 'edit_holdout', 'seen': True}).encode()
                else:
                    data = f'{oid}/{name}'.encode()
                (d / name).write_bytes(data)
                index[f'objects/{oid}/{name}'] = sha_bytes(data)
            acquisition = sha_bytes(f'{oid} float64 acquisition'.encode())  # differs from the delivered file
            delivered = index[f'objects/{oid}/points.npy']
            listed.append({'object_id': oid, 'category': 'Chair', 'points_sha256': acquisition})
            mapped.append({'object_id': oid, 'frozen_points_sha256': acquisition, 'acquisition_npy_sha256': acquisition,
                           'delivered_npy_sha256': delivered, 'input_index_sha256': delivered,
                           'float32_npy_reserialization_sha256': delivered, 'acquisition_dtype': 'float64',
                           'delivered_dtype': 'float32', 'shape': [2048, 3], 'same_point_order_after_float32_cast': True,
                           'max_abs_cast_difference': 1.5e-8})
        self.listing = {'count': 3, 'objects': listed}
        self.index = index
        self.mapping = {'count': 3, 'all_passed': True, 'objects': mapped}
        self.write()

    def tearDown(self):
        b02.HOLDOUT_LIST_SHA256, b02.HOLDOUT_INPUT_INDEX_SHA256, b02.HOLDOUT_POINT_MAPPING_SHA256 = self.saved
        shutil.rmtree(self.tmp)

    def write(self, listing=None, index=None, mapping=None):
        listing = listing or self.listing
        index = index or self.index
        (self.tmp / 'list.json').write_text(json.dumps(listing))
        (self.tmp / 'index.json').write_text(json.dumps(index))
        b02.HOLDOUT_LIST_SHA256 = b02.sha(self.tmp / 'list.json')
        b02.HOLDOUT_INPUT_INDEX_SHA256 = b02.sha(self.tmp / 'index.json')
        mapping = copy.deepcopy(mapping or self.mapping)
        mapping.setdefault('frozen_list_sha256', b02.HOLDOUT_LIST_SHA256)
        mapping.setdefault('input_index_file_sha256', b02.HOLDOUT_INPUT_INDEX_SHA256)
        (self.tmp / 'mapping.json').write_text(json.dumps(mapping))
        b02.HOLDOUT_POINT_MAPPING_SHA256 = b02.sha(self.tmp / 'mapping.json')

    def args(self):
        return types.SimpleNamespace(holdout_list=self.tmp / 'list.json', input_index=self.tmp / 'index.json',
                                     point_mapping=self.tmp / 'mapping.json', objects=self.objects, point_identities={})

    def run_gate(self):
        a = self.args()
        rows, split = b02.rows_for('holdout', a)
        return rows, split, a

    def assertRejected(self, fragment):
        with self.assertRaises(SystemExit) as e:
            self.run_gate()
        self.assertIn(fragment, str(e.exception))

    def mutate(self, oid, **fields):
        m = copy.deepcopy(self.mapping)
        next(o for o in m['objects'] if o['object_id'] == oid).update(fields)
        return m

    def test_distinct_identities_pass_through_the_mapping(self):
        rows, split, a = self.run_gate()
        self.assertEqual(split, 'edit_holdout')
        self.assertEqual([r['object_id'] for r in rows], self.ids)
        rec = a.point_identities['obj0']
        self.assertNotEqual(rec['acquisition_float64_sha256'], rec['delivered_float32_sha256'])
        self.assertEqual(rec['delivered_float32_sha256'], self.index['objects/obj0/points.npy'])

    def test_rejects_unregistered_mapping_file(self):
        self.write()
        b02.HOLDOUT_POINT_MAPPING_SHA256 = '0' * 64
        self.assertRejected("not A's registered one")

    def test_rejects_mapping_bound_to_another_list_or_index(self):
        self.write(mapping=dict(self.mapping, frozen_list_sha256='f' * 64))
        self.assertRejected('not bound to the frozen list and input index')
        self.write(mapping=dict(self.mapping, input_index_file_sha256='f' * 64))
        self.assertRejected('not bound to the frozen list and input index')

    def test_rejects_mapping_not_all_passed_or_wrong_count(self):
        self.write(mapping=dict(self.mapping, all_passed=False))
        self.assertRejected('not bound')
        self.write(mapping=dict(self.mapping, count=2))
        self.assertRejected('not bound')

    def test_rejects_mapping_coverage(self):
        m = copy.deepcopy(self.mapping)
        m['objects'] = m['objects'][:2]
        m['count'] = 3
        self.write(mapping=m)
        self.assertRejected('does not cover exactly')
        m = copy.deepcopy(self.mapping)
        m['objects'].append(dict(m['objects'][0]))
        self.write(mapping=m)
        self.assertRejected('does not cover exactly')

    def test_rejects_acquisition_mismatch(self):
        self.write(mapping=self.mutate('obj1', frozen_points_sha256='a' * 64))
        self.assertRejected('obj1/points.npy is not bound')
        self.write(mapping=self.mutate('obj1', acquisition_npy_sha256='a' * 64))
        self.assertRejected('obj1/points.npy is not bound')

    def test_rejects_delivered_mismatch(self):
        self.write(mapping=self.mutate('obj2', delivered_npy_sha256='b' * 64))
        self.assertRejected('obj2/points.npy is not bound')
        self.write(mapping=self.mutate('obj2', float32_npy_reserialization_sha256='b' * 64))
        self.assertRejected('obj2/points.npy is not bound')

    def test_rejects_wrong_form(self):
        for fields in ({'acquisition_dtype': 'float32'}, {'delivered_dtype': 'float64'}, {'shape': [1024, 3]},
                       {'same_point_order_after_float32_cast': False}):
            self.write(mapping=self.mutate('obj0', **fields))
            self.assertRejected('obj0/points.npy is not bound')

    def test_rejects_changed_point_file(self):
        (self.objects / 'obj1' / 'points.npy').write_bytes(b'changed')
        self.assertRejected('obj1/points.npy differs from the input index')

    def test_rejects_missing_mapping_argument(self):
        a = self.args()
        a.point_mapping = self.tmp / 'absent.json'
        with self.assertRaises(FileNotFoundError):
            b02.rows_for('holdout', a)



class HeldOutProtocol(unittest.TestCase):
    """AdmittedStore: held-out meta names its input protocol; seen val keeps prompt_version."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def store(self, meta_extra, split='edit_holdout', prompt_version='v2', drop=()):
        meta = {'object_id': 'o', 'category': 'Chair', 'split': split, 'seen': True,
                'instance_targets': [{'instance_id': 0}], **meta_extra}
        for k in drop:
            meta.pop(k, None)
        (self.tmp / 'o').mkdir(exist_ok=True)
        (self.tmp / 'o' / 'meta.json').write_text(json.dumps(meta))
        cfg = types.SimpleNamespace(objects=str(self.tmp), protocol='click', prompt_version=prompt_version)
        row = {'object_id': 'o', 'category': 'Chair', 'split': split, 'seen': True}
        return b02.AdmittedStore(cfg, [row], split, pca=None)

    def test_held_out_protocol_accepted(self):
        st = self.store({'input_protocol_version': 'post_freeze_click_v2_cpu'})
        self.assertEqual(st.targets['o'], [0])

    def test_held_out_wrong_protocol_rejected(self):
        with self.assertRaises(ValueError):
            self.store({'input_protocol_version': 'post_freeze_text_v2_cpu'})
        with self.assertRaises(ValueError):
            self.store({})

    def test_held_out_with_prompt_version_rejected(self):
        with self.assertRaises(ValueError):
            self.store({'input_protocol_version': 'post_freeze_click_v2_cpu', 'prompt_version': 'v2'})

    def test_held_out_requires_click_v2_model(self):
        with self.assertRaises(ValueError):
            self.store({'input_protocol_version': 'post_freeze_click_v2_cpu'}, prompt_version='v1')

    def test_seen_val_keeps_prompt_version_check(self):
        self.store({'prompt_version': 'v2'}, split='val')
        with self.assertRaises(ValueError):
            self.store({'input_protocol_version': 'post_freeze_click_v2_cpu'}, split='val')


if __name__ == '__main__':
    unittest.main()
