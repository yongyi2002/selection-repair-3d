import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from safety import checked_object, verify_weight_files, checked_target, raw_threshold

class DemoSafetyTests(unittest.TestCase):
    def test_nonval_rejected_before_array_access(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);folder=root/'allowed';folder.mkdir()
            for value in [{'split':'train'},{'split':'test'},{},{'split':None}]:
                (folder/'meta.json').write_text(json.dumps(value))
                with self.assertRaises(ValueError): checked_object(root,{'allowed':{}},'allowed')
    def test_unknown_object_rejected_before_metadata_read(self):
        with patch.object(Path,'read_text',side_effect=AssertionError('Unexpected file read')):
            with self.assertRaises(ValueError):checked_object(Path('/unused'),{},'../../test')
    def test_target_bounds(self):
        for value in (-1, 2, 0.5, '0', True, None):
            with self.assertRaises(ValueError): checked_target(value, 2)
        self.assertEqual(checked_target(1, 2), 1)
    def test_registered_raw_thresholds(self):
        self.assertEqual(raw_threshold('click'), 0.1)
        self.assertEqual(raw_threshold('text'), 0.5)
    def test_val_accepted(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);folder=root/'allowed';folder.mkdir();(folder/'meta.json').write_text('{"split":"val"}')
            self.assertEqual(checked_object(root,{'allowed':{}},'allowed'),folder)
    def test_weight_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'weight').write_bytes(b'bad');manifest=root/'manifest.json'
            manifest.write_text(json.dumps({'files':{'weight':'wrong'}}))
            with self.assertRaises(ValueError):verify_weight_files(root,manifest)

if __name__=='__main__':unittest.main()
