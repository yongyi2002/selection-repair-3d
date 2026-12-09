"""Copy-scope tests only; no real held-out object or model is opened."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_pointsam_synthetic_test_rehearsal.py'
SPEC = importlib.util.spec_from_file_location('pointsam_rehearsal_driver', SCRIPT)
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


def fixture(root):
    prior, source = root / 'prior', root / 'source'
    prior.mkdir(); source.mkdir()
    selected, manifest = [], []
    for i, oid in enumerate(('a', 'b')):
        old = prior / 'objects' / oid; old.mkdir(parents=True)
        src = source / oid; src.mkdir()
        DRIVER.write(src / 'meta.json', {'split': 'val', 'seen': True})
        DRIVER.write(old / 'meta.json', {'split': 'test', 'synthetic_test': True, 'seen': i == 0})
        (old / 'points.npy').write_bytes(b'unchanged synthetic point-array placeholder')
        DRIVER.write(src / 'cameras.json', {'views': [{}] * 8})
        (src / 'clicks.json').write_text('{}')
        (src / 'visibility_by_view.npy').write_bytes(b'copied without loading')
        (src / 'rgb').mkdir()
        for view in range(8):
            (src / 'rgb' / f'view_{view:02d}.png').write_bytes(b'fixture image bytes')
        selected.append({'object_id': oid, 'source_meta_sha256': DRIVER.sha(src / 'meta.json'),
                         'synthetic_seen': i == 0})
        manifest.append({'object_id': oid})
    DRIVER.write(prior / 'manifest.json', {'synthetic_test': True, 'objects': manifest})
    return prior, source, selected


class PointSamRehearsalDriverTests(unittest.TestCase):
    def test_only_declared_seen_val_assets_copied_without_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prior, source, selected = fixture(root)
            before = DRIVER.tree_hashes(prior)
            hashes = DRIVER.prepare_dataset(prior, source, root / 'out', selected)
            self.assertEqual(len(hashes), 22)
            self.assertEqual(DRIVER.tree_hashes(prior), before)
            for relative, digest in before.items():
                self.assertEqual(DRIVER.sha(root / 'out' / relative), digest)
            with self.assertRaises(FileExistsError):
                DRIVER.prepare_dataset(prior, source, root / 'out', selected)

    def test_source_relabelled_as_real_test_rejected_before_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prior, source, selected = fixture(root)
            DRIVER.write(source / 'b/meta.json', {'split': 'test', 'seen': True})
            with self.assertRaisesRegex(ValueError, 'seen-val sources'):
                DRIVER.prepare_dataset(prior, source, root / 'out', selected)
            self.assertFalse((root / 'out').exists())


if __name__ == '__main__':
    unittest.main()
