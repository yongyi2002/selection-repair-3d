"""Check frozen object identities, split metadata, and every delivered file hash."""
import hashlib
import json
from collections import Counter
from pathlib import Path

root = Path('outputs/scale_gpu')
manifest = root / 'bulk500.json'
rows = json.loads(manifest.read_text())['objects']
objects = root / 'gpu_bulk500/objects'
assert len(rows) == 500
assert {p.name for p in objects.iterdir() if p.is_dir()} == {r['object_id'] for r in rows}
splits = Counter()
manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
for row in rows:
    meta = json.loads((objects / row['object_id'] / 'meta.json').read_text())
    assert all(meta[k] == row[k] for k in ['object_id', 'category', 'split', 'seen'])
    assert meta['manifest_sha256'] == manifest_hash
    splits[('seen_' if row['seen'] else 'unseen_') + row['split']] += 1
assert splits == {'seen_train': 290, 'seen_val': 55, 'seen_test': 55, 'unseen_test': 100}
hashes = json.loads((root / 'object_file_sha256.json').read_text())
for name, expected in hashes.items():
    path = root / name
    assert path.resolve().is_relative_to(root.resolve())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, f'Hash mismatch: {name}'
print(json.dumps({'passed': True, 'objects': 500, 'files': len(hashes), 'splits': splits,
                  'semantic_metrics_evaluated': False}, indent=2))
