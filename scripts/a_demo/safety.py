"""Local demo path and split checks, independent of frozen inference code."""
from pathlib import Path
import json
import hashlib


def resolve_config(path):
    path = path.resolve()
    config = json.loads(path.read_text())
    def resolve(key):
        value = Path(config[key]).expanduser()
        return (path.parent / value).resolve() if not value.is_absolute() else value.resolve()
    objects = resolve('objects')
    checkpoints = {p: resolve(p + '_checkpoint') for p in ('click', 'text')}
    return config, objects, checkpoints, resolve('weights'), resolve('logs')


def checked_object(root, allowed, oid):
    if oid not in allowed:
        raise ValueError('Object not in the fixed six-object seen-val list')
    folder = root / oid
    meta = json.loads((folder / 'meta.json').read_text())
    if meta.get('split') != 'val':
        raise ValueError('Demo metadata must explicitly declare split: val')
    return folder


def verify_weight_files(root, manifest_path):
    manifest = json.loads(manifest_path.read_text())
    for name, expected in manifest['files'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('Weight path escapes configured directory')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError('Pinned weight hash mismatch: ' + name)


def raw_threshold(protocol):
    if protocol not in ('click', 'text'):
        raise ValueError('Unsupported protocol')
    return 0.1 if protocol == 'click' else 0.5


def checked_target(value, count):
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < count:
        raise ValueError('Target must be an integer in the available target range')
    return value
