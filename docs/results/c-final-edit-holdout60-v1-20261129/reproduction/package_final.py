#!/usr/bin/env python3
"""Package completed final outputs only; no model/solver or array decoder.

All original files remain unchanged. Existing output directories are refused.
A failed packaging attempt is retained and is never automatically retried.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tarfile
import time

SOURCE_BUDGET = 5 * (1024 ** 3) // 4  # 1.25 GiB, well below a 2 GB asset.
ASSET_LIMIT = 2_000_000_000
EXPECTED_COUNTS = {'C1': 23808, 'C2': 7936, 'C3': 23808, 'C4': 23808,
                   'A': 71424, 'B': 71424}
SHA_PATTERN = re.compile(r'^[0-9a-f]{64}$')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def json_bytes(path):
    data = Path(path).read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def write_json_new(path, data):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def safe_name(name):
    require(isinstance(name, str) and '\\' not in name,
            'Manifest paths must use plain POSIX relative names')
    p = PurePosixPath(name)
    require(not p.is_absolute() and bool(p.parts) and
            all(x not in ('.', '..') for x in p.parts) and str(p) == name,
            'Unsafe or non-normalized archive member: ' + repr(name))
    return p


def validate_inputs(run_root, stage7_path, out):
    root = Path(run_root).resolve(strict=True)
    require(root.is_dir(), 'Run root is not a directory')
    out = Path(out).absolute()
    require(not out.exists() and not out.is_symlink(), 'Output already exists; no overwrite or retry')
    require(root != out.resolve() and root not in out.resolve().parents,
            'Packaging output must be outside the evaluated run root')
    manifest_path = root / 'FILES_SHA256.json'
    manifest, manifest_sha = json_bytes(manifest_path)
    require(isinstance(manifest, dict) and bool(manifest), 'Empty source manifest')
    require('FILES_SHA256.json' not in manifest, 'Source manifest cannot hash itself')
    for name, h in manifest.items():
        safe_name(name)
        require(isinstance(h, str) and SHA_PATTERN.fullmatch(h), 'Invalid source digest: ' + name)
    expected = dict(manifest)
    expected['FILES_SHA256.json'] = manifest_sha
    entries = list(root.rglob('*'))
    require(not any(p.is_symlink() for p in entries), 'Symlink in evaluated output tree')
    require(all(p.is_dir() or stat.S_ISREG(p.lstat().st_mode) for p in entries),
            'Non-regular output member')
    actual = {p.relative_to(root).as_posix() for p in entries if p.is_file()}
    require(actual == set(expected), 'Unindexed or missing output files')
    for name in expected:
        path = root.joinpath(*safe_name(name).parts)
        require(path.resolve(strict=True) == path and stat.S_ISREG(path.lstat().st_mode),
                'Unsafe source member: ' + name)
    receipt_path = root / 'receipt.json'
    receipt, receipt_sha = json_bytes(receipt_path)
    require(expected.get('receipt.json') == receipt_sha, 'Receipt does not match run manifest')
    require(receipt.get('complete') is True and receipt.get('rehearsal') is False and
            receipt.get('final_evaluation_if_not_rehearsal') is True,
            'Final batch has not successfully completed, or this is a rehearsal')
    require(receipt.get('objects') == 60 and receipt.get('valid_targets') == 496 and
            receipt.get('counts') == EXPECTED_COUNTS and
            receipt.get('total_conditions') == sum(EXPECTED_COUNTS.values()),
            'Wrong final scope or condition coverage')
    require(isinstance(receipt.get('plan_sha256'), str) and
            SHA_PATTERN.fullmatch(receipt['plan_sha256']), 'Missing plan identity')
    stage7, stage7_sha = json_bytes(stage7_path)
    require(stage7.get('passed') is True and stage7.get('rehearsal') is False,
            'Stage 7 is absent, unsuccessful, or a rehearsal')
    require(stage7.get('plan_sha256') == receipt['plan_sha256'] and
            stage7.get('objects') == receipt['objects'] and
            stage7.get('valid_targets') == receipt['valid_targets'] and
            stage7.get('conditions') == receipt['total_conditions'] and
            stage7.get('all_output_file_hashes_verified') == len(manifest),
            'Stage 7 does not match this complete batch')
    require(stage7.get('network_or_solver_calls') == 0 and
            stage7.get('clamped_control_maximum_error') == 0,
            'Unexpected Stage 7 execution or control result')
    inventory = []
    for name in sorted(expected):
        path = root.joinpath(*PurePosixPath(name).parts)
        s = path.stat()
        require(s.st_size <= SOURCE_BUDGET, 'One source file exceeds the archive source budget: ' + name)
        inventory.append({'name': name, 'path': path, 'sha256': expected[name],
                          'size': s.st_size, 'snapshot': (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)})
    return root, receipt, stage7_sha, manifest_sha, inventory


class HashingReader:
    """Hash exactly the source bytes tarfile consumes, without decoding arrays."""
    def __init__(self, stream):
        self.stream = stream
        self.h = hashlib.sha256()
        self.count = 0

    def read(self, size=-1):
        data = self.stream.read(size)
        self.h.update(data)
        self.count += len(data)
        return data


def archive_group(out, filename, members):
    require(bool(members), 'Empty archive group')
    source_bytes = sum(x['size'] for x in members)
    require(source_bytes <= SOURCE_BUDGET, 'Archive source budget exceeded')
    target = out / filename
    with target.open('xb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=1, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w|', format=tarfile.PAX_FORMAT) as tf:
                for item in members:
                    path = item['path']
                    require(not path.is_symlink(), 'Source became a symlink: ' + item['name'])
                    s = path.stat()
                    require((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) == item['snapshot'],
                            'Source changed since inventory: ' + item['name'])
                    header = tarfile.TarInfo(item['name'])
                    header.size = item['size']
                    header.mode = 0o644
                    header.mtime = 0
                    header.uid = header.gid = 0
                    header.uname = header.gname = ''
                    header.type = tarfile.REGTYPE
                    header.pax_headers = {}
                    with path.open('rb') as src:
                        reader = HashingReader(src)
                        tf.addfile(header, reader)
                        require(reader.count == item['size'] and src.read(1) == b'',
                                'Source length changed: ' + item['name'])
                        require(reader.h.hexdigest() == item['sha256'],
                                'Original file hash mismatch: ' + item['name'])
                        final = os.fstat(src.fileno())
                        require((final.st_dev, final.st_ino, final.st_size, final.st_mtime_ns) == item['snapshot'],
                                'Source changed while packaging: ' + item['name'])
                    final = path.stat()
                    require((final.st_dev, final.st_ino, final.st_size, final.st_mtime_ns) == item['snapshot'] and
                            not path.is_symlink(), 'Source replaced while packaging: ' + item['name'])
        raw.flush()
        os.fsync(raw.fileno())
    size = target.stat().st_size
    require(size < ASSET_LIMIT, 'Compressed archive exceeds GitHub asset size limit')
    return {'sha256': digest(target), 'size_bytes': size,
            'source_bytes': source_bytes, 'source_files': len(members)}


def coordinate_groups(items):
    groups, current, total = [], [], 0
    for item in items:
        if current and total + item['size'] > SOURCE_BUDGET:
            groups.append(current)
            current, total = [], 0
        current.append(item)
        total += item['size']
    if current:
        groups.append(current)
    return groups


def package(run_root, stage7_path, out):
    # No output is created until completion, admission, path and budget checks pass.
    root, receipt, stage7_sha, manifest_sha, items = validate_inputs(run_root, stage7_path, out)
    coordinate = [x for x in items if x['name'].startswith('coordinates/') and x['name'].endswith('.npz')]
    metadata = [x for x in items if x not in coordinate]
    require(bool(coordinate) and bool(metadata), 'Missing coordinate or metadata payload')
    require(sum(x['size'] for x in metadata) <= SOURCE_BUDGET, 'Metadata payload exceeds one archive budget')
    groups = [('final_metadata.tar.gz', metadata)] + [
        (f'final_coordinates_part{i:03d}.tar.gz', group)
        for i, group in enumerate(coordinate_groups(coordinate), 1)]
    out = Path(out).absolute()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    try:
        archives, mapping = {}, {}
        for name, group in groups:
            print(json.dumps({'phase': 'packaging', 'archive': name, 'files': len(group),
                              'source_bytes': sum(x['size'] for x in group)}), flush=True)
            archives[name] = archive_group(out, name, group)
            for item in group:
                require(item['name'] not in mapping, 'Duplicate archive coverage')
                mapping[item['name']] = {'archive': name, 'sha256': item['sha256'], 'size_bytes': item['size']}
            print(json.dumps({'phase': 'archive_complete', 'archive': name, **archives[name]}), flush=True)
        require(set(mapping) == {x['name'] for x in items}, 'Incomplete source-file archive coverage')
        write_json_new(out / 'FILES_BY_ARCHIVE.json', mapping)
        write_json_new(out / 'ARCHIVES_SHA256.json', archives)
        record = {
            'complete': True, 'scope': 'lossless_delivery_packaging_only',
            'run_root': str(root), 'plan_sha256': receipt['plan_sha256'],
            'source_manifest_sha256': manifest_sha, 'stage7_sha256': stage7_sha,
            'objects': receipt['objects'], 'valid_targets': receipt['valid_targets'],
            'counts': receipt['counts'], 'total_conditions': receipt['total_conditions'],
            'original_files': len(items), 'coordinate_files': len(coordinate),
            'metadata_files': len(metadata), 'archives': len(archives),
            'all_original_files_covered_exactly_once': True,
            'all_original_sha256_verified_while_writing': True,
            'array_payloads_decoded': False, 'model_or_solver_calls': 0,
            'source_byte_budget_per_archive': SOURCE_BUDGET,
            'compressed_asset_limit_exclusive': ASSET_LIMIT,
            'compression': 'gzip level 1, mtime 0, no filename; stable relative tar headers',
            'finished_utc': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': time.monotonic() - started,
            'failure_policy': 'Retain partial outputs, no automatic retry or overwrite',
        }
        write_json_new(out / 'PACKAGING_RECEIPT.json', record)
        with (out / 'SHA256SUMS').open('x', encoding='ascii') as f:
            for path in sorted(out.iterdir()):
                if path.name != 'SHA256SUMS' and path.is_file():
                    f.write(f'{digest(path)}  {path.name}\n')
            f.flush()
            os.fsync(f.fileno())
        print(json.dumps({'phase': 'complete', 'archives': len(archives), 'source_files': len(items),
                          'output': str(out)}), flush=True)
        return record
    except BaseException as exc:
        # A partially written archive is deliberately preserved and not treated as complete.
        try:
            write_json_new(out / 'FAILED.json', {'complete': False, 'error': repr(exc),
                           'policy': 'Preserved; do not automatically retry, resume or overwrite'})
        except BaseException:
            pass
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--stage7', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    package(a.run_root, a.stage7, a.out)


if __name__ == '__main__':
    main()
