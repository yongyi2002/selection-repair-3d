"""Audit a complete locally regenerated seen-val comparator-4 cache; never solve."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registration', type=Path, required=True)
    p.add_argument('--aws-meta', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    require(not a.output.exists(), 'Refuse to overwrite an audit receipt')
    reg = json.loads(a.registration.read_text())
    root = Path(reg['output'])
    meta_path = root / 'soft_meta.json'
    require(meta_path.is_file(), 'Complete b_soft metadata is required before any output audit')
    meta = json.loads(meta_path.read_text())
    cfg = json.loads(Path(reg['config_file']).read_text())
    require(sha(reg['config_file']) == reg['config_sha256'], 'Config changed after registration')
    for filename, expected in reg['source_sha256'].items():
        require(sha(filename) == expected, 'Source changed: ' + filename)
    require(meta['schema'] == 'srepair_b_soft_arap_v1' and meta['split'] == 'val', 'Wrong cache schema/split')
    require(meta['objects'] == reg['objects'] and len(meta['objects']) == 55, 'Incorrect exact seen-val population')
    require((meta['lambda_h'], meta['lambda_a'], meta['freeze_sha256'], meta['data_seed']) ==
            (100, 1, reg['freeze_sha256'], 0), 'Wrong frozen lambda or data seed')
    require(sha(cfg['lambda_freeze']) == reg['freeze_sha256'], 'Actual FREEZE bytes changed')
    for name, expected in meta['code_sha256'].items():
        require(sha(Path('src/srepair/edit') / name) == expected, 'Cache producer source mismatch: ' + name)
    require(sha(Path(cfg['val_references']) / 'FILES_SHA256.json') == reg['expected_reference_files_sha256'], 'Reference manifest changed')
    require(sha(cfg['manifest']) == reg['expected_original_manifest_sha256'], 'Canonical manifest changed')
    expected_files = {oid: {f'seed{s}/target_{t:04d}.npz' for t in reg['valid_targets'][oid]
                            for s in reg['expected_repair_seeds']} for oid in reg['objects']}
    require(set(meta['files']) == set(expected_files), 'Missing/extra cache object')
    actual = {str(f.relative_to(root)) for f in root.rglob('*') if f.is_file()}
    wanted = {'soft_meta.json'} | {f'{oid}/{name}' for oid, names in expected_files.items() for name in names}
    require(actual == wanted, 'Cache file inventory differs, including temporary/extra files')
    aws = json.loads(a.aws_meta.read_text())
    require(aws['objects'] == meta['objects'] and aws['split'] == 'val', 'AWS metadata population differs')
    for key in ('schema', 'lambda_h', 'lambda_a', 'freeze_sha256', 'data_seed', 'code_sha256'):
        require(aws[key] == meta[key], 'AWS logical producer field differs: ' + key)
    files, matched, drags_checked, max_control = {}, 0, 0, 0.
    for oid in reg['objects']:
        require(set(meta['files'][oid]) == expected_files[oid], 'Missing/extra target/seed ' + oid)
        require(set(aws['files'][oid]) == expected_files[oid], 'AWS target/seed inventory differs ' + oid)
        points_path = Path(cfg['objects']) / oid / 'points.npy'
        points = np.load(points_path, allow_pickle=False).astype(np.float64)
        require(points.shape == (2048, 3), 'Wrong point shape')
        refs = {}
        for target in reg['valid_targets'][oid]:
            ref_path = Path(cfg['val_references']) / 'objects' / oid / f'target_{target:04d}.npz'
            with np.load(ref_path, allow_pickle=False) as z:
                controls = z['control_indices'].copy()
                drag = z['drags'].copy()
            require(drag.shape == (16, 3) and np.isfinite(drag).all(), 'Invalid registered drags')
            refs[target] = controls, drag
        for name in sorted(expected_files[oid]):
            path = root / oid / name
            h = sha(path)
            require(h == meta['files'][oid][name], 'Actual cache SHA mismatch ' + oid + '/' + name)
            with np.load(path, allow_pickle=False) as z:
                require(z.files == ['positions'], 'Unexpected NPZ keys')
                positions = z['positions']
            require(positions.shape == (16, 2048, 3) and positions.dtype == np.float64, 'Wrong cache array shape/dtype')
            require(np.isfinite(positions).all(), 'Nonfinite cache positions')
            target = int(Path(name).stem.split('_')[1])
            controls, drag = refs[target]
            wanted_controls = points[controls][None, :, :] + drag[:, None, :]
            actual_controls = positions[:, controls, :]
            err = float(np.max(np.abs(actual_controls - wanted_controls)))
            max_control = max(max_control, err)
            require(np.array_equal(actual_controls, wanted_controls), 'Hard controls not exact')
            same = h == aws['files'][oid][name]
            matched += int(same)
            files[f'{oid}/{name}'] = {
                'file_sha256': h,
                'positions_array_sha256': hashlib.sha256(positions.tobytes(order='C')).hexdigest(),
                'matches_original_AWS_declared_file_sha256': same,
                'maximum_absolute_control_coordinate_error': err,
            }
            drags_checked += 16
    require(len(files) == 1377 and drags_checked == 22032, 'Incomplete cache count')
    # Input identities are checked again after output inspection, without fitting or solving.
    plan = json.loads(Path(reg['lambda_plan']).read_text())
    for path, expected in plan['file_bindings'].items():
        require(sha(path) == expected, 'Canonical input changed during cache computation: ' + path)
    receipt = {
        'schema': 'c_comparator4_complete_seen_val_cache_audit_v1', 'complete': True,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'registration_sha256': sha(a.registration), 'audit_script_sha256': sha(Path(__file__)),
        'cache_meta_sha256': sha(meta_path), 'original_AWS_cache_meta_sha256': sha(a.aws_meta),
        'exact_objects': reg['objects'], 'objects': 55, 'valid_targets': 459,
        'repair_seeds': [0, 1, 2], 'output_files': len(files), 'drag_arrays_checked': drags_checked,
        'maximum_absolute_control_coordinate_error': max_control,
        'original_AWS_declared_file_hashes_matching': matched,
        'original_AWS_declared_file_hashes_different': len(files) - matched,
        'original_AWS_coordinate_arrays_available': False,
        'original_AWS_coordinate_max_or_RMS_error_computable': False,
        'source_settings_input_byte_checks_pass': True,
        'lambda_reselected': False, 'network_training_or_inference': False,
        'original_test_or_new_heldout_arrays_accessed': False,
        'interpretation': 'New pinned-version local comparator cache with identical logical inputs and source. '
                          'SHA differences from AWS do not yield coordinate maximum/RMS errors without original arrays. '
                          'The scope is val-only cache construction and inspection, not another lambda selection.',
        'files': files,
    }
    a.output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: receipt[k] for k in ('complete', 'objects', 'valid_targets', 'output_files',
                      'drag_arrays_checked', 'maximum_absolute_control_coordinate_error',
                      'original_AWS_declared_file_hashes_matching', 'original_AWS_declared_file_hashes_different')}))


if __name__ == '__main__':
    main()
