#!/usr/bin/env python3
"""Independent completed-output audit, stdlib only; no inference or rescoring.

Run only after BOTH replay_A/RESULT.json and replay_B/RESULT.json are complete.
Reads completed metrics, byte hashes and coordinate NPZ headers/index arrays.
No model, solver, production metric, bootstrap, or held-out arrays are run/read.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parent.parent
REGISTRATION = HERE / 'REGISTRATION.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def need(value, message):
    if not value:
        raise AssertionError(message)


def key(row):
    return (row['object_id'], row['target_id'], row['repair_seed'], row['drag_index'])


def read_npy_header(file):
    need(file.read(6) == b'\x93NUMPY', 'Bad NPY magic')
    version = tuple(file.read(2))
    need(version in ((1, 0), (2, 0), (3, 0)), f'Unsupported NPY version {version}')
    width, fmt = (2, '<H') if version == (1, 0) else (4, '<I')
    length = struct.unpack(fmt, file.read(width))[0]
    header = ast.literal_eval(file.read(length).decode('utf-8' if version == (3, 0) else 'latin1'))
    need(set(header) == {'descr', 'fortran_order', 'shape'}, 'Unexpected NPY header fields')
    return header, 8 + width + length


def coordinate_header_audit(path, valid_targets):
    count = len(valid_targets) * 3
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        need(names == {'raw_positions.npy', 'clamped_positions.npy', 'target_ids.npy', 'repair_seeds.npy'}, f'Coordinate fields differ: {path}')
        need(len(archive.namelist()) == 4, f'Duplicated ZIP member: {path}')
        result = {}
        for name in sorted(names):
            with archive.open(name) as f:
                header, nheader = read_npy_header(f)
                need(header['fortran_order'] is False, f'Unexpected coordinate layout: {path}:{name}')
                if name.endswith('positions.npy'):
                    shape = (count, 16, 2048, 3)
                    need(header['descr'] in ('<f8', '>f8', '=f8'), f'Expected float64: {path}:{name}')
                else:
                    shape = (count,)
                    need(header['descr'] in ('<i8', '>i8', '=i8'), f'Expected int64 indices: {path}:{name}')
                    endian = '>' if header['descr'].startswith('>') else '<'
                    body = f.read()
                    need(len(body) == count * 8, f'Index length differs: {path}:{name}')
                    values = list(struct.unpack(endian + str(count) + 'q', body))
                    expected = [t for t in valid_targets for _ in range(3)] if name == 'target_ids.npy' else [0, 1, 2] * len(valid_targets)
                    need(values == expected, f'Target/repair ordering differs: {path}:{name}')
                need(header['shape'] == shape, f'Coordinate shape differs: {path}:{name}')
                need(archive.getinfo(name).file_size == nheader + math.prod(shape) * 8, f'NPY byte length differs: {path}:{name}')
                result[name] = {'shape': shape, 'dtype': header['descr'], 'uncompressed_bytes': archive.getinfo(name).file_size}
        return result


def audit():
    pre = load(REGISTRATION)
    need(sha(Path(__file__)) == pre['audit_script_sha256'], 'Audit script differs from registration')
    # Fail closed before inspecting result rows or hashing large coordinate files.
    for network in ('A', 'B'):
        p = ROOT / f'replay_{network}' / 'RESULT.json'
        need(p.is_file(), f'{network} has not completed')
        need(load(p).get('complete') is True, f'{network} is incomplete')
    package_receipt = ROOT / 'package_audit/package_audit.json'
    package = load(package_receipt)
    original_file_manifest_path = ROOT / 'download/FILES_SHA256.json'
    need(sha(original_file_manifest_path) == package['files_manifest_sha256'], 'Original package leaf manifest changed')
    original_file_manifest = load(original_file_manifest_path)
    cp_manifest = load(ROOT / 'package_audit/selected_checkpoints.json')
    selected = {(v['network'], v['editing_seed']): v for v in cp_manifest['selected_checkpoints']}
    need(len(selected) == 6, 'Selected checkpoint manifest is not six states')
    need(sha(package_receipt) == pre['package_audit_sha256'], 'Independent package receipt changed')
    need(sha(ROOT / 'package_audit/selected_checkpoints.json') == pre['selected_checkpoint_manifest_sha256'], 'Selected checkpoint manifest changed')
    need(sha(ROOT / 'replay_config.json') == pre['replay_config_sha256'], 'Replay config changed')
    for name, expected in package['source_code_sha256'].items():
        need(sha(REPO / name) == expected, f'Original frozen source changed: {name}')
    plan_path = Path(pre['bound_plan'])
    need(sha(plan_path) == pre['bound_plan_file_sha256'], 'Accepted original input plan changed')
    plan = load(plan_path)
    need(plan['plan_sha256'] == pre['bound_plan_registered_sha256'], 'Accepted original plan identity differs')
    expected_targets = {o['object_id']: o['valid_targets'] for o in plan['objects']}
    need(len(expected_targets) == 55 and sum(map(len, expected_targets.values())) == 459, 'Plan population differs')
    need(len(plan['file_bindings']) == 1148, 'Input byte-binding count differs')
    # Hashing is byte integrity only: never load these arrays or evaluate geometry.
    for path, expected in plan['file_bindings'].items():
        need(sha(path) == expected, f'Input byte binding changed: {path}')
    config = load(ROOT / 'replay_config.json')
    manifest = load(config['manifest'])
    # The accepted plan supplies the exact manifest format/path mapping; metadata
    # here is hashed above and no original-test object body is ever opened.
    need(bool(manifest), 'Manifest metadata is empty')
    cache_receipt_path = ROOT / 'C4_CACHE_VALIDATION.json'
    completion_path = ROOT / 'PRECOMPUTE_COMPLETION.json'
    cache_meta_path = Path(config['soft_val']) / 'soft_meta.json'
    need(sha(cache_receipt_path) == pre['cache_validation_receipt_sha256'], 'Pre-forward cache validation receipt changed')
    need(sha(completion_path) == pre['cache_completion_receipt_sha256'], 'Pre-forward cache completion receipt changed')
    need(sha(cache_meta_path) == pre['cache_metadata_sha256'], 'Pre-forward cache metadata changed')
    cache_receipt, cache_meta = load(cache_receipt_path), load(cache_meta_path)
    need(cache_receipt['complete'] is True and cache_receipt['source_settings_input_byte_checks_pass'] is True, 'Cache validation was not complete')
    need(cache_receipt['cache_meta_sha256'] == pre['cache_metadata_sha256'], 'Cache receipt does not bind cache metadata')
    cache_files = {f'{oid}/{name}': digest for oid, files in cache_meta['files'].items() for name, digest in files.items()}
    need(len(cache_files) == 1377 and set(cache_files) == set(cache_receipt['files']), 'Cache receipt/body inventory differs')
    actual_cache_files = {str(p.relative_to(Path(config['soft_val']))) for p in Path(config['soft_val']).rglob('*.npz')}
    need(set(cache_files) == actual_cache_files, 'Cache filesystem inventory differs')
    for relative, expected in cache_files.items():
        need(cache_receipt['files'][relative]['file_sha256'] == expected, f'Cache producer/auditor manifest differs: {relative}')
        need(sha(Path(config['soft_val']) / relative) == expected, f'Cache body changed after pre-forward audit: {relative}')
    source_commit = pre['replay_source_commit']
    all_coordinate_sha = {}
    phases = {}
    result_identities = {}
    for network in ('A', 'B'):
        phase = ROOT / f'replay_{network}'
        reg = load(phase / 'REGISTRATION.json')
        result = load(phase / 'RESULT.json')
        need(sha(phase / 'REGISTRATION.json') == pre['replay_registration_sha256'][network], f'{network} registration changed')
        need(reg['metric_absolute_tolerance'] == pre['metric_absolute_tolerance'] == 1e-5, 'Original tolerance changed')
        need(reg['batched_vs_frozen_metric_tolerance'] == 1e-12 and reg['native_sample_tolerance'] == 0, 'Formula/repeat tolerance changed')
        need(reg['config_sha256'] == pre['replay_config_sha256'], 'Replay config binding differs')
        need(reg['bound_input_plan_sha256'] == pre['bound_plan_file_sha256'], 'Replay input plan binding differs')
        need(reg['input_bindings_verified'] == 1148, 'Recorded input binding count differs')
        need(reg['independent_package_audit_sha256'] == pre['package_audit_sha256'], 'Package audit binding differs')
        need(reg['objects'] == sorted(expected_targets) and reg['valid_targets'] == expected_targets, 'Replay population differs')
        need(reg['original_AWS_coordinate_reference_available'] is False and reg['original_AWS_coordinate_max_and_RMS'] is None, 'Registration original-coordinate claim is invalid')
        for path, expected in reg['sources'].items():
            need(sha(path) == expected, f'Replay source bytes changed: {path}')
            relative = str(Path(path).relative_to(REPO))
            blob = subprocess.check_output(['git', 'show', f'{source_commit}:{relative}'], cwd=REPO)
            need(hashlib.sha256(blob).hexdigest() == expected, f'Replay source not bound to Git: {relative}')
        need(result['original_AWS_coordinates_comparison_available'] is False, 'Original AWS comparison must remain unavailable')
        need(result['strict_original_coordinate_replay_admission'] is False, 'Strict coordinate admission must remain false')
        need(result['original_coordinate_maximum_error'] is None and result['original_coordinate_RMS_error'] is None, 'Absent original coordinate errors must remain null')
        need(result['independent_metric_checks'] == 459 * 3 * 3, 'Recorded formula-check count differs')
        need(str(result['environment']['torch']).split('+')[0] == '2.5.1' and result['environment']['numpy'] == '1.26.4', 'Replay numerical package versions differ')
        expected_keys = {(o, t, r, d) for o, targets in expected_targets.items() for t in targets for r in range(3) for d in range(16)}
        expected_runs = {f'{network}_seed{s}' for s in (0, 1, 2)}
        need(set(reg['checkpoints']) == expected_runs == set(result['summaries']), 'Registered/result checkpoint inventory differs')
        per_checkpoint = {}
        for seed in (0, 1, 2):
            name = f'{network}_seed{seed}'
            state = reg['checkpoints'][name]
            original = selected[(network, seed)]
            need(state['checkpoint_path'] == original['path'] and state['checkpoint_sha256'] == original['sha256'], f'Selected state differs: {name}')
            need(sha(state['checkpoint_path']) == original['sha256'], f'Checkpoint bytes differ: {name}')
            need(state['network'] == network and state['seed'] == seed and state['source_commit'] == pre['training_source_commit'], f'Checkpoint roles differ: {name}')
            original_rows_path = Path(state['checkpoint_path']).parent / 'val_rows.json'
            original_relative = str(original_rows_path.relative_to(ROOT / 'extracted/edit_runs'))
            need(sha(original_rows_path) == original_file_manifest[original_relative], f'Original AWS row bytes changed: {name}')
            fresh_rows_path = phase / name / 'val_rows.json'
            old_rows = load(original_rows_path)
            new_rows = load(fresh_rows_path)
            need(len(old_rows) == len(new_rows) == 22032, f'Checkpoint row count differs: {name}')
            old = {key(r): r for r in old_rows}
            new = {key(r): r for r in new_rows}
            need(len(old) == len(new) == 22032 and set(old) == set(new) == expected_keys, f'Checkpoint row coverage differs: {name}')
            errors = {}
            for k in sorted(expected_keys):
                a, b = old[k], new[k]
                need(a['editing_seed'] == b['editing_seed'] == seed and a['category'] == b['category'], f'Row seed/category changed: {name}:{k}')
                need(set(a['metrics']) == set(b['metrics']), f'Metric fields differ: {name}:{k}')
                for metric, value in b['metrics'].items():
                    need(math.isfinite(value) and math.isfinite(a['metrics'][metric]), f'Nonfinite metric: {name}:{metric}')
                    errors.setdefault(metric, []).append(abs(value - a['metrics'][metric]))
            summary = result['summaries'][name]
            for k, v in state.items():
                need(summary[k] == v, f'Result checkpoint metadata differs: {name}:{k}')
            comparisons = {}
            for metric, values in errors.items():
                v = {'maximum_absolute_error': max(values), 'RMS_error': math.sqrt(math.fsum(x*x for x in values) / len(values)), 'rows': len(values)}
                recorded = summary['metric_comparison_with_archived_AWS'][metric]
                need(v['rows'] == recorded['rows'], f'Comparison count differs: {name}:{metric}')
                for field in ('maximum_absolute_error', 'RMS_error'):
                    need(math.isclose(v[field], recorded[field], rel_tol=1e-12, abs_tol=1e-15), f'Comparison statistic differs: {name}:{metric}:{field}')
                comparisons[metric] = v
            need(set(comparisons) == set(summary['metric_comparison_with_archived_AWS']), f'Comparison metric inventory differs: {name}')
            passed = all(v['maximum_absolute_error'] <= 1e-5 for v in comparisons.values())
            need(summary['metric_tolerance_passed'] is passed, f'Numerical pass declaration differs: {name}')
            repeat = summary['same_host_repeat']
            need(repeat['maximum_normalized_error'] == repeat['RMS_normalized_error'] == 0, f'Same-host repeat changed: {name}')
            per_checkpoint[name] = {'checkpoint_sha256': original['sha256'], 'original_rows_sha256': sha(original_rows_path),
                'replayed_rows_sha256': sha(fresh_rows_path), 'rows': 22032, 'objects': 55, 'targets': 459,
                'repair_seeds': [0, 1, 2], 'drags': 16, 'metric_tolerance_passed': passed,
                'independent_metric_comparison': comparisons}
        coordinate_manifest = result['coordinate_output_files_sha256']
        expected_coordinate_paths = {f'coordinates/{name}/{oid}.npz' for name in expected_runs for oid in expected_targets}
        need(set(coordinate_manifest) == expected_coordinate_paths and len(coordinate_manifest) == 165, f'Coordinate manifest coverage differs: {network}')
        actual_paths = {str(p.relative_to(phase)) for p in (phase / 'coordinates').rglob('*') if p.is_file()}
        need(actual_paths == expected_coordinate_paths, f'Coordinate filesystem inventory differs: {network}')
        coordinate_headers = {}
        for relative, expected in sorted(coordinate_manifest.items()):
            path = phase / relative
            need(sha(path) == expected, f'Coordinate bytes differ: {path}')
            oid = path.stem
            coordinate_headers[relative] = coordinate_header_audit(path, expected_targets[oid])
            all_coordinate_sha[f'replay_{network}/{relative}'] = expected
        phases[network] = {'registration_sha256': sha(phase / 'REGISTRATION.json'), 'result_sha256': sha(phase / 'RESULT.json'),
            'checkpoints': per_checkpoint, 'coordinate_file_count': len(coordinate_manifest),
            'coordinate_headers': coordinate_headers, 'environment': result['environment'],
            'strict_original_coordinate_replay_admission': False}
        result_identities[network] = sha(phase / 'RESULT.json')
    need(len(all_coordinate_sha) == 330, 'Combined coordinate file inventory differs')
    result = {'schema': 'srepair_c_independent_completed_editor_replay_audit_v1',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'complete': True,
        'integrity_status': 'PASS', 'audit_registration_sha256': sha(REGISTRATION),
        'audit_script_sha256': sha(Path(__file__)), 'replay_source_commit': pre['replay_source_commit'],
        'input_bindings_byte_hashes_verified': 1148, 'checkpoint_count': 6,
        'pre_forward_cache_validation_receipt_sha256': pre['cache_validation_receipt_sha256'],
        'pre_forward_cache_completion_receipt_sha256': pre['cache_completion_receipt_sha256'],
        'pre_forward_cache_metadata_sha256': pre['cache_metadata_sha256'],
        'pre_forward_cache_bodies_byte_hashes_verified': len(cache_files),
        'rows_per_checkpoint': 22032, 'total_metric_rows': 132192, 'coordinate_files': 330,
        'phases': phases, 'coordinate_files_sha256': all_coordinate_sha,
        'metric_tolerance_passed_all_six': all(x['metric_tolerance_passed'] for p in phases.values() for x in p['checkpoints'].values()),
        'strict_original_coordinate_replay_admission': False,
        'original_AWS_coordinate_maximum_error': None, 'original_AWS_coordinate_RMS_error': None,
        'scope': 'Completed JSON/byte-integrity audit only; no model/solver forward, GT metric recomputation, new statistics, bootstrap or held-out data.',
        'limitations': ['Fresh C coordinate files are integrity-checked exports, not original AWS references.',
            'Formula-check and same-host-repeat claims are verified as recorded diagnostics; this audit does not rerun them.',
            'Metric replay agreement and artifact integrity do not imply quality-guard success or authorize held-out evaluation.']}
    # Do not permit a concurrent overwrite to be silently audited.
    for network in ('A', 'B'):
        need(sha(ROOT / f'replay_{network}' / 'RESULT.json') == result_identities[network], 'Result changed during audit')
    output = HERE / 'completed_replay_integrity_receipt.json'
    tmp = output.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    tmp.replace(output)
    print(json.dumps({'integrity_status': 'PASS', 'metric_tolerance_passed_all_six': result['metric_tolerance_passed_all_six'],
        'strict_original_coordinate_replay_admission': False, 'receipt': str(output), 'receipt_sha256': sha(output)}, indent=2))


if __name__ == '__main__':
    audit()
