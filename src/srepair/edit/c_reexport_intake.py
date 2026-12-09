"""Audit a fixed-checkpoint seen-val coordinate re-export before array comparison.

Only standard-library code and NumPy are imported. This does not run a network,
solver, scorer, training, or held-out inference. Metric comparison uses saved
JSON values. Reference NPZs are opened only for controls and drag vectors.

The exporter calls Python numeric equality ``bitwise``; this intake deliberately
records it as exact numerical equality, not an IEEE byte-equality claim.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess

import numpy as np

PLAN_ID = '230ab9e9f7d15aa391b26a026533faeb830254a802c19785a59bef3ce02d7caf'
TRAIN_COMMIT = '1a6454542c22208984288db32b73d6579edff4f5'
EXPORT_COMMIT = '6f49c94'
MANIFEST_SHA = '70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b'
PCA_SHA = '4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913'
VAL_REFERENCE_SHA = 'fe3d6753d5a8ef5c819205c7d092cd6241ff6b43db13bdbaa68eba6cec4ce553'
FREEZE_SHA = 'e66e32f2795c139fc0c5c03b7d720034226ca0192b0071ea7a7c8bd6e53ae382'
KEYS = tuple(f'{n}_seed{s}' for n in 'AB' for s in range(3))
METRICS = frozenset(('balanced_error', 'target_error', 'background_error', 'completion',
                    'completion_deviation', 'far_background_displacement', 'local_distortion',
                    'control_error', 'control_error_max', 'raw_control_error', 'raw_control_error_max'))


class IntakeError(ValueError):
    """An identity, integrity, coverage or declared-statistic check failed."""


def require(value, message):
    if not value:
        raise IntakeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _unique_pairs(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, f'Duplicate JSON key: {k}')
        out[k] = v
    return out


def load(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=_unique_pairs,
                      parse_constant=lambda s: (_ for _ in ()).throw(IntakeError(f'Nonfinite JSON constant: {s}')))


def binding(path):
    p = Path(path).resolve()
    return {'path': str(p), 'sha256': sha(p)}


def safe_relative(name):
    require(isinstance(name, str) and name and '\\' not in name, f'Invalid relative path: {name!r}')
    p = PurePosixPath(name)
    require(not p.is_absolute() and all(x not in ('', '.', '..') for x in name.split('/')),
            f'Unsafe relative path: {name!r}')
    require(str(p) == name, f'Noncanonical relative path: {name!r}')
    return p


def audit_payload(root):
    """Reject links, unregistered files and unsafe/duplicate manifest paths."""
    root = Path(root).resolve()
    index = load(root / 'FILES_SHA256.json')
    require(isinstance(index, dict) and index, 'Empty or invalid file manifest')
    require('FILES_SHA256.json' not in index, 'File manifest must not hash itself')
    allowed_meta = {'export_receipt.json', 'constraints.json', 'metric_comparison.json'}
    for rel, digest in index.items():
        safe_relative(rel)
        require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), f'Invalid digest: {rel}')
        require(rel in allowed_meta or re.fullmatch(r'packing/part_\d+\.txt', rel)
                or re.fullmatch(r'metrics/[AB]_seed[012]\.json', rel)
                or re.fullmatch(r'coordinates/[AB]_seed[012]/[a-zA-Z0-9_-]+\.npz', rel),
                f'Unexpected registered payload: {rel}')
    found = set()
    for p in root.rglob('*'):
        require(not p.is_symlink(), f'Symlink is not a payload: {p}')
        if p.is_file():
            found.add(p.relative_to(root).as_posix())
    require(found == set(index) | {'FILES_SHA256.json'},
            f'Unregistered/missing files: extra={sorted(found-set(index)-{"FILES_SHA256.json"})}, '
            f'missing={sorted(set(index)-found)}')
    for rel, digest in index.items():
        require(sha(root / rel) == digest, f'Payload SHA-256 mismatch: {rel}')
    require(allowed_meta <= set(index), 'Missing required metadata')
    return index


def checked_bound_file(path, plan):
    path = Path(path).resolve()
    require(str(path) in plan['file_bindings'], f'File not bound in accepted plan: {path}')
    require(sha(path) == plan['file_bindings'][str(path)], f'Accepted input changed: {path}')
    return path


def canonical_constraints(plan):
    """Read only original seen-val points and reference control/drag arrays."""
    objects = plan['objects']
    require(len(objects) == 55 and len({x['object_id'] for x in objects}) == 55,
            'Expected exactly 55 distinct original seen-val objects')
    require(sum(len(x['valid_targets']) for x in objects) == 459, 'Expected 459 common-valid targets')
    result = {}
    for obj in objects:
        oid, targets = obj['object_id'], obj['valid_targets']
        require(targets == sorted(set(targets)) and all(type(t) is int for t in targets), f'Invalid target IDs: {oid}')
        points_path = checked_bound_file(Path(plan['objects_root']) / oid / 'points.npy', plan)
        x = np.load(points_path, allow_pickle=False).astype(np.float64)
        require(x.shape == (2048, 3) and np.isfinite(x).all(), f'Invalid canonical points: {oid}')
        h = float(np.ptp(x[:, 1])); require(h > 0, f'Nonpositive height: {oid}')
        audit_path = checked_bound_file(obj['reference_audit_path'], plan)
        audit = load(audit_path)
        require([t['target_index'] for t in audit['targets'] if t['valid']] == targets,
                f'Reference audit validity differs: {oid}')
        # The plan fixes common validity; do not invent per-method exclusions.
        tg = {}
        for t in targets:
            ref = checked_bound_file(Path(plan['reference_root']) / 'objects' / oid / f'target_{t:04d}.npz', plan)
            with np.load(ref, allow_pickle=False) as z:
                controls, drags = z['control_indices'], z['drags']
            require(controls.ndim == 1 and len(controls) and np.issubdtype(controls.dtype, np.integer), f'Invalid controls: {oid}/{t}')
            require(len(np.unique(controls)) == len(controls) and ((0 <= controls) & (controls < 2048)).all(), f'Invalid controls: {oid}/{t}')
            require(drags.shape == (16, 3) and np.isfinite(drags).all() and (np.linalg.norm(drags, axis=1) > 0).all(), f'Invalid drags: {oid}/{t}')
            tg[str(t)] = {'control_indices': controls.tolist(), 'drags': drags.tolist()}
        # audit.json is authenticated by the accepted plan even though only
        # canonical valid_targets drive this audit (the source schema may evolve).
        result[oid] = {'category': obj['category'], 'points_npy_sha256': sha(points_path),
                       'points': 2048, 'object_height': h, 'valid_targets': targets, 'targets': tg,
                       'points_path': str(points_path), 'audit_path': str(audit_path), 'audit_keys': sorted(audit)}
    return result


def check_constraints(incoming, canonical):
    require(set(incoming) == set(canonical), 'Constraint object IDs differ from original seen-val')
    for oid, expected in canonical.items():
        got = incoming[oid]
        for name in ('category', 'points_npy_sha256', 'points', 'valid_targets'):
            require(got.get(name) == expected[name], f'Constraint mismatch {oid}/{name}')
        require(got.get('object_height') == expected['object_height'], f'Object height differs: {oid}')
        require(set(got['targets']) == set(expected['targets']), f'Constraint target IDs differ: {oid}')
        for t, constraints in expected['targets'].items():
            require(got['targets'][t]['control_indices'] == constraints['control_indices'], f'Control order differs: {oid}/{t}')
            require(np.array_equal(np.asarray(got['targets'][t]['drags'], np.float64), np.asarray(constraints['drags'], np.float64)),
                    f'Drag vectors differ: {oid}/{t}')


def metric_rows(rows, objects, editing_seed):
    """Validate full case coverage and return an unambiguous keyed metric map."""
    expected = {(oid, t, r, d) for oid, o in objects.items() for t in o['valid_targets']
                for r in (0, 1, 2) for d in range(16)}
    require(isinstance(rows, list) and len(rows) == len(expected), 'Metric row count differs')
    keyed = {}
    for row in rows:
        for name in ('target_id', 'repair_seed', 'editing_seed', 'drag_index'):
            require(type(row[name]) is int, f'Noninteger row identity: {name}')
        k = (row['object_id'], row['target_id'], row['repair_seed'], row['drag_index'])
        require(k in expected and k not in keyed, f'Unknown or duplicated metric key: {k}')
        require(row['category'] == objects[k[0]]['category'] and row['editing_seed'] == editing_seed,
                f'Category/editing seed differs: {k}')
        m = row['metrics']; require(set(m) == METRICS, f'Metric names differ: {k}')
        require(all(type(v) in (int, float) and math.isfinite(v) for v in m.values()), f'Invalid metric value: {k}')
        keyed[k] = m
    require(set(keyed) == expected, 'Metric key coverage differs')
    return keyed


def compare_metric_rows(rows, archived, objects, editing_seed):
    new, old = metric_rows(rows, objects, editing_seed), metric_rows(archived, objects, editing_seed)
    stats = {}
    for metric in sorted(METRICS):
        diffs = [abs(m[metric] - old[k][metric]) for k, m in new.items()]
        not_exact = sum(m[metric] != old[k][metric] for k, m in new.items())
        stats[metric] = {'max_abs_difference': max(diffs),
                         'rms_difference': math.sqrt(math.fsum(x*x for x in diffs) / len(diffs)),
                         'count': len(diffs), 'not_bitwise': not_exact, 'bitwise_identical': not not_exact}
    return stats


def check_declared_stats(declared, actual):
    require(set(declared) == set(actual), 'Declared metric statistic names differ')
    for m, got in actual.items():
        for name in ('count', 'not_bitwise', 'bitwise_identical'):
            require(type(declared[m][name]) is type(got[name]) and declared[m][name] == got[name], f'Declared {m}/{name} differs')
        for name in ('max_abs_difference', 'rms_difference'):
            require(math.isfinite(declared[m][name]) and math.isclose(declared[m][name], got[name], rel_tol=1e-12, abs_tol=1e-18),
                    f'Declared {m}/{name} differs')


def git_blob(repo, spec):
    return subprocess.check_output(['git', '-C', str(repo), 'show', spec])


def audit(aws_root, c_replay_root, plan_path):
    aws, croot, plan_path = Path(aws_root).resolve(), Path(c_replay_root).resolve(), Path(plan_path).resolve()
    index = audit_payload(aws)  # Byte-integrity failure stops before model/reference interpretation.
    plan = load(plan_path)
    core = {k: v for k, v in plan.items() if k != 'plan_sha256'}
    digest = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    require(plan['plan_sha256'] == digest == PLAN_ID, 'Wrong or modified accepted seen-val plan')
    require(plan['repair_seeds'] == [0, 1, 2] and plan['drag_indices'] == list(range(16)), 'Changed plan axes')
    for path in plan['file_bindings']:
        checked_bound_file(path, plan)
    require(plan['manifest_sha256'] == sha(plan['manifest']) == MANIFEST_SHA, 'Canonical manifest identity differs')
    for path in plan['run_paths'].values():
        require(sha(Path(path) / 'pca.npz') == PCA_SHA, 'Canonical repair PCA identity differs')
    canonical = canonical_constraints(plan)
    constraints_path = aws / 'constraints.json'; cons = load(constraints_path)
    require('not the outputs' in cons['label'], 'Coordinate provenance label missing')
    check_constraints(cons['objects'], canonical)
    receipt = load(aws / 'export_receipt.json')
    require('not the outputs' in receipt['label'], 'Receipt lacks re-export provenance')
    require(receipt['smoke'] is False and receipt['remap'] == [] and receipt['val_limit'] == 0, 'Only complete production re-export accepted')
    repo = Path(__file__).resolve().parents[3]
    export_commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', EXPORT_COMMIT], text=True).strip()
    require(receipt['commit'] == export_commit, 'Export commit is not the announced commit')
    require(receipt['script_sha256'] == hashlib.sha256(git_blob(repo, f'{export_commit}:scripts/b_edit/export_coordinates.py')).hexdigest(), 'Export script SHA differs')
    require(receipt['training_commit'] == [TRAIN_COMMIT], 'Training commit differs')
    inputs = receipt['inputs']
    for name, expected in [('manifest_sha256', MANIFEST_SHA), ('pca_sha256', PCA_SHA), ('val_reference_files_sha256', VAL_REFERENCE_SHA)]:
        require(inputs[name] == expected, f'Input binding differs: {name}')
    require(inputs['heldout_or_test_read'] is False, 'Receipt reports test/heldout read')
    soft = receipt['soft_val_check']
    for name, expected in [('files_checked', 1377), ('files_mismatched', 0), ('equals_archived_soft_val_meta', True),
                           ('lambda_h', 100.), ('lambda_a', 1.), ('freeze_sha256', FREEZE_SHA), ('data_seed', 0)]:
        require(soft[name] == expected and (type(expected) is not bool or soft[name] is expected), f'Original cache check differs: {name}')
    runs_root = croot / 'extracted/edit_runs'
    require(soft['soft_meta_sha256'] == sha(runs_root / 'soft_val_meta.json'), 'Original soft meta identity differs')
    require(receipt['selection_sha256'] == sha(runs_root / 'selection.json'), 'Selection identity differs')
    require(receipt['versions'] == {'torch': '2.5.1+cpu', 'numpy': '1.26.4'}, 'Runtime versions differ')
    pip = dict(line.split('==', 1) for line in receipt['host']['pip_freeze'] if '==' in line)
    require(pip.get('scipy') == '1.15.3', 'SciPy runtime version differs')
    selected_path = croot / 'package_audit/selected_checkpoints.json'
    selected = load(selected_path); package_path = croot / 'package_audit/package_audit.json'; package = load(package_path)
    require(selected['source_commit'] == package['source_commit'] == TRAIN_COMMIT, 'Original package source differs')
    require(package['all_leaf_hashes_match'] is True and package['all_audited_source_files_match_git_and_worktree'] is True,
            'Original package was not accepted')
    original_index = load(croot / 'download/FILES_SHA256.json')
    require(sha(croot / 'download/FILES_SHA256.json') == package['files_manifest_sha256'], 'Original package index changed')
    def original_file(path):
        rel = Path(path).relative_to(runs_root).as_posix()
        require(rel in original_index and sha(path) == original_index[rel], f'Original archived file changed: {rel}')
        return Path(path)
    original_file(runs_root / 'selection.json'); original_file(runs_root / 'soft_val_meta.json')
    cp_items = {f"{x['network']}_seed{x['editing_seed']}": x for x in selected['selected_checkpoints']}
    require(len(selected['selected_checkpoints']) == 6 and set(cp_items) == set(KEYS), 'Selected original checkpoint identities differ')
    require(set(receipt['checkpoints']) == set(receipt['code_equals_training_audit']) == set(receipt['training_host']) == set(KEYS), 'Export checkpoint set differs')
    require(all(v is True for v in receipt['code_equals_training_audit'].values()), 'Export did not match training code')
    summaries = load(aws / 'metric_comparison.json')['checkpoints']
    require(len(summaries) == 6 and {x['key'] for x in summaries} == set(KEYS), 'Metric comparison checkpoint set differs')
    comparisons = {x['key']: x for x in summaries}
    expected_coord = {f'coordinates/{key}/{oid}.npz' for key in KEYS for oid in canonical}
    require({x for x in index if x.startswith('coordinates/')} == expected_coord, 'Coordinate file population differs')
    require({x for x in index if x.startswith('metrics/')} == {f'metrics/{key}.json' for key in KEYS}, 'Metric file population differs')
    packed = []
    for rel in sorted(x for x in index if x.startswith('packing/')):
        packed.extend((aws / rel).read_text().splitlines())
    require(len(packed) == len(expected_coord) and set(packed) == expected_coord, 'Packing lists duplicate or miss coordinate files')
    c_results, checkpoints, metric_report = {}, [], {}
    for net in 'AB':
        result_path = croot / f'replay_{net}/RESULT.json'; reg_path = croot / f'replay_{net}/REGISTRATION.json'
        result, reg = load(result_path), load(reg_path)
        require(result['complete'] is True and reg['bound_input_plan_sha256'] == sha(plan_path), 'Prior C replay incomplete or plan changed')
        require(reg['independent_package_audit_sha256'] == sha(package_path), 'Original C package audit changed')
        require(reg['objects'] == sorted(canonical), 'Prior C object coverage differs')
        expected_c_files = {f'coordinates/{net}_seed{s}/{oid}.npz' for s in range(3) for oid in canonical}
        require(set(result['coordinate_output_files_sha256']) == expected_c_files, 'Prior C coordinate file population differs')
        require(reg['valid_targets'] == {k: v['valid_targets'] for k, v in canonical.items()}, 'Prior C target coverage differs')
        require(set(result['summaries']) == {f'{net}_seed{s}' for s in range(3)}, 'Prior C checkpoint coverage differs')
        c_results[net] = binding(result_path)
        for seed in range(3):
            key = f'{net}_seed{seed}'; item = cp_items[key]
            cp = runs_root / item['relative_path']; run_dir = cp.parent.parent
            cfg_path, old_rows_path, results_path = run_dir / 'config.json', cp.parent / 'val_rows.json', run_dir / 'results.json'
            for path in (cp, cfg_path, old_rows_path, results_path): original_file(path)
            cfg, original_results = load(cfg_path), load(results_path)
            require(cfg['network'] == net and cfg['seed'] == seed and cfg['lr'] == .0003 and cfg['steps'] == 20000, 'Selected config differs')
            require(result['summaries'][key]['source_commit'] == reg['checkpoints'][key]['source_commit'] == TRAIN_COMMIT, 'Prior C source identity differs')
            require(result['summaries'][key]['network'] == reg['checkpoints'][key]['network'] == net
                    and result['summaries'][key]['seed'] == reg['checkpoints'][key]['seed'] == seed, 'Prior C checkpoint seed/network differs')
            require(sha(cp) == item['sha256'] == result['summaries'][key]['checkpoint_sha256'] == reg['checkpoints'][key]['checkpoint_sha256'], 'Original/C checkpoint binding differs')
            original_audit = original_results['audit']
            require(original_audit['commit'] == TRAIN_COMMIT and original_audit['test_or_heldout_read'] is False, 'Original training provenance differs')
            require(original_audit['code_sha256'] == receipt['code_sha256'], f'Training code hashes differ: {key}')
            for rel, h in original_audit['code_sha256'].items():
                source = 'src/srepair/' + (rel if rel.startswith('model/') else 'edit/' + rel)
                require(hashlib.sha256(git_blob(repo, f'{TRAIN_COMMIT}:{source}')).hexdigest() == h, f'Code binding not in trainer git: {source}')
            require(receipt['training_host'][key] == original_audit['host'], f'Original host record differs: {key}')
            # Export stores repair run roots despite the field name ending in dirs.
            require(inputs['repair_val_identity_dirs'] == cfg['repair_runs'], 'Repair run identities differ')
            summary = comparisons[key]; mini = receipt['checkpoints'][key]
            expected_hashes = {'checkpoint_sha256': sha(cp), 'config_sha256': sha(cfg_path), 'val_rows_sha256': sha(old_rows_path)}
            for name, h in expected_hashes.items():
                require(summary[name] == mini[name] == h, f'Re-export {key}/{name} binding differs')
            for name, v in [('rows', 22032), ('updates', 20000), ('covers_all_archived_rows', True)]:
                require(summary[name] == mini[name] == v, f'Re-export {key}/{name} differs')
            require(summary['covers_all_archived_rows'] is True and mini['covers_all_archived_rows'] is True, f'Re-export {key} coverage flag differs')
            require(summary['archived_rows'] == 22032 and summary['unmatched_rows'] == 0 and summary['network'] == net and summary['editing_seed'] == seed,
                    f'Re-export {key} coverage/identity differs')
            stats = compare_metric_rows(load(aws / f'metrics/{key}.json'), load(old_rows_path), canonical, seed)
            check_declared_stats(summary['metrics'], stats)
            exact = all(v['bitwise_identical'] for v in stats.values())
            require(summary['all_metrics_bitwise_identical'] is exact and mini['all_metrics_bitwise_identical'] is exact, f'Declared exactness differs: {key}')
            metric_report[key] = {'archive_exact': exact, 'rows': 22032, 'metrics': stats}
            files = []
            for oid, obj in canonical.items():
                rel = f'coordinates/{key}/{oid}.npz'; c_rel = f'replay_{net}/{rel}'
                require(rel in result['coordinate_output_files_sha256'], f'Prior C coordinate unregistered: {rel}')
                c_sha = sha(croot / c_rel)
                require(c_sha == result['coordinate_output_files_sha256'][rel], f'Prior C coordinate changed: {rel}')
                files.append({'object_id': oid, 'aws_relative_path': rel, 'aws_sha256': index[rel],
                              'c_relative_path': c_rel, 'c_sha256': c_sha, 'target_ids': obj['valid_targets']})
            checkpoints.append({'key': key, 'network': net, 'editing_seed': seed, 'checkpoint_sha256': sha(cp), 'files': files})
    archive_exact = all(x['archive_exact'] for x in metric_report.values())
    return {'schema': 'srepair_c_coordinate_intake_v1', 'schema_version': 1, 'complete': True, 'status': 'complete',
            'created_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'original-seen-val-only',
            'accepted_plan_id': PLAN_ID, 'plan_file_sha256': sha(plan_path),
            'checks': {'point_order_verified': True, 'constraints_verified': True, 'checkpoint_bindings_verified': True,
                       'original_c_coordinate_hashes_verified': True, 'aws_export_hashes_verified': True,
                       'export_metrics_exact_match': archive_exact},
            'bindings': {'constraints': binding(constraints_path), 'selected_checkpoints': binding(selected_path), 'c_results': c_results,
                         'export_receipt': binding(aws / 'export_receipt.json'), 'aws_files_sha256': binding(aws / 'FILES_SHA256.json'),
                         'plan': binding(plan_path), 'original_package_audit': binding(package_path)},
            'objects': {oid: {'points': {'path': o['points_path'], 'sha256': o['points_npy_sha256']}} for oid, o in canonical.items()},
            'checkpoints': checkpoints,
            'expected_population': {'objects': 55, 'valid_targets': 459, 'repair_seeds': [0, 1, 2], 'drag_indices': list(range(16)), 'points': 2048},
            'metrics': {'archive_exact': archive_exact, 'exactness_definition': 'Python numeric equality; exporter label bitwise is not raw IEEE-byte equality', 'checkpoints': metric_report},
            'environment': {'export_host': receipt['host'], 'training_host': receipt['training_host'],
                            'same_host_signature_as_training': receipt['same_host_signature_as_training'],
                            'host_limitation': 'Training host records do not include CPU model or instance identity. platform/machine/Python equality does not prove identical physical CPU.'},
            'provenance': {'reference': 'fixed-checkpoint coordinate re-export, not training-time saved coordinates',
                           'historical_training_outputs_available': False, 'new_model_or_solver_run': False,
                           'heldout_or_test_arrays_read': False, 'coordinate_numeric_comparison_performed': False,
                           'strict_original_coordinate_replay_admission': False}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aws-root', type=Path, required=True)
    p.add_argument('--c-replay-root', type=Path, required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='New JSON receipt file; never overwritten')
    a = p.parse_args()
    require(not a.output.exists(), 'Output receipt already exists; do not overwrite audit evidence')
    try:
        result = audit(a.aws_root, a.c_replay_root, a.plan)
    except (IntakeError, KeyError, TypeError, OSError, ValueError, subprocess.SubprocessError) as e:
        result = {'schema': 'srepair_c_coordinate_intake_v1', 'schema_version': 1, 'complete': False,
                  'status': 'failed', 'error': str(e), 'checkpoints': [],
                  'created_utc': datetime.now(timezone.utc).isoformat(), 'heldout_or_test_arrays_read': False}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'complete': result['complete'], 'status': result['status'], 'output': str(a.output.resolve())}))
    if not result['complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
