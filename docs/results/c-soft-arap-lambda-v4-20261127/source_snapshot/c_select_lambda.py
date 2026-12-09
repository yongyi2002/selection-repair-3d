"""Val-only, hash-bound global soft-ARAP weight selection for revision 4.

``prepare`` creates a metadata-only plan after C accepts A's seen-val reference
package. ``run`` rechecks every binding before opening arrays. Neither command
loads model weights for inference, generates references, or accepts test data.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import re
import time
import traceback


CONFIRMED_COMMIT = 'e8d0b5ad0a122e045c5662857e255edbc63544a2'
CONFIRMED_DECISIONS_SHA = '8f8844c45b8fbcca3c96f9ffcaf64dc2bae3322b302ca23f23fb6e659da8b02d'
MANIFEST_SHA = '70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b'
SOLVER_SHA = 'a6aff08819df3d729abbc6cc2cff64c61ee489d42d371469809b5745a75b701a'
PCA_SHA = '4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913'
FEATURE_SCALE = 10.693102285014964
CHECKPOINT_SHA = {
    0: '96531e6b7230dbae0eed40758ac98863f5fc0458e879e2a6ce995072cc50f287',
    1: 'ad0dde2fe1381056ad6ff53ef76b7e5746fb02fa302ae65d1c58482c784c3d18',
    2: 'b93eaecc9f04bda0b5e6eb08db5b65af48439599c08f644f1f6dd958fa54ac2d',
}
THRESHOLDS = {0: .4, 1: .3, 2: .2}
GRID = tuple((h, a) for h in (1, 10, 100) for a in (1, 10, 100))
REGISTERED_DIRECTIONS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
                         [0, 0, 1], [0, 0, -1], [2 ** -.5, 0, 2 ** -.5],
                         [-2 ** -.5, 0, -2 ** -.5]]
TIE_TOLERANCE = 1e-4
OBJECT_ID = re.compile(r'[0-9a-f]{32}')
HEX_SHA = re.compile(r'[0-9a-f]{64}')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


@dataclass(frozen=True)
class SelectionPolicy:
    """Production constants; a custom policy is a synthetic-test seam, not CLI."""
    manifest_sha256: str = MANIFEST_SHA
    object_count: int = 55
    point_count: int = 2048
    confirmed_commit: str = CONFIRMED_COMMIT
    confirmed_decisions_sha256: str = CONFIRMED_DECISIONS_SHA
    frozen_solver_sha256: str = SOLVER_SHA
    pca_sha256: str = PCA_SHA
    feature_scale: float = FEATURE_SCALE


def _manifest_rows(manifest):
    rows = manifest if isinstance(manifest, list) else manifest.get('objects')
    require(isinstance(rows, list), 'Manifest must contain an object list')
    require(len({r['object_id'] for r in rows}) == len(rows), 'Duplicate manifest object')
    return rows


def selection_rows(manifest, expected_count=55):
    """Filter only metadata; never discover array directories outside seen-val."""
    selected = [r for r in _manifest_rows(manifest) if r.get('split') == 'val']
    require(len(selected) == expected_count, 'Selection must contain the exact seen-val population')
    require(all(r.get('seen') is True and OBJECT_ID.fullmatch(r['object_id'])
                and isinstance(r.get('category'), str) for r in selected),
            'Selection accepts seen-val objects only')
    return sorted(selected, key=lambda r: r['object_id'])


def select_pair(scores, tolerance=TIE_TOLERANCE):
    """Global minimum with the registered inclusive 1e-4 lexicographic tie rule."""
    import math
    require(tolerance == TIE_TOLERANCE, 'The registered tie tolerance cannot change')
    normalized = {(int(h), int(a)): float(v) for (h, a), v in scores.items()}
    require(set(normalized) == set(GRID), 'All nine registered grid candidates are required')
    require(all(math.isfinite(v) for v in normalized.values()), 'Nonfinite grid score')
    best = min(normalized.values())
    tied = sorted(pair for pair, value in normalized.items() if value <= best + tolerance)
    return {'lambda_h': tied[0][0], 'lambda_a': tied[0][1], 'score': normalized[tied[0]],
            'minimum_grid_score': best, 'tied_pairs': [list(p) for p in tied],
            'tie_tolerance': tolerance, 'rule': 'within 1e-4 of minimum, ascending (lambda_h, lambda_a)'}


def aggregate_primary(records, *, expected_targets, expected_categories,
                      expected_repair_seeds=(0, 1, 2), expected_drags=tuple(range(16))):
    """Strict drag -> target -> repair seed -> object -> equal-category mean."""
    import math
    buckets = {}
    for row in records:
        key = (row['object_id'], int(row['repair_seed']), int(row['target_id']), int(row['drag_index']))
        require(key not in buckets, 'Duplicate object/seed/target/drag row')
        require(row['object_id'] in expected_targets, 'Unexpected object in selection rows')
        require(row['category'] == expected_categories[row['object_id']], 'Category mismatch')
        value = float(row['balanced_error'])
        require(math.isfinite(value) and value >= 0, 'Invalid balanced error')
        buckets[key] = value
    expected = {(oid, s, t, d) for oid, targets in expected_targets.items()
                for s in expected_repair_seeds for t in targets for d in expected_drags}
    require(set(buckets) == expected, 'Incomplete or unexpected selection row coverage')
    mean = lambda xs: math.fsum(xs) / len(xs)
    objects = {}
    for oid, targets in sorted(expected_targets.items()):
        if not targets:
            continue
        objects[oid] = mean([mean([mean([buckets[(oid, s, t, d)] for d in expected_drags])
                                   for t in targets]) for s in expected_repair_seeds])
    category_objects = {}
    for oid, value in objects.items():
        category_objects.setdefault(expected_categories[oid], []).append(value)
    require(set(category_objects) == set(expected_categories.values()), 'A category has no eligible object')
    categories = {category: mean(values) for category, values in sorted(category_objects.items())}
    return {'mean': mean(list(categories.values())), 'objects': objects, 'categories': categories,
            'n_objects': len(objects), 'n_targets': sum(map(len, expected_targets.values())),
            'n_rows': len(records), 'repair_seeds': list(expected_repair_seeds)}


def _safe_child(root, relative):
    p = Path(relative)
    require(not p.is_absolute() and '..' not in p.parts, 'Unsafe artifact path')
    full = Path(root) / p
    require(full.is_file() and not full.is_symlink(), 'Missing or symlinked artifact: ' + str(full))
    return full.resolve()


def _bind(bindings, path, expected=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Missing or symlinked bound file: ' + str(path))
    path = path.resolve()
    actual = sha(path)
    require(expected is None or actual == expected, 'File hash changed: ' + str(path))
    previous = bindings.setdefault(str(path), actual)
    require(previous == actual, 'Conflicting file binding')
    return path


def build_plan(*, manifest_path, objects_root, reference_root, reference_acceptance,
               run_paths, registry_path, workers=1, policy=None):
    """Hash-bound preparation. No NumPy arrays are opened in this function."""
    policy = policy or SelectionPolicy()
    require(type(workers) is int and 1 <= workers <= 32, 'Workers must be 1..32')
    bindings = {}
    manifest_path = _bind(bindings, manifest_path, policy.manifest_sha256)
    rows = selection_rows(read(manifest_path), policy.object_count)
    ids = {r['object_id'] for r in rows}
    objects_root, reference_root = Path(objects_root).resolve(), Path(reference_root).resolve()
    acceptance_path = _bind(bindings, reference_acceptance)
    acceptance = read(acceptance_path)
    require(acceptance.get('schema') == 'srepair_c_seen_val_reference_acceptance_v1'
            and acceptance.get('complete') is True and acceptance.get('scope') == 'seen-val'
            and set(acceptance.get('object_ids', [])) == ids
            and acceptance.get('confirmed_commit') == policy.confirmed_commit,
            'A validated C acceptance for this exact seen-val reference package is required')
    registration_path = _bind(bindings, reference_root / 'registration.json', acceptance['registration_sha256'])
    output_manifest_path = _bind(bindings, reference_root / 'FILES_SHA256.json', acceptance['files_sha256'])
    registration, output_manifest = read(registration_path), read(output_manifest_path)
    require(registration['manifest_sha256'] == policy.manifest_sha256
            and set(registration['inputs']) == ids, 'Reference scope differs from exact seen-val')
    approval = read(_bind(bindings, reference_root / 'approval.json'))
    require(approval['confirmed_commit'] == policy.confirmed_commit
            and approval['confirmed_decisions_sha256'] == policy.confirmed_decisions_sha256,
            'Reference approval differs from confirmed revision 4')
    _bind(bindings, reference_root / 'confirmed_decisions.md', policy.confirmed_decisions_sha256)
    require(registration['source']['frozen_solver.py'] == policy.frozen_solver_sha256,
            'Reference numerical solver changed')
    require(registration['fractions'] == [.05, .15]
            and registration['directions'] == REGISTERED_DIRECTIONS,
            'Registered drag definition changed')
    # Every producer output is admitted by a safe relative path and bytes, before arrays.
    require(isinstance(output_manifest, dict), 'Reference output manifest must be a mapping')
    for name, digest in output_manifest.items():
        parts = Path(name).parts
        require(len(parts) == 3 and parts[0] == 'objects' and parts[1] in ids,
                'Reference output outside approved seen-val scope')
        _bind(bindings, _safe_child(reference_root, name), digest)
    registry_path = _bind(bindings, registry_path)
    registry = read(registry_path)
    runs = {r['seed']: r for r in registry if r['arm'] == 'B02'}
    require(set(runs) == {0, 1, 2} and len([r for r in registry if r['arm'] == 'B02']) == 3,
            'Exactly three frozen B02 registry entries required')
    require(set(map(int, run_paths)) == {0, 1, 2}, 'Exactly three repair run paths required')
    run_configs = {}
    for seed in (0, 1, 2):
        row = runs[seed]
        require(row['protocol'] == 'click' and row['checkpoint_sha256'] == CHECKPOINT_SHA[seed]
                and row['pca_sha256'] == policy.pca_sha256 and row['dino_feature_scale'] == policy.feature_scale
                and row['output_threshold'] == THRESHOLDS[seed] and row['updates_trained'] == 8000,
                'Frozen B02 identity changed')
        folder = Path(run_paths.get(seed, run_paths.get(str(seed)))).resolve()
        _bind(bindings, folder / 'checkpoint.pt', row['checkpoint_sha256'])
        _bind(bindings, folder / 'pca.npz', row['pca_sha256'])
        for name in ('config.json', 'audit.json', 'results.json', 'pca.json'):
            _bind(bindings, folder / name)
        original_config = read(folder / 'config.json')
        fixed_config = {'protocol': 'click', 'source': 'real', 'representation': 'raw',
                        'dino': 'pca64', 'backbone': 'pointnet2', 'head': 'direct',
                        'seed': seed, 'steps': 8000}
        require(all(original_config.get(k) == v for k, v in fixed_config.items()),
                'Original B02 training recipe changed')
        audit = read(folder / 'audit.json')
        require(audit['manifest_sha256'] == policy.manifest_sha256 and set(audit['val_ids']) == ids
                and audit['test_arrays_read'] is False,
                'Original repair run scope/audit differs')
        require(audit['pca']['pca_sha256'] == row['pca_sha256']
                and audit['pca']['feature_scale'] == row['dino_feature_scale'], 'PCA/scale audit differs')
        cfg = read(_bind(bindings, folder / 'val/identity/config.json'))
        require(cfg['split'] == 'val' and cfg['protocol'] == 'click' and cfg['transform'] == 'identity'
                and cfg['dtype'] == 'float32' and cfg['checkpoint_sha256'] == row['checkpoint_sha256']
                and cfg['output_threshold'] == row['output_threshold'] and set(cfg['objects']) == ids
                and cfg['row_order'] == 'meta.json/instance_targets' and cfg['point_order'] == 'points.npy',
                'Original probability metadata changed')
        require(all(cfg['config'].get(k) == v for k, v in fixed_config.items()),
                'Prediction metadata does not describe frozen B02')
        require(read(folder / 'results.json')['output_threshold'] == row['output_threshold'], 'Threshold mismatch')
        for relative, digest in audit['val_files_sha256'].items():
            if relative == '../status.json':
                _bind(bindings, objects_root.parent / 'status.json', digest)
            else:
                parts = Path(relative).parts
                require(len(parts) == 2 and parts[0] in ids, 'Repair audit contains non-val inputs')
                _bind(bindings, _safe_child(objects_root, relative), digest)
        run_configs[seed] = {'path': str(folder), 'threshold': row['output_threshold'],
                             'checkpoint_sha256': row['checkpoint_sha256'], 'config': cfg}
    admitted = []
    for row in rows:
        oid = row['object_id']
        expected_inputs = registration['inputs'][oid]
        for name, digest in expected_inputs.items():
            require(Path(name).name == name, 'Unexpected reference input path')
            _bind(bindings, _safe_child(objects_root / oid, name), digest)
        meta = read(_bind(bindings, objects_root / oid / 'meta.json'))
        require(meta['split'] == 'val' and meta['seen'] is True and meta['category'] == row['category'],
                'An admitted object is not original seen-val')
        audit_path = _bind(bindings, reference_root / 'objects' / oid / 'audit.json')
        target_audit = read(audit_path)
        require(target_audit['object_id'] == oid and target_audit['split'] == 'val'
                and target_audit['inputs'] == expected_inputs, 'Reference audit identity differs')
        targets = target_audit['targets']
        require([r['target_index'] for r in targets] == list(range(len(meta['instance_targets']))),
                'Reference target coverage/order differs')
        valid = []
        for t in targets:
            index = t['target_index']
            require(t['instance_id'] == meta['instance_targets'][index]['instance_id'], 'Target identity changed')
            relative = f'objects/{oid}/target_{index:04d}.npz'
            if t['valid']:
                require(not t['reasons'] and relative in output_manifest, 'Valid reference target missing')
                valid.append(index)
            else:
                require(t['reasons'] and relative not in output_manifest
                        and not (reference_root / relative).exists(), 'Invalid target has a label')
        probabilities = {}
        for seed, run in run_configs.items():
            identity = run['config']['objects'][oid]
            require(identity['category'] == row['category'] and identity['seen'] is True
                    and identity['targets'] == meta['instance_targets']
                    and identity['shape'] == [len(targets), policy.point_count],
                    'Prediction point/target identity differs')
            p = _bind(bindings, Path(run['path']) / 'val/identity' / (oid + '.npy'), identity['sha256'])
            probabilities[str(seed)] = str(p)
        admitted.append({'object_id': oid, 'category': row['category'], 'valid_targets': valid,
                         'target_count': len(targets), 'probabilities': probabilities,
                         'reference_audit_path': str(audit_path)})
    require(any(o['valid_targets'] for o in admitted), 'No valid selection target')
    source_files = [Path(__file__), Path(__file__).with_name('c_comparators.py'),
                    Path(__file__).with_name('c_metrics.py'), Path(__file__).with_name('_frozen_drag_solver.py')]
    source_bindings = {str(p.resolve()): sha(p) for p in source_files}
    require(source_bindings[str(source_files[-1].resolve())] == policy.frozen_solver_sha256,
            'Local shared numerical solver differs from reference')
    core = {'schema': 'srepair_c_lambda_selection_plan_v1', 'scope': 'seen-val-only',
            'confirmed_commit': policy.confirmed_commit, 'manifest': str(manifest_path),
            'manifest_sha256': policy.manifest_sha256, 'objects_root': str(objects_root),
            'reference_root': str(reference_root), 'reference_acceptance': str(acceptance_path),
            'registry_path': str(registry_path),
            'run_paths': {str(s): run_configs[s]['path'] for s in run_configs},
            'objects': admitted, 'run_thresholds': {str(s): run_configs[s]['threshold'] for s in run_configs},
            'grid': [list(p) for p in GRID], 'iterations': 20, 'repair_seeds': [0, 1, 2],
            'drag_indices': list(range(16)), 'tie_tolerance': TIE_TOLERANCE,
            'aggregation': 'drags -> targets -> repair seeds -> objects within category -> equal categories',
            'runtime': {'workers': workers, 'threads_per_worker': 1, 'device': 'cpu'},
            'file_bindings': bindings, 'source_bindings': source_bindings,
            'new_model_inference': False, 'new_reference_generation': False}
    return {**core, 'plan_sha256': json_digest(core)}


def validate_plan(plan):
    require(plan['schema'] == 'srepair_c_lambda_selection_plan_v1' and plan['scope'] == 'seen-val-only'
            and plan['confirmed_commit'] == CONFIRMED_COMMIT and len(plan['objects']) == 55,
            'Production run requires the registered 55-object seen-val plan')
    core = {k: v for k, v in plan.items() if k != 'plan_sha256'}
    require(json_digest(core) == plan['plan_sha256'], 'Selection plan was changed')
    require(plan['grid'] == [list(x) for x in GRID] and plan['iterations'] == 20
            and plan['repair_seeds'] == [0, 1, 2] and plan['drag_indices'] == list(range(16))
            and plan['tie_tolerance'] == TIE_TOLERANCE, 'Registered selection settings changed')
    for path, digest in {**plan['file_bindings'], **plan['source_bindings']}.items():
        require(Path(path).is_file() and sha(path) == digest, 'Bound selection input/source changed: ' + path)
    # Validate original manifest membership again, not only a self-consistent JSON.
    rows = selection_rows(read(plan['manifest']))
    require(sha(plan['manifest']) == MANIFEST_SHA
            and {r['object_id'] for r in rows} == {r['object_id'] for r in plan['objects']},
            'Selection object population changed')
    # Reconstruct from admitted artifacts rather than trusting a self-consistent
    # but edited plan that changes categories, target populations or input paths.
    rebuilt = build_plan(manifest_path=plan['manifest'], objects_root=plan['objects_root'],
                         reference_root=plan['reference_root'], reference_acceptance=plan['reference_acceptance'],
                         run_paths=plan['run_paths'], registry_path=plan['registry_path'],
                         workers=plan['runtime']['workers'])
    require(rebuilt == plan, 'Plan semantics differ from the independently reconstructed artifact registry')
    return plan


def _worker_init():
    # Spawned workers set these before importing NumPy/SciPy.
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'


def _checked_array(path, bindings):
    import numpy as np
    path = Path(path)
    require(str(path.resolve()) in bindings and sha(path) == bindings[str(path.resolve())],
            'Array bytes changed after admission: ' + str(path))
    return np.load(path, allow_pickle=False)


def evaluate_object(plan, obj, destination):
    """One admitted seen-val object; independently cached factors per seed/pair."""
    _worker_init()
    import numpy as np
    from .c_comparators import prepare_graph, prepare_soft_arap
    from .c_metrics import evaluate_drag
    started = time.perf_counter()
    oid = obj['object_id']
    bindings = plan['file_bindings']
    original = Path(plan['objects_root']) / oid
    meta = read(original / 'meta.json')
    require(meta['split'] == 'val' and meta['seen'] is True, 'Worker rejects non-seen-val object')
    points = _checked_array(original / 'points.npy', bindings)
    require(points.shape == (2048, 3) and np.isfinite(points).all(), 'Invalid admitted point cloud')
    points = points.astype(np.float64)
    target = _checked_array(original / 'gt_mask_instance.npy', bindings)
    require(target.shape == (obj['target_count'], len(points)) and np.isin(target, [0, 1]).all(),
            'Invalid original target masks')
    target = target.astype(bool)
    height = float(np.ptp(points[:, 1]))
    require(np.isfinite(height) and height > 0, 'Invalid original height')
    prepared = time.perf_counter()
    graph = prepare_graph(points)
    graph_seconds = time.perf_counter() - prepared
    probabilities = {}
    for seed in plan['repair_seeds']:
        p = _checked_array(obj['probabilities'][str(seed)], bindings)
        require(p.dtype == np.float32 and p.shape == target.shape
                and np.isfinite(p).all() and np.all((0 <= p) & (p <= 1)), 'Invalid original repair probabilities')
        probabilities[seed] = p
    audit = read(obj['reference_audit_path'])
    expected_directions = np.array(REGISTERED_DIRECTIONS, dtype=np.float64)
    expected_drags = np.concatenate([expected_directions * fraction * height for fraction in (.05, .15)])
    all_rows = []
    factor_times = []
    for index in obj['valid_targets']:
        info = audit['targets'][index]
        require(info['valid'] is True, 'Shared target validity changed')
        path = Path(plan['reference_root']) / 'objects' / oid / f'target_{index:04d}.npz'
        with _checked_array(path, bindings) as label:
            require(set(label.files) == {'positions', 'drags', 'control_indices'}, 'Unexpected reference columns')
            reference = label['positions']
            drags = label['drags']
            controls = label['control_indices']
        require(reference.dtype == np.float64 and reference.shape == (16, len(points), 3)
                and np.isfinite(reference).all(), 'Invalid reference positions')
        require(drags.dtype == np.float64 and np.array_equal(drags, expected_drags), 'Drag amplitudes/order changed')
        require(np.issubdtype(controls.dtype, np.integer)
                and np.array_equal(controls, np.array(info['distinct_controls']))
                and np.all((0 <= controls) & (controls < len(points))), 'Reference controls changed')
        for seed in plan['repair_seeds']:
            for lambda_h, lambda_a in GRID:
                before = time.perf_counter()
                prepared_soft = prepare_soft_arap(graph, probabilities[seed][index], controls,
                                                  lambda_h, lambda_a)
                factor_times.append({'target_id': index, 'repair_seed': seed,
                                     'lambda_h': lambda_h, 'lambda_a': lambda_a,
                                     'prepare_seconds': time.perf_counter() - before})
                for drag_index, drag in enumerate(drags):
                    before = time.perf_counter()
                    result = prepared_soft.solve(drag)
                    solve_seconds = time.perf_counter() - before
                    scored = evaluate_drag(points, result.positions, reference[drag_index], target[index],
                                           drag, edges=graph.e, control_indices=controls, object_height=height)
                    require(scored.get('valid') is True, 'A common-valid target became invalid for one candidate')
                    all_rows.append({'object_id': oid, 'category': obj['category'], 'target_id': index,
                                     'repair_seed': seed, 'drag_index': drag_index,
                                     'lambda_h': lambda_h, 'lambda_a': lambda_a,
                                     'metrics': scored['metrics'], 'metric_counts': scored.get('counts', {}),
                                     'solve_seconds': solve_seconds, 'solver_diagnostics': result.diagnostics})
    summaries = {}
    for lambda_h, lambda_a in GRID:
        rows = [{'object_id': r['object_id'], 'category': r['category'], 'target_id': r['target_id'],
                 'repair_seed': r['repair_seed'], 'drag_index': r['drag_index'],
                 'balanced_error': r['metrics']['balanced_error']}
                for r in all_rows if r['lambda_h'] == lambda_h and r['lambda_a'] == lambda_a]
        if obj['valid_targets']:
            aggregate = aggregate_primary(rows, expected_targets={oid: obj['valid_targets']},
                                          expected_categories={oid: obj['category']})
            summaries[f'{lambda_h},{lambda_a}'] = aggregate['objects'][oid]
        else:
            require(not rows, 'Invalid-only object unexpectedly has scores')
            summaries[f'{lambda_h},{lambda_a}'] = None
    report = {'schema': 'srepair_c_lambda_object_v1', 'complete': True,
              'plan_sha256': plan['plan_sha256'], 'object_id': oid, 'category': obj['category'],
              'valid_targets': obj['valid_targets'], 'invalid_target_count': obj['target_count'] - len(obj['valid_targets']),
              'object_primary': summaries, 'rows': all_rows, 'factor_preparation': factor_times,
              'graph_seconds': graph_seconds, 'elapsed_seconds': time.perf_counter() - started,
              'model_inference': False, 'reference_generation': False}
    atomic_json(destination, report)
    return {'object_id': oid, 'path': str(Path(destination).resolve()), 'sha256': sha(destination),
            'object_primary': summaries, 'category': obj['category'], 'rows': len(all_rows),
            'elapsed_seconds': report['elapsed_seconds']}


def _completed_object(plan, obj, path):
    result = read(path)
    require(result['complete'] is True and result['plan_sha256'] == plan['plan_sha256']
            and result['object_id'] == obj['object_id'] and result['category'] == obj['category']
            and result['valid_targets'] == obj['valid_targets'], 'Cannot resume changed object output')
    require(len(result['rows']) == len(obj['valid_targets']) * 3 * 16 * len(GRID)
            and all((r['lambda_h'], r['lambda_a']) in GRID for r in result['rows']),
            'Saved object contains unregistered or missing grid observations')
    summaries = {}
    for pair in GRID:
        rows = [{'object_id': r['object_id'], 'category': r['category'], 'target_id': r['target_id'],
                 'repair_seed': r['repair_seed'], 'drag_index': r['drag_index'],
                 'balanced_error': r['metrics']['balanced_error']}
                for r in result['rows'] if (r['lambda_h'], r['lambda_a']) == pair]
        if obj['valid_targets']:
            value = aggregate_primary(rows, expected_targets={obj['object_id']: obj['valid_targets']},
                                      expected_categories={obj['object_id']: obj['category']})['mean']
        else:
            require(not rows, 'Invalid-only object has rows')
            value = None
        summaries[f'{pair[0]},{pair[1]}'] = value
    require(summaries == result['object_primary'], 'Saved object scores disagree with saved rows')
    return {'object_id': obj['object_id'], 'path': str(Path(path).resolve()), 'sha256': sha(path),
            'object_primary': summaries, 'category': obj['category'], 'rows': len(result['rows']),
            'elapsed_seconds': result['elapsed_seconds']}


def summarize_grid(objects):
    """Saved object means -> fixed equal-category global choice, no bootstrap."""
    import math
    require(len({r['object_id'] for r in objects}) == len(objects), 'Duplicate completed object')
    categories = {r['category'] for r in objects}
    grid = []
    for pair in GRID:
        key = f'{pair[0]},{pair[1]}'
        grouped = {category: [] for category in categories}
        for obj in objects:
            value = obj['object_primary'][key]
            if value is not None:
                require(math.isfinite(value), 'Nonfinite completed object score')
                grouped[obj['category']].append(value)
        require(all(grouped.values()), 'A category has no common-valid objects')
        means = {category: math.fsum(values) / len(values) for category, values in sorted(grouped.items())}
        grid.append({'lambda_h': pair[0], 'lambda_a': pair[1],
                     'balanced_error': math.fsum(means.values()) / len(means),
                     'categories': means, 'valid_objects_by_category': {c: len(v) for c, v in sorted(grouped.items())}})
    selected = select_pair({(r['lambda_h'], r['lambda_a']): r['balanced_error'] for r in grid})
    return {'grid': grid, 'selected': selected}


def run_plan(plan_path, output_root, *, resume=False):
    """Execute only admitted selection data; never accepts held-out/test scope."""
    _worker_init()
    plan = validate_plan(read(plan_path))
    output = Path(output_root).resolve()
    if output.exists():
        require(resume and (output / 'PLAN.json').is_file()
                and read(output / 'PLAN.json') == plan, 'Use a new output directory or identical-plan resume')
        require(not (output / 'FREEZE.json').exists(), 'Completed lambda selection is immutable')
    else:
        output.mkdir(parents=True)
        atomic_json(output / 'PLAN.json', plan)
    lock = output / '.selection.lock'
    with lock.open('x'):
        pass
    started = time.perf_counter()
    completed, pending = [], []
    try:
        require(not any((output / 'objects').glob('*.tmp')), 'Uncommitted partial object file requires inspection')
        for obj in plan['objects']:
            dest = output / 'objects' / (obj['object_id'] + '.json')
            if dest.exists():
                require(resume, 'An object output already exists')
                completed.append(_completed_object(plan, obj, dest))
            else:
                pending.append((obj, dest))
        workers = plan['runtime']['workers']
        if workers == 1:
            for obj, dest in pending:
                completed.append(evaluate_object(plan, obj, dest))
                print(f"completed {len(completed)}/{len(plan['objects'])}: {obj['object_id']}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                     initializer=_worker_init) as pool:
                jobs = {pool.submit(evaluate_object, plan, obj, dest): obj['object_id'] for obj, dest in pending}
                for job in as_completed(jobs):
                    completed.append(job.result())
                    print(f"completed {len(completed)}/{len(plan['objects'])}: {jobs[job]}", flush=True)
        completed.sort(key=lambda r: r['object_id'])
        require({r['object_id'] for r in completed} == {r['object_id'] for r in plan['objects']},
                'Incomplete selection coverage')
        validate_plan(plan)  # Fail closed if any input/source changed during a long selection.
        summary = summarize_grid(completed)
        freeze = {'schema': 'srepair_c_soft_arap_lambda_freeze_v1', 'complete': True,
                  'created_utc': datetime.now(timezone.utc).isoformat(),
                  'scope': 'selection on original 55 seen-val objects only', 'plan_sha256': plan['plan_sha256'],
                  'plan_file_sha256': sha(output / 'PLAN.json'), 'confirmed_commit': CONFIRMED_COMMIT,
                  **summary, 'objects': completed,
                  'valid_targets': sum(len(r['valid_targets']) for r in plan['objects']),
                  'excluded_targets': sum(r['target_count'] - len(r['valid_targets']) for r in plan['objects']),
                  'observations': sum(r['rows'] for r in completed),
                  'elapsed_seconds': time.perf_counter() - started,
                  'runtime': {**plan['runtime'], 'python': platform.python_version(), 'platform': platform.platform()},
                  'bootstrap_performed': False, 'new_model_inference': False, 'model_training': False,
                  'old_test_or_new_holdout_access': False,
                  'next_use': 'Use this one pair unchanged for primary comparator and Network B residual inputs.'}
        atomic_json(output / 'FREEZE.json', freeze)
        return freeze
    except BaseException as exc:
        failure = output / f'FAILURE_{time.time_ns()}.json'
        atomic_json(failure, {'complete': False, 'plan_sha256': plan['plan_sha256'],
                              'error': str(exc), 'traceback': traceback.format_exc(),
                              'completed_objects': completed, 'no_lambda_frozen': True})
        raise
    finally:
        lock.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare', help='Create the admitted metadata/hash plan, without opening arrays')
    for name in ('manifest', 'objects', 'reference-root', 'reference-acceptance', 'runs-json', 'registry', 'plan'):
        prep.add_argument('--' + name, type=Path, required=True)
    prep.add_argument('--workers', type=int, default=1)
    run = sub.add_parser('run', help='Run the exact plan on seen-val only')
    run.add_argument('--plan', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        require(not args.plan.exists(), 'Do not overwrite an existing selection plan')
        plan = build_plan(manifest_path=args.manifest, objects_root=args.objects,
                          reference_root=args.reference_root, reference_acceptance=args.reference_acceptance,
                          run_paths=read(args.runs_json), registry_path=args.registry, workers=args.workers)
        atomic_json(args.plan, plan)
        print(json.dumps({'complete': True, 'plan_sha256': plan['plan_sha256'], 'arrays_opened': False}))
    else:
        result = run_plan(args.plan, args.output, resume=args.resume)
        print(json.dumps({'complete': True, 'selected': result['selected'], 'output': str(args.output)}))


if __name__ == '__main__':
    main()
