"""Single synthetic evaluate_object integration; never uses production admission."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[k] = '1'
from datetime import datetime, timezone
import hashlib
import json
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

from srepair.edit import _frozen_drag_solver as frozen
from srepair.edit.c_select_lambda import evaluate_object, GRID, REGISTERED_DIRECTIONS, json_digest
from srepair.edit.c_metrics import aggregate_records


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')

def main():
    start = time.perf_counter()
    registration = json.loads((OUT / 'REGISTRATION.json').read_text())
    for p, h in registration['source_sha256'].items():
        assert sha(ROOT / p) == h, p
    assert not (OUT / 'RESULT.json').exists(), 'Do not overwrite completed integration'
    oid = registration['fixture']['object_id']
    src = OUT / 'fake_objects' / oid
    labels = OUT / 'fake_references' / 'objects' / oid
    src.mkdir(parents=True, exist_ok=False)
    labels.mkdir(parents=True, exist_ok=False)
    xyz = np.stack(np.meshgrid(np.linspace(-.5, .5, 16), np.linspace(-.5, .5, 16),
                               np.linspace(-.25, .25, 8), indexing='ij'), axis=-1).reshape(-1, 3)
    np.save(src / 'points.npy', xyz.astype(np.float32))
    x = np.load(src / 'points.npy', allow_pickle=False).astype(np.float64)
    target = x[:, 1] > .25
    np.save(src / 'gt_mask_instance.npy', target[None])
    ids = np.flatnonzero(target)[[0, -1]]
    meta = {'object_id': oid, 'category': 'SyntheticFixture', 'seen': True, 'split': 'val',
            'synthetic_only': True, 'instance_targets': [{'instance_id': 0, 'name': 'fixture_region'}]}
    save(src / 'meta.json', meta)
    height = float(np.ptp(x[:, 1]))
    controls = np.zeros(len(x), dtype=bool)
    controls[ids] = True
    handle = target | controls
    anchors = ~handle & (cKDTree(x[target]).query(x)[0] > .15 * height)
    graph = frozen.Graph(x, 8)
    nc, components = connected_components(graph.L, directed=False)
    assert anchors.any() and all(np.any((components == k) & (handle | anchors)) for k in range(nc))
    drags = np.concatenate([np.array(REGISTERED_DIRECTIONS) * f * height for f in (.05, .15)])
    reference = np.stack([frozen.solve(graph, handle, anchors, d, False, 20) for d in drags])
    assert reference.shape == (16, 2048, 3) and np.isfinite(reference).all()
    assert np.array_equal(reference[:, ids], x[ids] + drags[:, None])
    np.savez_compressed(labels / 'target_0000.npz', positions=reference, drags=drags, control_indices=ids)
    audit = {'object_id': oid, 'split': 'val', 'synthetic_only': True,
             'targets': [{'target_index': 0, 'valid': True, 'distinct_controls': ids.tolist(),
                          'anchor_count': int(anchors.sum()), 'reasons': []}]}
    save(labels / 'audit.json', audit)
    rng = np.random.default_rng(20261127)
    probabilities = {}
    probability_sha = []
    for seed in range(3):
        p = np.clip(.1 + .8 * target + rng.normal(0., .12, len(x)), 0., 1.).astype(np.float32)[None]
        path = OUT / 'fake_probabilities' / f'seed{seed}.npy'
        path.parent.mkdir(exist_ok=True)
        np.save(path, p)
        probabilities[str(seed)] = str(path)
        probability_sha.append(sha(path))
    assert len(set(probability_sha)) == 3
    input_files = [src / 'points.npy', src / 'gt_mask_instance.npy', src / 'meta.json',
                   labels / 'target_0000.npz', labels / 'audit.json'] + [Path(p) for p in probabilities.values()]
    obj = {'object_id': oid, 'category': 'SyntheticFixture', 'valid_targets': [0],
           'target_count': 1, 'probabilities': probabilities,
           'reference_audit_path': str(labels / 'audit.json')}
    core = {'schema': 'srepair_pure_synthetic_worker_plan_v1',
            'scope': 'synthetic direct-worker unit integration; not production-admitted',
            'objects_root': str(OUT / 'fake_objects'), 'reference_root': str(OUT / 'fake_references'),
            'repair_seeds': [0, 1, 2], 'grid': [list(p) for p in GRID], 'iterations': 20,
            'drag_indices': list(range(16)), 'objects': [obj],
            'file_bindings': {str(p.resolve()): sha(p) for p in input_files},
            'source_bindings': {str((ROOT / p).resolve()): h for p, h in registration['source_sha256'].items()},
            'production_admission_used': False, 'real_data_used': False}
    plan = {**core, 'plan_sha256': json_digest(core)}
    save(OUT / 'SYNTHETIC_PLAN.json', plan)
    for p, h in {**plan['file_bindings'], **plan['source_bindings']}.items():
        assert sha(p) == h
    worker_start = time.perf_counter()
    returned = evaluate_object(plan, obj, OUT / 'WORKER_OUTPUT.json')
    worker_seconds = time.perf_counter() - worker_start
    report = json.loads((OUT / 'WORKER_OUTPUT.json').read_text())
    assert returned['rows'] == len(report['rows']) == 432
    assert report['complete'] and report['plan_sha256'] == plan['plan_sha256']
    assert not report['model_inference'] and not report['reference_generation']
    keys = {(r['lambda_h'], r['lambda_a'], r['repair_seed'], r['target_id'], r['drag_index']) for r in report['rows']}
    expected = {(h, a, s, 0, d) for h, a in GRID for s in range(3) for d in range(16)}
    assert keys == expected and len(keys) == 432
    assert all(np.isfinite(list(r['metrics'].values())).all() for r in report['rows'])
    assert all(r['metrics']['control_error'] == 0. and r['metrics']['control_error_max'] == 0. for r in report['rows'])
    assert all(r['solver_diagnostics']['iterations_performed'] == 20 for r in report['rows'])
    independent = {}
    max_difference = 0.
    for h, a in GRID:
        rows = [r for r in report['rows'] if (r['lambda_h'], r['lambda_a']) == (h, a)]
        agg = aggregate_records(rows, expected_repair_seeds=(0, 1, 2),
                                expected_drag_indices=range(16), expected_targets={oid: [0]},
                                expected_categories=['SyntheticFixture'])
        value = agg['mean']['balanced_error']
        saved = report['object_primary'][f'{h},{a}']
        diff = abs(value - saved)
        assert diff <= 1e-12, (h, a, value, saved)
        max_difference = max(max_difference, diff)
        independent[f'{h},{a}'] = {'independent_balanced_error': value, 'worker_balanced_error': saved,
                                   'absolute_difference': diff, 'observations': len(rows)}
    for p, digest in {**plan['file_bindings'], **plan['source_bindings']}.items():
        assert sha(p) == digest, p
    assert not (OUT / 'FREEZE.json').exists()
    result = {'schema': 'srepair_pure_synthetic_worker_integration_result_v1', 'passed': True,
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'registration_sha256': sha(OUT / 'REGISTRATION.json'), 'plan_sha256': plan['plan_sha256'],
              'worker_output_sha256': sha(OUT / 'WORKER_OUTPUT.json'), 'integration_script_sha256': sha(Path(__file__)),
              'source_sha256': registration['source_sha256'],
              'synthetic_only': True, 'project_object_metadata_or_arrays_used': False,
              'model_training_or_inference': False, 'real_val55_oldtest_or_newholdout_access': False,
              'production_prepare_run_or_freeze_route_used': False, 'lambda_selected_or_frozen': False,
              'synthetic_reference_edits': 16, 'soft_solve_observations': 432, 'grid_cells': 9,
              'repair_probability_inputs': 3, 'exact_hard_control_clamps': True,
              'all_metrics_finite': True, 'complete_condition_coverage': True,
              'aggregation_max_abs_difference': max_difference, 'aggregation_comparison_tolerance': 1e-12,
              'candidate_checks': independent, 'worker_seconds': worker_seconds,
              'elapsed_seconds': time.perf_counter() - start}
    save(OUT / 'RESULT.json', result)
    print(json.dumps({k: result[k] for k in ['passed', 'soft_solve_observations', 'exact_hard_control_clamps',
                                           'aggregation_max_abs_difference', 'worker_seconds', 'elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
