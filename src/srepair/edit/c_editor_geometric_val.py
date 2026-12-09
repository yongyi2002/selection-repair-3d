"""Complete original seen-val rehearsal of fixed comparators 1--3.

No training, threshold/lambda selection, C4 recomputation or held-out access.
All deformation calls use the unchanged public C comparator implementation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import traceback

import numpy as np
import scipy
import torch

from .b_train import EditConfig, open_split
from .c_comparators import hard_arap_drag, lbs_drag, prepare_graph
from .c_editor_replay import batch_metrics, metric_context
from .c_metrics import aggregate_records, evaluate_drag

METHODS = ('lbs_repaired', 'hard_raw', 'hard_repaired')
REPAIR_SEEDS = (0, 1, 2)
RAW_LABEL = 'deterministic'
THRESHOLDS = {0: .4, 1: .3, 2: .2}
RAW_THRESHOLD = .1
PLAN_ID = '230ab9e9f7d15aa391b26a026533faeb830254a802c19785a59bef3ce02d7caf'
SOURCE_FILES = ('c_editor_geometric_val.py', 'c_editor_replay.py', 'c_comparators.py',
                '_frozen_drag_solver.py', 'c_metrics.py', 'b_train.py', 'b_data.py')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.exists(), 'Refuse to overwrite ' + str(path))
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')
    tmp.replace(path)


def post_control_metrics(points, pred, reference, drags, controls, context):
    # Public comparator APIs expose the final control-clamped coordinates only.
    # Do not invent a pre-override control diagnostic by calling it raw output.
    values = batch_metrics(points, pred, pred, reference, drags, controls, context)
    for row in values:
        row.pop('raw_control_error')
        row.pop('raw_control_error_max')
    return values


def synthetic_smoke(output):
    rng = np.random.default_rng(20261128)
    points = rng.normal(size=(64, 3)).astype(np.float64)
    graph = prepare_graph(points)
    control = np.array([0], np.int64)
    d = np.array([.08, .03, -.02])
    empty, full = np.zeros(64), np.ones(64)
    expected_empty = points.copy(); expected_empty[control] += d
    cases = []
    for name, fn in (('lbs', lbs_drag), ('hard_arap', hard_arap_drag)):
        result = fn(graph, empty, control, d, .5)
        require(np.array_equal(result.positions, expected_empty), name + ' empty-mask check')
        cases.append({'method': name, 'case': 'empty', 'pass': True, 'diagnostics': result.diagnostics})
        result = fn(graph, full, control, d, .5)
        require(np.array_equal(result.positions, points + d), name + ' uniform/full-mask check')
        cases.append({'method': name, 'case': 'uniform_full', 'pass': True, 'diagnostics': result.diagnostics})
        mask = (points[:, 0] < 0).astype(float)
        result = fn(graph, mask, control, np.zeros(3), .5)
        require(np.max(np.abs(result.positions - points)) <= 1e-11, name + ' identity check')
        cases.append({'method': name, 'case': 'zero_drag_identity', 'pass': True})
    target = points[:, 0] < 0
    drags = np.stack((d, -d))
    reference = np.stack([hard_arap_drag(graph, target.astype(float), control, v, .5).positions for v in drags])
    pred = np.stack([lbs_drag(graph, target.astype(float), control, v, .5).positions for v in drags])
    values = post_control_metrics(points, pred, reference, drags, control, metric_context(points, target, graph.e))
    error = 0.
    for i, drag in enumerate(drags):
        frozen = evaluate_drag(points, pred[i], reference[i], target, drag,
                               edges=graph.e, control_indices=control)['metrics']
        error = max(error, max(abs(values[i][key] - frozen[key]) for key in frozen))
    require(error <= 1e-12, 'Synthetic independent/frozen score mismatch')
    receipt = {'schema': 'c_geometric_val_synthetic_smoke_v1', 'complete': True,
               'created_utc': datetime.now(timezone.utc).isoformat(), 'cases': cases,
               'metric_parity_maximum_absolute_error': error, 'metric_tolerance': 1e-12,
               'source_sha256': sha(__file__), 'real_data_opened': False,
               'C4_called': False, 'threshold_or_lambda_choice': False}
    write(output, receipt)
    print(json.dumps({'synthetic_smoke': 'PASS', 'cases': len(cases), 'metric_max_error': error}), flush=True)


def bindings(config, plan):
    require(plan['plan_sha256'] == PLAN_ID, 'Wrong accepted seen-val plan')
    cfg = EditConfig(**config)
    for key, field in (('manifest', 'manifest'), ('objects_root', 'objects'), ('reference_root', 'val_references')):
        require(Path(getattr(cfg, field)).resolve() == Path(plan[key]).resolve(), 'Changed input location ' + field)
    require(cfg.repair_runs == plan['run_paths'], 'Changed frozen B02 inputs')
    require(plan['run_thresholds'] == {str(k): v for k, v in THRESHOLDS.items()}, 'Changed frozen repaired thresholds')
    for path, expected in plan['file_bindings'].items():
        require(sha(path) == expected, 'Canonical input byte mismatch: ' + path)
    for old_path, expected in plan['source_bindings'].items():
        path = Path(__file__).with_name(Path(old_path).name)
        require(sha(path) == expected, 'Changed fixed C source: ' + str(path))
    return cfg


def score_variant(method, graph, probabilities, controls, drags, threshold, height):
    pred, info, times = [], [], []
    for drag in drags:
        start = time.perf_counter()
        result = (lbs_drag(graph, probabilities, controls, drag, threshold)
                  if method == 'lbs_repaired' else
                  hard_arap_drag(graph, probabilities, controls, drag, threshold, height=height))
        pred.append(result.positions)
        info.append(result.diagnostics)
        times.append(time.perf_counter() - start)
    return np.stack(pred), info, times


def worker(job):
    # Environment is already set before module/NumPy/Torch import by the launcher.
    torch.set_num_threads(1)
    output, oid = Path(job['output']), job['object_id']
    rows = {name: [] for name in METHODS}
    cases = []
    current = {'object_id': oid}
    start = time.perf_counter()
    try:
        cfg = EditConfig(**job['config'])
        objects = open_split(cfg, 'val', ids=[oid])
        require(objects.valid[oid] == job['valid_targets'], 'Changed common valid targets ' + oid)
        a = objects.object(oid)
        require(a['meta']['split'] == 'val' and a['meta']['seen'], 'Only original seen-val inputs are permitted')
        graph = prepare_graph(a['xyz'])
        parity_max = 0.
        for target in job['valid_targets']:
            reference, drags, controls = objects.reference(oid, target)
            require(reference.shape == (16, 2048, 3) and drags.shape == (16, 3), 'Wrong canonical reference shape')
            context = metric_context(a['xyz'], a['gt'][target], graph.e)
            for method in METHODS:
                repair_seeds = (RAW_LABEL,) if method == 'hard_raw' else REPAIR_SEEDS
                for repair in repair_seeds:
                    current = {'object_id': oid, 'target_id': target, 'method': method, 'repair_seed': repair}
                    threshold = RAW_THRESHOLD if method == 'hard_raw' else THRESHOLDS[repair]
                    probability = a['raw'][target] if method == 'hard_raw' else a[f'repair{repair}'][target]
                    pred, diagnostics, times = score_variant(method, graph, probability, controls, drags, threshold, a['height'])
                    metrics = post_control_metrics(a['xyz'], pred, reference, drags, controls, context)
                    frozen = evaluate_drag(a['xyz'], pred[0], reference[0], a['gt'][target], drags[0],
                                           edges=graph.e, control_indices=controls)['metrics']
                    discrepancy = max(abs(metrics[0][key] - frozen[key]) for key in frozen)
                    parity_max = max(parity_max, discrepancy)
                    require(discrepancy <= 1e-12, 'Batched/frozen metric mismatch')
                    for d, values in enumerate(metrics):
                        rows[method].append({'object_id': oid, 'category': a['meta']['category'],
                            'target_id': target, 'repair_seed': repair, 'drag_index': d, 'metrics': values})
                    cases.append({**current, 'threshold': threshold, 'drag_conditions': 16,
                        'no_anchor_whole_translation_drags': sum(bool(i.get('no_anchor_whole_translation', False)) for i in diagnostics),
                        'identity_gauge_drags': sum(i.get('identity_fixed_point_count', 0) > 0 for i in diagnostics),
                        'iterations_performed_sum': sum(i['iterations_performed'] for i in diagnostics),
                        'solver_seconds_sum': sum(times), 'first_drag_diagnostics': diagnostics[0],
                        'post_override_control_error_maximum': max(v['control_error_max'] for v in metrics)})
        receipt = {'schema': 'c_geometric_val_object_v1', 'complete': True, 'object_id': oid,
                   'category': a['meta']['category'], 'rows': rows, 'cases': cases,
                   'batched_frozen_metric_maximum_error': parity_max,
                   'elapsed_seconds': time.perf_counter() - start}
        dest = output / 'objects' / (oid + '.json')
        write(dest, receipt)
        return oid, str(dest), sha(dest)
    except BaseException as exc:
        write(output / 'failures' / (oid + '.json'), {
            'schema': 'c_geometric_val_object_failure_v1', 'complete': False,
            'created_utc': datetime.now(timezone.utc).isoformat(), 'current': current,
            'error_type': type(exc).__name__, 'error': str(exc), 'traceback': traceback.format_exc(),
            'partial_rows': rows, 'completed_cases': cases, 'elapsed_seconds': time.perf_counter() - start,
            'policy': 'Preserve all partial conditions; mark whole batch incomplete; no retry, unilateral target deletion or settings change.'})
        raise


def run(config_path, plan_path, output, workers):
    require(workers == 6, 'This rehearsal registers exactly six CPU workers')
    config_path, plan_path, output = Path(config_path), Path(plan_path), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cfg_json, plan = json.loads(config_path.read_text()), json.loads(plan_path.read_text())
    cfg = bindings(cfg_json, plan)
    objects = open_split(cfg, 'val')
    expected = {o['object_id']: o['valid_targets'] for o in plan['objects']}
    categories = sorted({o['category'] for o in plan['objects']})
    require(objects.ids == sorted(expected) and objects.valid == expected, 'Wrong complete seen-val target population')
    require(len(expected) == 55 and sum(map(len, expected.values())) == 459, 'Expected55objects/459validtargets')
    sources = {str(Path(__file__).with_name(name)): sha(Path(__file__).with_name(name)) for name in SOURCE_FILES}
    registration = {'schema': 'c_geometric_val_registration_v1', 'registered_utc': datetime.now(timezone.utc).isoformat(),
        'config_sha256': sha(config_path), 'accepted_plan_file_sha256': sha(plan_path), 'accepted_plan_identity': PLAN_ID,
        'source_sha256': sources, 'input_bindings_verified': len(plan['file_bindings']),
        'objects': objects.ids, 'common_valid_targets': expected, 'categories': categories,
        'methods': list(METHODS), 'repaired_thresholds': THRESHOLDS, 'raw_threshold': RAW_THRESHOLD,
        'workers': workers, 'numerical_threads_per_worker': 1, 'hard_iterations': 20,
        'expected_rows': {'lbs_repaired': 22032, 'hard_raw': 7344, 'hard_repaired': 22032},
        'expected_hard_solves': 29376, 'deterministic_raw_label': RAW_LABEL,
        'metric_frozen_parity_tolerance': 1e-12,
        'scope': 'Fixed comparators1--3 only on complete original seen val. No C4 recomputation, training, new threshold/lambda choice, bootstrap or old-test/new-held-out array access.',
        'raw_control_diagnostics': 'Not available from public comparator APIs; only post-control diagnostics are reported.',
        'failure_policy': 'Keep all failures/partial outputs, complete batch marked incomplete on any failure; never retry or delete one method/target.',
        'environment': {'numpy': np.__version__, 'scipy': scipy.__version__, 'torch': torch.__version__,
            'python': platform.python_version(), 'platform': platform.platform(),
            'threads': {key: os.environ.get(key) for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')}}}
    require(registration['environment']['numpy'] == '1.26.4' and registration['environment']['scipy'] == '1.15.3'
            and registration['environment']['torch'].split('+')[0] == '2.5.1', 'Use the pinned replay environment')
    require(all(v == '1' for v in registration['environment']['threads'].values()), 'All numerical library thread counts must be one')
    write(output / 'REGISTRATION.json', registration)
    jobs = [{'config': cfg_json, 'object_id': oid, 'valid_targets': expected[oid], 'output': str(output.resolve())} for oid in objects.ids]
    completed, failures, start = {}, [], time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(worker, job): job['object_id'] for job in jobs}
        for future in as_completed(pending):
            oid = pending[future]
            try:
                _, filename, digest = future.result()
                completed[oid] = {'path': filename, 'sha256': digest}
                print(json.dumps({'completed_objects': len(completed), 'object_id': oid,
                                  'elapsed_seconds': time.perf_counter() - start}), flush=True)
            except BaseException as exc:
                failures.append({'object_id': oid, 'error_type': type(exc).__name__, 'error': str(exc)})
    if failures:
        write(output / 'BATCH_INCOMPLETE.json', {'complete': False, 'failures': failures,
            'completed_objects': completed, 'aggregate_written': False, 'rerun_performed': False})
        raise RuntimeError('Geometric comparator batch incomplete; preserved failures, no aggregation')
    require(set(completed) == set(expected), 'Full common object population required')
    all_rows = {method: [] for method in METHODS}; all_cases = []; parity_max = 0.
    for oid in objects.ids:
        item = json.loads(Path(completed[oid]['path']).read_text())
        for method in METHODS:
            all_rows[method].extend(item['rows'][method])
        all_cases.extend(item['cases'])
        parity_max = max(parity_max, item['batched_frozen_metric_maximum_error'])
    summaries = {}
    for method, rows in all_rows.items():
        labels = (RAW_LABEL,) if method == 'hard_raw' else REPAIR_SEEDS
        require(len(rows) == registration['expected_rows'][method], 'Wrong complete row count for ' + method)
        aggregate = aggregate_records(rows, expected_repair_seeds=labels, expected_editing_seeds=None,
            expected_targets=expected, expected_categories=categories)
        cases = [case for case in all_cases if case['method'] == method]
        summaries[method] = {'aggregate': aggregate, 'diagnostics': {
            'target_seed_cases': len(cases),
            'no_anchor_whole_translation_cases': sum(c['no_anchor_whole_translation_drags'] > 0 for c in cases),
            'no_anchor_whole_translation_drag_conditions': sum(c['no_anchor_whole_translation_drags'] for c in cases),
            'identity_gauge_cases': sum(c['identity_gauge_drags'] > 0 for c in cases),
            'identity_gauge_drag_conditions': sum(c['identity_gauge_drags'] for c in cases),
            'solver_seconds_sum_over_workers': sum(c['solver_seconds_sum'] for c in cases),
            'post_override_control_error_maximum': max(c['post_override_control_error_maximum'] for c in cases)}}
    bindings(cfg_json, plan)
    for path, digest in sources.items():
        require(sha(path) == digest, 'Source changed during batch: ' + path)
    result = {'schema': 'c_geometric_val_complete_v1', 'complete': True,
        'created_utc': datetime.now(timezone.utc).isoformat(), 'registration_sha256': sha(output / 'REGISTRATION.json'),
        'object_files': completed, 'methods': summaries, 'batched_frozen_metric_maximum_error': parity_max,
        'elapsed_seconds': time.perf_counter() - start, 'failures': [],
        'descriptive_only': True, 'new_selection_or_threshold': False, 'new_bootstrap': False,
        'C4_recomputed': False, 'network_training_or_inference': False,
        'old_test_or_new_heldout_arrays_accessed': False}
    write(output / 'RESULT.json', result)
    print(json.dumps({'complete': True, 'means': {m: summaries[m]['aggregate']['mean']['balanced_error'] for m in METHODS},
                      'elapsed_seconds': result['elapsed_seconds']}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path)
    p.add_argument('--bound-plan', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--synthetic-smoke', action='store_true')
    args = p.parse_args()
    if args.synthetic_smoke:
        synthetic_smoke(args.output)
    else:
        require(args.config is not None and args.bound_plan is not None, 'Config and accepted input plan required')
        run(args.config, args.bound_plan, args.output, args.workers)


if __name__ == '__main__':
    main()
