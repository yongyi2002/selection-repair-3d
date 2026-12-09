"""Independent paired object-bootstrap audit of saved seen-val editor metrics.

This module reads completed JSON records only. It never imports a model,
object-array loader, or geometric solver. The original common-valid population
and every seed/drag condition are checked before averaging or resampling.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

METRICS = ('balanced_error', 'target_error', 'far_background_displacement',
           'completion_deviation', 'local_distortion', 'completion', 'background_error')
GUARDS = METRICS[1:5]
METHODS = ('C4', 'A', 'B')
COMPARISONS = (('B', 'C4', 'primary'), ('A', 'C4', 'secondary'), ('A', 'B', 'descriptive'))
FREEZE_SHA256 = 'e66e32f2795c139fc0c5c03b7d720034226ca0192b0071ea7a7c8bd6e53ae382'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def integer(value, name):
    require(type(value) is int, name + ' must be an integer, not bool or float')
    return value


def aggregate_rows(rows, population, *, repair_seeds=(0, 1, 2),
                   editing_seeds=None, drag_indices=range(16)):
    """Return per-object values in sorted ID order after strict complete crossing.

    ``population`` maps object ID to ``{'category': str, 'targets': [int,...]}``.
    Object categories and common target lists are external to the predictions.
    Baselines have no editing axis; no deterministic replicas are invented.
    """
    require(bool(population), 'Empty common population')
    repair, drags = tuple(repair_seeds), tuple(drag_indices)
    editing = (None,) if editing_seeds is None else tuple(editing_seeds)
    for axis in (repair, drags, editing):
        require(bool(axis) and len(axis) == len(set(axis)), 'Empty or duplicate condition labels')
    require(all(type(i) is int for i in repair + drags), 'Noninteger condition label')
    require(all(i is None or type(i) is int for i in editing), 'Noninteger editing seed')
    slots, targets, expected = {}, {}, 0
    for oid, item in population.items():
        ts = tuple(item['targets'])
        require(bool(ts) and len(ts) == len(set(ts)), 'Empty or duplicate target list')
        require(all(type(i) is int for i in ts), 'Noninteger target ID')
        targets[oid] = ts
        shape = (len(editing), len(repair), len(ts), len(drags), len(METRICS))
        slots[oid] = np.full(shape, np.nan)
        expected += int(np.prod(shape[:-1]))
    ei = {v: i for i, v in enumerate(editing)}
    ri = {v: i for i, v in enumerate(repair)}
    di = {v: i for i, v in enumerate(drags)}
    ti = {o: {t: i for i, t in enumerate(ts)} for o, ts in targets.items()}
    seen = set()
    max_post_control = 0.
    for row in rows:
        oid = row['object_id']
        require(oid in population, 'Object outside common population: ' + str(oid))
        require(row['category'] == population[oid]['category'], 'Changed object category')
        target = integer(row['target_id'], 'target_id')
        rs, drag = integer(row['repair_seed'], 'repair_seed'), integer(row['drag_index'], 'drag_index')
        es = row.get('editing_seed')
        require(es is None or type(es) is int, 'Invalid editing seed')
        require(target in ti[oid] and rs in ri and es in ei and drag in di,
                'Unexpected target/repair/editing/drag condition')
        key = (oid, es, rs, target, drag)
        require(key not in seen, 'Duplicate condition')
        seen.add(key)
        metrics = row['metrics']
        for name, value in metrics.items():
            require(type(value) in (int, float) and np.isfinite(value), 'Nonfinite/nonreal metric')
            require(name == 'completion' or value >= 0., 'Negative error/guard metric')
        require(set(METRICS) <= set(metrics), 'Missing required metric')
        require(metrics['balanced_error'] == .5 * (metrics['target_error'] + metrics['background_error']),
                'Balanced-error identity differs')
        require(metrics['completion_deviation'] == abs(metrics['completion'] - 1.),
                'Absolute-completion-deviation identity differs')
        if 'control_error' in metrics:
            max_post_control = max(max_post_control, metrics['control_error'])
        slots[oid][ei[es], ri[rs], ti[oid][target], di[drag]] = [metrics[n] for n in METRICS]
    require(len(seen) == expected, 'Incomplete common condition population')
    ids = sorted(population)
    values = []
    for oid in ids:
        require(np.isfinite(slots[oid]).all(), 'Missing condition for ' + oid)
        # (editing,repair,target,drag,metric) -> drag -> target -> repair -> editing.
        value = slots[oid].mean(axis=3).mean(axis=2).mean(axis=1).mean(axis=0)
        values.append(value)
    return ids, np.asarray(values), {'rows': len(seen), 'objects': len(ids),
                                     'targets': sum(len(t) for t in targets.values()),
                                     'repair_seeds': list(repair), 'editing_seeds': list(editing),
                                     'drags': list(drags), 'max_post_clamp_control_error': max_post_control}


def paired_bootstrap(object_values, categories, *, draws=5000, seed=0):
    """One object-index draw shared by every method/metric, category-stratified.

    Returns observed category-macro means and bootstrap means. Seeds and drags
    have already been averaged inside each object; they are not resampled.
    """
    require(type(draws) is int and draws > 0 and type(seed) is int, 'Bad bootstrap specification')
    require(bool(object_values), 'No methods')
    cats = np.asarray(categories)
    require(cats.ndim == 1 and len(cats) > 0, 'Empty categories')
    names = list(object_values)
    arrays = {n: np.asarray(v, dtype=np.float64) for n, v in object_values.items()}
    shape = arrays[names[0]].shape
    require(len(shape) == 2 and shape[0] == len(cats), 'Object/metric dimensions differ')
    require(all(a.shape == shape and np.isfinite(a).all() for a in arrays.values()),
            'Unpaired objects or nonfinite object means')
    rng = np.random.Generator(np.random.PCG64(seed))
    groups = sorted(set(cats.tolist()))
    means = {n: np.zeros(shape[1]) for n in names}
    samples = {n: np.zeros((draws, shape[1])) for n in names}
    index_hash = hashlib.sha256()
    for category in groups:
        indices = np.flatnonzero(cats == category)
        chosen = rng.integers(0, len(indices), size=(draws, len(indices)))
        index_hash.update(category.encode() + b'\0')
        index_hash.update(chosen.astype('<i8').tobytes())
        for name, array in arrays.items():
            local = array[indices]
            means[name] += local.mean(axis=0) / len(groups)
            samples[name] += local[chosen].mean(axis=1) / len(groups)
    return means, samples, index_hash.hexdigest()


def selected_runs(root):
    return {network: [root / 'stage1' / f'{network}_lr3e-4_seed0',
                      root / 'stage2' / f'{network}_lr3e-4_20000_seed1',
                      root / 'stage2' / f'{network}_lr3e-4_20000_seed2']
            for network in ('A', 'B')}


def csv_file(path, fieldnames, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(*, runs_root, c4_root, aws_manifest, output):
    output, runs_root, c4_root = Path(output), Path(runs_root), Path(c4_root)
    require(not (output / 'RESULT.json').exists(), 'Refuse to overwrite a completed analysis')
    registration = read(output / 'REGISTRATION.json')
    require(registration['bootstrap']['draws'] == 5000 and registration['bootstrap']['seed'] == 0,
            'Registration differs from fixed draw specification')
    require(tuple(registration['quality_guards']) == GUARDS and registration['primary_metric'] == METRICS[0],
            'Registered metrics changed')
    freeze_path, plan_path = c4_root / 'FREEZE.json', c4_root / 'PLAN.json'
    require(sha(freeze_path) == FREEZE_SHA256, 'C4 freeze identity differs')
    freeze, plan = read(freeze_path), read(plan_path)
    require(freeze['complete'] is True and sha(plan_path) == freeze['plan_file_sha256'], 'Incomplete/changed C4 plan')
    require(plan['plan_sha256'] == freeze['plan_sha256'], 'Plan identity differs')
    require((freeze['selected']['lambda_h'], freeze['selected']['lambda_a']) == (100, 1), 'Changed frozen lambda')
    population = {x['object_id']: {'category': x['category'], 'targets': x['valid_targets']}
                  for x in plan['objects']}
    require(len(population) == 55 and sum(len(x['targets']) for x in population.values()) == 459,
            'Changed 55-object/459-target common population')
    input_hashes = {str(freeze_path): sha(freeze_path), str(plan_path): sha(plan_path),
                    str(aws_manifest): sha(aws_manifest)}
    aws_hashes = read(aws_manifest)
    rows_by_method = {'C4': [], 'A': [], 'B': []}
    declared = {x['object_id']: x for x in freeze['objects']}
    require(set(declared) == set(population), 'C4 object inventory differs')
    for oid in sorted(population):
        path = c4_root / 'objects' / (oid + '.json')
        require(sha(path) == declared[oid]['sha256'], 'Changed C4 completed object')
        input_hashes[str(path)] = sha(path)
        item = read(path)
        require(item['complete'] is True and item['plan_sha256'] == plan['plan_sha256'], 'Incomplete C4 object')
        rows_by_method['C4'].extend(row for row in item['rows']
                                    if (row['lambda_h'], row['lambda_a']) == (100, 1))
    for method, paths in selected_runs(runs_root).items():
        for seed, root in enumerate(paths):
            path = root / 'updates_20000' / 'val_rows.json'
            result_path = root / 'results.json'
            for source in (path, result_path):
                digest = sha(source)
                require(aws_hashes[source.relative_to(runs_root).as_posix()] == digest, 'Changed AWS metric source')
                input_hashes[str(source)] = digest
            result = read(result_path)
            require(not result['smoke'], 'Smoke output cannot be final development input')
            require(result['updates']['20000']['val_rows_sha256'] == sha(path), 'Run metric hash differs')
            rows = read(path)
            require(len(rows) == 22032 and all(row['editing_seed'] == seed for row in rows),
                    'Editing seed or full per-checkpoint row count differs')
            rows_by_method[method].extend(rows)
    values, coverage, ids = {}, {}, None
    for method in METHODS:
        oid, matrix, counts = aggregate_rows(rows_by_method[method], population,
                                             editing_seeds=None if method == 'C4' else (0, 1, 2))
        require(ids is None or oid == ids, 'Method object order differs')
        ids = oid
        values[method], coverage[method] = matrix, counts
    del rows_by_method
    categories = [population[o]['category'] for o in ids]
    means, samples, index_digest = paired_bootstrap(values, categories, draws=5000, seed=0)
    require(abs(means['C4'][0] - freeze['selected']['score']) <= 1e-12, 'C4 mean does not match frozen score')
    saved_summary = read(runs_root / 'seen_val_summary.json')
    input_hashes[str(runs_root / 'seen_val_summary.json')] = sha(runs_root / 'seen_val_summary.json')
    max_summary_difference = 0.
    for method in ('A', 'B'):
        for j, metric in enumerate(METRICS):
            difference = abs(means[method][j] - saved_summary[method]['mean'][metric])
            max_summary_difference = max(max_summary_difference, float(difference))
            require(difference <= 1e-12, 'Independent global mean differs from AWS summary')
    comparisons, patterns = [], {}
    for left, right, role in COMPARISONS:
        distribution = samples[left] - samples[right]
        interval = np.quantile(distribution, [.025, .975], axis=0, method='linear')
        delta = means[left] - means[right]
        worsening = []
        for j, metric in enumerate(METRICS):
            detected_worse = bool(interval[0, j] > 0) if metric in GUARDS else None
            if detected_worse:
                worsening.append(metric)
            comparisons.append({'comparison': left + '-' + right, 'role': role, 'metric': metric,
                                'difference': float(delta[j]), 'ci95_low': float(interval[0, j]),
                                'ci95_high': float(interval[1, j]), 'is_guard': metric in GUARDS,
                                'guard_worsening_detected': detected_worse})
        patterns[left + '-' + right] = {
            'role': role, 'development_primary_reduction_detected': bool(interval[1, 0] < 0),
            'development_guard_worsening_detected': worsening,
            'no_detected_guard_worsening': not worsening,
            'heldout_success_established': False, 'noninferiority_established': False}
    object_rows = [{'method': m, 'object_id': oid, 'category': population[oid]['category'],
                    'valid_targets': len(population[oid]['targets']),
                    **{metric: float(values[m][i, j]) for j, metric in enumerate(METRICS)}}
                   for m in METHODS for i, oid in enumerate(ids)]
    category_rows = []
    cats_array = np.asarray(categories)
    for m in METHODS:
        for category in sorted(set(categories)):
            local = values[m][cats_array == category]
            category_rows.append({'method': m, 'category': category, 'objects': len(local),
                                  **{metric: float(local[:, j].mean()) for j, metric in enumerate(METRICS)}})
    csv_file(output / 'object_means.csv', ['method', 'object_id', 'category', 'valid_targets', *METRICS], object_rows)
    csv_file(output / 'category_means.csv', ['method', 'category', 'objects', *METRICS], category_rows)
    csv_file(output / 'global_means.csv', ['method', *METRICS],
             [{'method': m, **{metric: float(means[m][j]) for j, metric in enumerate(METRICS)}} for m in METHODS])
    csv_file(output / 'paired_intervals.csv', list(comparisons[0]), comparisons)
    result = {'schema': 'srepair_c_seen_val_editor_statistics_v1', 'complete': True,
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'registration_sha256': sha(output / 'REGISTRATION.json'), 'script_sha256': sha(Path(__file__)),
              'numpy_version': np.__version__, 'input_sha256': input_hashes, 'coverage': coverage,
              'objects': len(ids), 'valid_targets': 459,
              'object_counts_by_category': {c: categories.count(c) for c in sorted(set(categories))},
              'aggregation': registration['aggregation'], 'bootstrap': registration['bootstrap'],
              'bootstrap_object_index_sha256': index_digest,
              'means': {m: {metric: float(means[m][j]) for j, metric in enumerate(METRICS)} for m in METHODS},
              'comparisons': comparisons, 'development_patterns': patterns,
              'maximum_independent_mean_difference_from_AWS_summary': max_summary_difference,
              'output_csv_sha256': {p.name: sha(p) for p in sorted(output.glob('*.csv'))},
              'model_or_solver_or_new_heldout_access': False,
              'inference_or_original_coordinate_replay_established_by_this_analysis': False,
              'interpretation': registration['interpretation']}
    write(output / 'RESULT.json', result)
    lines = ['# C: paired development-set editor statistics', '',
             'Completed saved-JSON analysis only. This does not load checkpoints, prove original coordinate replay, '
             'or establish held-out editing success.', '',
             'All 55 original seen-val objects and 459 common-valid targets have complete registered conditions. '
             'C4 has 22,032 rows; A and B each have 66,096 rows (three editing seeds fully crossed with three repair inputs). '
             'Conditions are averaged inside objects before 5,000 PCG64 seed-0, within-category paired object bootstrap draws. '
             'Every method and metric shares the same object draws. Categories receive equal weight.', '',
             '| Method | Balanced error | Target error | Far-background motion | Absolute completion deviation | Local distortion |',
             '|---|---:|---:|---:|---:|---:|']
    for m in METHODS:
        lines.append('| ' + m + ' | ' + ' | '.join(f'{means[m][j]:.8f}' for j in range(5)) + ' |')
    lines += ['', '| Comparison | Metric | Difference | Paired 95% interval |', '|---|---|---:|---|']
    for row in comparisons:
        if row['metric'] in METRICS[:5]:
            lines.append(f"| {row['comparison']} | {row['metric']} | {row['difference']:.8f} | "
                         f"[{row['ci95_low']:.8f}, {row['ci95_high']:.8f}] |")
    lines += ['', 'Primary comparison: B minus C4. A minus C4 is secondary; A minus B is descriptive. '
              'Every primary/guard metric is lower-is-better. Signed completion and background error are diagnostics. '
              'Intervals are percentile intervals, unadjusted for multiplicity, on the development/selection set.', '',
              'A primary interval below zero together with no guard interval entirely on the worse side is only a '
              'development-set pattern here. No detected worsening is not a non-inferiority or preservation guarantee. '
              'The one-time new-held-out evaluation remains separate and unopened.', '',
              'The baseline pair is the previously frozen (100, 1); neither this script nor its interval results '
              'select another lambda, model, setting, seed or threshold. Raw/clamped coordinate replay is a separate '
              'C task; saved metrics alone cannot certify original coordinate arrays.', '',
              'Exact rows: [global means](global_means.csv), [category means](category_means.csv), '
              '[per-object means](object_means.csv), [all paired intervals](paired_intervals.csv), '
              '[machine-readable receipt](RESULT.json), [analysis registration](REGISTRATION.json).', '']
    (output / 'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps({'complete': True, 'means': result['means'], 'patterns': patterns,
                      'max_summary_difference': max_summary_difference, 'output': str(output)}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-root', type=Path, required=True)
    parser.add_argument('--c4-root', type=Path, required=True)
    parser.add_argument('--aws-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(**vars(args))


if __name__ == '__main__':
    main()
