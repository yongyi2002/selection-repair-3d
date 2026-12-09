"""Audit completed selection JSON arithmetic only; no production code imports."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
import time


GRID = [(h, a) for h in (1, 10, 100) for a in (1, 10, 100)]
SEEDS = (0, 1, 2)
DRAGS = tuple(range(16))
TOLERANCE = 1e-12
TIE = 1e-4
EXPECTED_METRICS = {'balanced_error', 'target_error', 'background_error', 'completion',
                    'completion_deviation', 'far_background_displacement', 'local_distortion',
                    'control_error', 'control_error_max'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def mean(values):
    values = list(values)
    require(bool(values), 'No values in required aggregation group')
    return math.fsum(values) / len(values)


def finite(value, name, nonnegative=False):
    require(isinstance(value, (float, int)) and not isinstance(value, bool)
            and math.isfinite(value) and (not nonnegative or value >= 0), name)
    return float(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    run = args.run.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    require(not (out / 'RESULT.json').exists(), 'Do not overwrite completed independent audit')
    require((out / 'REGISTRATION.json').is_file(), 'Register audit before execution')
    registration = read(out / 'REGISTRATION.json')
    require((run / 'FREEZE.json').is_file(), 'Wait for parent admission of completed selection')
    plan_path, freeze_path = run / 'PLAN.json', run / 'FREEZE.json'
    plan, freeze = read(plan_path), read(freeze_path)
    require(plan['plan_sha256'] == registration['expected_plan_sha256']
            and plan['source_bindings'] == registration['expected_source_bindings'],
            'Plan/source binding changed since independent audit registration')
    plan_core = {k: v for k, v in plan.items() if k != 'plan_sha256'}
    require(digest(plan_core) == plan['plan_sha256'], 'Plan identity mismatch')
    require(plan['scope'] == 'seen-val-only' and plan['confirmed_commit'] ==
            'e8d0b5ad0a122e045c5662857e255edbc63544a2', 'Not the confirmed selection plan')
    require(plan['grid'] == [list(p) for p in GRID] and plan['repair_seeds'] == list(SEEDS)
            and plan['drag_indices'] == list(DRAGS) and plan['iterations'] == 20
            and plan['tie_tolerance'] == TIE, 'Selection conditions changed')
    require(plan['new_model_inference'] is False and plan['new_reference_generation'] is False,
            'Wrong selection execution scope')
    require(freeze['schema'] == 'srepair_c_soft_arap_lambda_freeze_v1'
            and freeze['complete'] is True and freeze['plan_sha256'] == plan['plan_sha256']
            and freeze['plan_file_sha256'] == sha(plan_path), 'Incomplete or differently bound freeze')
    for flag in ('bootstrap_performed', 'new_model_inference', 'model_training', 'old_test_or_new_holdout_access'):
        require(freeze[flag] is False, 'Unexpected scientific operation ' + flag)
    require(not any(k in freeze for k in ('ci', 'ci95', 'confidence_interval', 'bootstrap')), 'Selection must not create CIs')
    require(freeze['confirmed_commit'] == plan['confirmed_commit'], 'Different protocol at freeze')
    # Read identity JSON metadata only; never follow the plan's NPY/NPZ bindings.
    require(sha(plan['manifest']) == plan['manifest_sha256'] ==
            '70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b', 'Manifest identity changed')
    metadata = read(plan['manifest'])
    manifest_rows = metadata['objects'] if isinstance(metadata, dict) else metadata
    original = {r['object_id']: r for r in manifest_rows if r['split'] == 'val'}
    admitted = {r['object_id']: r for r in plan['objects']}
    require(len(admitted) == len(plan['objects']) == len(original) == 55
            and set(admitted) == set(original) and all(r['seen'] is True for r in original.values()),
            'Not exact original 55 seen-val objects')
    require(all(admitted[o]['category'] == original[o]['category'] for o in admitted), 'Category changed')
    require(sum(len(o['valid_targets']) for o in admitted.values()) == 459
            and sum(o['target_count'] for o in admitted.values()) == 460, 'Common target population changed')
    categories = sorted({r['category'] for r in admitted.values()})
    require(len(categories) == 6, 'Category count changed')
    frozen_objects = {o['object_id']: o for o in freeze['objects']}
    require(len(frozen_objects) == len(freeze['objects']) == 55 and set(frozen_objects) == set(admitted), 'Missing frozen object')
    actual_paths = {p.name for p in (run / 'objects').glob('*.json')}
    require(actual_paths == {o + '.json' for o in admitted}, 'Missing or extra object JSON')
    require(not list((run / 'objects').glob('*.tmp')), 'Partial object output')
    source_checks = {}
    for name, h in plan['source_bindings'].items():
        require(Path(name).suffix == '.py', 'Non-source file in source binding')
        require(sha(name) == h, 'Registered source changed ' + name)
        source_checks[name] = h
    numeric_checks = 0
    max_error = 0.

    def equal(a, b, label):
        nonlocal numeric_checks, max_error
        av, bv = finite(a, label), finite(b, label)
        error = abs(av - bv)
        require(error <= TOLERANCE, label + f': {av} != {bv}')
        max_error = max(max_error, error)
        numeric_checks += 1

    object_means = {p: {} for p in GRID}
    row_count = factor_count = metric_values_checked = control_check_count = 0
    object_sha = {}
    invalid = []
    for oid, obj in sorted(admitted.items()):
        targets = list(obj['valid_targets'])
        require(len(targets) == len(set(targets)) and all(isinstance(t, int) and 0 <= t < obj['target_count'] for t in targets), 'Bad target list')
        missing = sorted(set(range(obj['target_count'])) - set(targets))
        invalid.extend({'object_id': oid, 'target_id': t} for t in missing)
        frozen_obj = frozen_objects[oid]
        path = run / 'objects' / (oid + '.json')
        require(Path(frozen_obj['path']).resolve() == path, 'Frozen object points outside expected run')
        require(sha(path) == frozen_obj['sha256'], 'Saved object SHA changed')
        object_sha[oid] = frozen_obj['sha256']
        report = read(path)
        require(report['schema'] == 'srepair_c_lambda_object_v1' and report['complete'] is True
                and report['plan_sha256'] == plan['plan_sha256'] and report['object_id'] == oid
                and report['category'] == obj['category'] and frozen_obj['category'] == obj['category']
                and report['valid_targets'] == targets and report['invalid_target_count'] == len(missing),
                'Object receipt identity/common validity mismatch')
        require(report['model_inference'] is False and report['reference_generation'] is False, 'Wrong worker scope')
        rows = report['rows']
        expected_keys = {(h, a, s, t, d) for h, a in GRID for s in SEEDS for t in targets for d in DRAGS}
        values = {}
        per_target_counts = {}
        for row in rows:
            require(row['object_id'] == oid and row['category'] == obj['category'], 'Row identity changed')
            key = (row['lambda_h'], row['lambda_a'], row['repair_seed'], row['target_id'], row['drag_index'])
            require(key in expected_keys and key not in values, 'Duplicate/unregistered condition')
            m = row['metrics']
            require(set(m) == EXPECTED_METRICS, 'Metric fields changed')
            for name, value in m.items():
                finite(value, 'Nonfinite ' + name, nonnegative=(name != 'completion'))
                metric_values_checked += 1
            # These identities use the same saved scalars, so require exact arithmetic.
            require(m['balanced_error'] == .5 * (m['target_error'] + m['background_error']), 'Wrong balanced region RMS identity')
            require(m['completion_deviation'] == abs(m['completion'] - 1.), 'Wrong completion guard direction')
            require(m['control_error'] == m['control_error_max'] == 0., 'A hard control moved')
            control_check_count += 1
            counts = row['metric_counts']
            require(counts['points'] == 2048 and counts['target_points'] > 0 and counts['background_points'] > 0
                    and counts['target_points'] + counts['background_points'] == 2048
                    and counts['control_points'] in (1, 2)
                    and 0 <= counts['far_background_points'] <= counts['background_points']
                    and 0 <= counts['zero_length_background_edges'] <= counts['floored_background_edges'] <= counts['background_edges'] <= counts['undirected_edges'],
                    'Invalid saved metric population counts')
            previous = per_target_counts.setdefault(row['target_id'], counts)
            require(previous == counts, 'Metric population differs across candidate/seed/drag')
            diag = row['solver_diagnostics']
            require(diag['iterations_performed'] == diag['iterations_requested'] == 20, 'Wrong solver iteration count')
            require(diag['lambda_h'] == row['lambda_h'] and diag['lambda_a'] == row['lambda_a'], 'Wrong solver lambdas')
            require(diag['control_count'] == counts['control_points']
                    and diag['factorization_reused'] is (row['drag_index'] != 0)
                    and diag['initialization'] == 'original points with hard controls translated',
                    'Solver reuse/control/initialization diagnostics changed')
            finite(row['solve_seconds'], 'Negative/nonfinite solver timing', nonnegative=True)
            values[key] = m['balanced_error']
        require(set(values) == expected_keys and len(rows) == len(expected_keys) == frozen_obj['rows'], 'Incomplete object conditions')
        row_count += len(rows)
        expected_factors = {(h, a, s, t) for h, a in GRID for s in SEEDS for t in targets}
        factors = set()
        for factor in report['factor_preparation']:
            key = (factor['lambda_h'], factor['lambda_a'], factor['repair_seed'], factor['target_id'])
            require(key in expected_factors and key not in factors, 'Factor preparation coverage changed')
            factors.add(key)
            finite(factor['prepare_seconds'], 'Bad factor timing', nonnegative=True)
        require(factors == expected_factors, 'Missing factor preparation')
        factor_count += len(factors)
        for pair in GRID:
            h, a = pair
            primary = mean(mean(mean(values[(h, a, s, t, d)] for d in DRAGS)
                                for t in targets) for s in SEEDS) if targets else None
            label = f'{h},{a}'
            if primary is None:
                require(report['object_primary'][label] is None and frozen_obj['object_primary'][label] is None, 'Invalid-only object has score')
            else:
                equal(primary, report['object_primary'][label], 'Object primary ' + oid + '/' + label)
                equal(primary, frozen_obj['object_primary'][label], 'Freeze object primary ' + oid + '/' + label)
                object_means[pair][oid] = primary
    require(row_count == freeze['observations'] == 198288 and factor_count == 12393, 'Global observation count differs')
    require(invalid == [{'object_id': '6d4d127633d94e859098846360223e6d', 'target_id': 4}], 'Unexpected invalid target')
    require(freeze['valid_targets'] == 459 and freeze['excluded_targets'] == 1, 'Frozen target counts differ')
    grid_rows = {(r['lambda_h'], r['lambda_a']): r for r in freeze['grid']}
    require(len(grid_rows) == len(freeze['grid']) == 9 and set(grid_rows) == set(GRID), 'Frozen grid incomplete')
    global_scores = {}
    all_category_means = {}
    for pair in GRID:
        frozen_grid = grid_rows[pair]
        category_values = {}
        for category in categories:
            ids = sorted(o for o in object_means[pair] if admitted[o]['category'] == category)
            require(ids, 'Category has no eligible object')
            value = mean(object_means[pair][o] for o in ids)
            category_values[category] = value
            equal(value, frozen_grid['categories'][category], 'Category primary ' + str(pair) + '/' + category)
            require(frozen_grid['valid_objects_by_category'][category] == len(ids), 'Category object count differs')
        require(set(frozen_grid['categories']) == set(categories), 'Extra/missing category')
        value = mean(category_values[c] for c in categories)
        global_scores[pair] = value
        all_category_means[f'{pair[0]},{pair[1]}'] = category_values
        equal(value, frozen_grid['balanced_error'], 'Global grid mean ' + str(pair))
    minimum = min(global_scores.values())
    tied = sorted(pair for pair, value in global_scores.items() if value <= minimum + TIE)
    chosen = tied[0]
    selected = freeze['selected']
    require((selected['lambda_h'], selected['lambda_a']) == chosen
            and selected['tied_pairs'] == [list(p) for p in tied] and selected['tie_tolerance'] == TIE,
            'Registered inclusive tie/lexicographic selection differs')
    equal(minimum, selected['minimum_grid_score'], 'Minimum grid score')
    equal(global_scores[chosen], selected['score'], 'Chosen score')
    # Finish with byte identities; source content cannot change mid-audit.
    for p, h in source_checks.items():
        require(sha(p) == h, 'Source changed during arithmetic audit')
    result = {'schema': 'c_independent_complete_lambda_arithmetic_audit_v1', 'complete': True,
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'plan_sha256': plan['plan_sha256'], 'plan_file_sha256': sha(plan_path), 'freeze_sha256': sha(freeze_path),
              'audit_registration_sha256': sha(out / 'REGISTRATION.json'),
              'audit_script_sha256': sha(Path(__file__)), 'source_bindings_verified': source_checks,
              'object_output_sha256': object_sha, 'objects': 55, 'categories': categories,
              'targets_examined': 460, 'valid_targets': 459, 'excluded_targets': invalid,
              'complete_observations': row_count, 'factor_preparations': factor_count,
              'finite_metric_values_checked': metric_values_checked, 'exact_control_rows': control_check_count,
              'independent_mean_checks': numeric_checks, 'maximum_mean_absolute_error': max_error,
              'arithmetic_tolerance': TOLERANCE, 'independent_global_scores': {f'{p[0]},{p[1]}': v for p, v in global_scores.items()},
              'independent_category_scores': all_category_means,
              'verified_selected_pair': {'lambda_h': chosen[0], 'lambda_a': chosen[1],
                                         'score': global_scores[chosen], 'minimum_grid_score': minimum,
                                         'tied_pairs': [list(p) for p in tied], 'tie_tolerance': TIE},
              'ci_or_bootstrap_created': False, 'new_solver_or_model_or_gt_scoring': False,
              'original_point_gt_probability_or_reference_arrays_opened': False,
              'scope': 'Completed saved JSON arithmetic audit only, no repeated lambda experiment or held-out access.',
              'failure_receipts_present': len(list(run.glob('FAILURE_*.json'))),
              'elapsed_seconds': time.perf_counter() - start}
    (out / 'RESULT.json').write_text(json.dumps(result, indent=2) + '\n')
    (out / 'REPORT.md').write_text(
        '# Independent completed lambda-selection arithmetic audit\n\n'
        'PASS. All 55 seen-val objects, 459 common-valid targets, 198,288 grid/seed/drag rows '
        'and 12,393 cached-factor contexts are complete. Every saved metric is finite; '
        'balanced regional RMS and absolute completion-deviation identities hold exactly, '
        'and all hard-control diagnostics are zero.\n\n'
        'Independent drag-to-target-to-repair-seed-to-object-to-category arithmetic matches '
        f"all nine global means and saved object/category means (maximum absolute discrepancy {max_error:.17g}). "
        f"The inclusive 1e-4 lexicographic tie rule verifies lambda_h={chosen[0]}, lambda_a={chosen[1]}.\n\n"
        'Only completed JSON rows, metadata and source hashes were read. No NPY/NPZ, solver, '
        'model inference, GT rescoring, new bootstrap, holdout or repeated selection was run. '
        'These are selection-set results, not final held-out editing performance.\n')
    print(json.dumps({'complete': True, 'objects': 55, 'observations': row_count,
                      'mean_checks': numeric_checks, 'max_abs_error': max_error,
                      'verified_selected_pair': result['verified_selected_pair'],
                      'elapsed_seconds': result['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
