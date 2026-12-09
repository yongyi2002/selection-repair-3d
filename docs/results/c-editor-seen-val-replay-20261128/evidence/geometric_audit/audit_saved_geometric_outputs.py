#!/usr/bin/env python3
"""Independent completed JSON arithmetic audit; no model/solver/GT scoring."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = ROOT / 'geometric_baselines'
METHODS = ('lbs_repaired', 'hard_raw', 'hard_repaired')
METRICS = {'balanced_error', 'target_error', 'background_error', 'completion',
           'completion_deviation', 'far_background_displacement', 'local_distortion',
           'control_error', 'control_error_max'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def need(value, message):
    if not value:
        raise AssertionError(message)


def mean_dict(items):
    items = list(items)
    need(bool(items), 'Empty metric group')
    need(all(set(item) == METRICS for item in items), 'Metric fields differ')
    return {k: statistics.fmean(item[k] for item in items) for k in sorted(METRICS)}


def compare(actual, recorded, label):
    need(set(actual) == set(recorded) == METRICS, f'Metric fields differ: {label}')
    delta = max(abs(actual[k] - recorded[k]) for k in METRICS)
    need(delta <= 1e-12, f'Saved metric arithmetic differs by {delta}: {label}')
    return delta


def main():
    pre = load(HERE / 'REGISTRATION.json')
    need(sha(__file__) == pre['audit_script_sha256'], 'Audit source differs from registration')
    result_path = RUN / 'RESULT.json'
    need(result_path.is_file(), 'Complete geometric RESULT is not ready')
    result = load(result_path)
    need(result['complete'] is True, 'Geometric batch is incomplete')
    result_initial_sha = sha(result_path)
    reg = load(RUN / 'REGISTRATION.json')
    need(sha(RUN / 'REGISTRATION.json') == pre['controller_registration_sha256'] == result['registration_sha256'], 'Controller registration differs')
    need(not (RUN / 'BATCH_INCOMPLETE.json').exists(), 'Incomplete-batch record exists')
    need(not any(p.is_file() for p in (RUN / 'failures').rglob('*')), 'Failure record exists')
    need(result['failures'] == [], 'Failures are recorded')
    for field in ('new_selection_or_threshold', 'new_bootstrap', 'C4_recomputed',
                  'network_training_or_inference', 'old_test_or_new_heldout_arrays_accessed'):
        need(result[field] is False, f'Out-of-scope activity declared: {field}')
    need(result['descriptive_only'] is True, 'Results must remain descriptive')
    need(sha(ROOT / 'replay_config.json') == reg['config_sha256'] == pre['config_sha256'], 'Fixed config changed')
    plan_path = Path(pre['accepted_plan_path'])
    need(sha(plan_path) == pre['accepted_plan_file_sha256'] == reg['accepted_plan_file_sha256'], 'Accepted input plan changed')
    plan = load(plan_path)
    need(plan['plan_sha256'] == reg['accepted_plan_identity'] == pre['accepted_plan_identity'], 'Accepted plan identity differs')
    targets = {o['object_id']: o['valid_targets'] for o in plan['objects']}
    categories = {o['object_id']: o['category'] for o in plan['objects']}
    need(len(targets) == 55 and sum(map(len, targets.values())) == 459, 'Wrong complete population')
    need(reg['objects'] == sorted(targets) and reg['common_valid_targets'] == targets, 'Controller object/target population differs')
    need(reg['categories'] == sorted(set(categories.values())) and len(reg['categories']) == 6, 'Category inventory differs')
    need(reg['methods'] == list(METHODS) and set(result['methods']) == set(METHODS), 'Method inventory differs')
    expected_counts = {'lbs_repaired': 22032, 'hard_raw': 7344, 'hard_repaired': 22032}
    need(reg['expected_rows'] == expected_counts and reg['expected_hard_solves'] == 29376, 'Declared condition counts differ')
    need(reg['deterministic_raw_label'] == 'deterministic', 'Raw condition is not deterministic')
    need(reg['raw_threshold'] == .1 and reg['repaired_thresholds'] == {'0': .4, '1': .3, '2': .2}, 'Frozen thresholds differ')
    need(plan['run_thresholds'] == reg['repaired_thresholds'], 'Repair threshold input binding differs')
    need(reg['hard_iterations'] == 20 and reg['metric_frozen_parity_tolerance'] == 1e-12, 'Iteration/formula tolerance differs')
    need(reg['workers'] == 6 and reg['numerical_threads_per_worker'] == 1, 'Registered worker settings differ')
    need(reg['input_bindings_verified'] == len(plan['file_bindings']) == 1148, 'Input binding count differs')
    for path, expected in plan['file_bindings'].items():
        need(sha(path) == expected, f'Original input byte changed: {path}')
    for path, expected in reg['source_sha256'].items():
        need(sha(path) == expected, f'Controller/comparator source changed: {path}')
    need(reg['source_sha256'] == pre['controller_source_sha256'], 'Source identities differ from audit registration')
    env = reg['environment']
    need(env['numpy'] == '1.26.4' and env['scipy'] == '1.15.3' and env['torch'].split('+')[0] == '2.5.1', 'Numerical versions differ')
    need(set(env['threads'].values()) == {'1'}, 'Numerical thread settings differ')
    inventory = result['object_files']
    need(set(inventory) == set(targets), 'Saved object receipt inventory differs')
    actual_objects = {p.stem for p in (RUN / 'objects').glob('*.json')}
    need(actual_objects == set(targets) and len(list((RUN / 'objects').glob('*.json'))) == 55, 'Actual object file inventory differs')

    rows = {method: [] for method in METHODS}
    all_cases = {method: [] for method in METHODS}
    object_hashes = {}
    parity_errors = []
    for oid in sorted(targets):
        path = RUN / 'objects' / (oid + '.json')
        need(Path(inventory[oid]['path']).resolve() == path.resolve(), f'Object receipt path differs: {oid}')
        need(sha(path) == inventory[oid]['sha256'], f'Object receipt SHA differs: {oid}')
        item = load(path)
        need(item['complete'] is True and item['object_id'] == oid and item['category'] == categories[oid], f'Object metadata differs: {oid}')
        need(set(item['rows']) == set(METHODS), f'Method rows missing: {oid}')
        need(math.isfinite(item['elapsed_seconds']) and item['elapsed_seconds'] >= 0, f'Invalid elapsed time: {oid}')
        parity_errors.append(item['batched_frozen_metric_maximum_error'])
        need(0 <= parity_errors[-1] <= 1e-12, f'Formula-check diagnostic exceeds tolerance: {oid}')
        case_keys = set()
        for case in item['cases']:
            method, repair, target = case['method'], case['repair_seed'], case['target_id']
            need(method in METHODS and target in targets[oid] and case['object_id'] == oid, f'Case identity differs: {oid}')
            allowed = ('deterministic',) if method == 'hard_raw' else (0, 1, 2)
            need(repair in allowed and type(repair) is type(allowed[0]), f'Case seed role differs: {oid}:{method}')
            case_key = (method, target, repair)
            need(case_key not in case_keys, f'Duplicate case: {oid}:{case_key}')
            case_keys.add(case_key)
            expected_threshold = .1 if method == 'hard_raw' else {0: .4, 1: .3, 2: .2}[repair]
            need(case['threshold'] == expected_threshold and case['drag_conditions'] == 16, f'Case setting differs: {oid}:{case_key}')
            need(0 <= case['no_anchor_whole_translation_drags'] <= 16 and 0 <= case['identity_gauge_drags'] <= 16, f'Impossible diagnostic count: {oid}:{case_key}')
            need(isinstance(case['iterations_performed_sum'], int) and 0 <= case['iterations_performed_sum'] <= 320, f'Impossible iteration total: {oid}:{case_key}')
            if method == 'lbs_repaired':
                need(case['iterations_performed_sum'] == 0, f'LBS reports ARAP iterations: {oid}:{case_key}')
            need(math.isfinite(case['solver_seconds_sum']) and case['solver_seconds_sum'] >= 0, f'Invalid solver time: {oid}:{case_key}')
            need(0 <= case['post_override_control_error_maximum'] <= 1e-12, f'Control diagnostic differs: {oid}:{case_key}')
            all_cases[method].append(case)
        expected_case_keys = {(m, t, r) for m in METHODS for t in targets[oid] for r in (('deterministic',) if m == 'hard_raw' else (0, 1, 2))}
        need(case_keys == expected_case_keys, f'Cases missing/extra: {oid}')
        for method in METHODS:
            allowed = ('deterministic',) if method == 'hard_raw' else (0, 1, 2)
            expected = {(t, r, d) for t in targets[oid] for r in allowed for d in range(16)}
            found = set()
            for row in item['rows'][method]:
                need(row['object_id'] == oid and row['category'] == categories[oid] and 'editing_seed' not in row, f'Row identity/extra seed differs: {oid}:{method}')
                k = (row['target_id'], row['repair_seed'], row['drag_index'])
                need(k not in found and k in expected, f'Duplicate/out-of-scope row: {oid}:{method}:{k}')
                found.add(k)
                need(set(row['metrics']) == METRICS and all(math.isfinite(x) for x in row['metrics'].values()), f'Invalid row metrics: {oid}:{method}:{k}')
                need('raw_control_error' not in row['metrics'] and 'raw_control_error_max' not in row['metrics'], 'Invented raw-control diagnostic')
                rows[method].append(row)
            need(found == expected and len(found) == len(item['rows'][method]), f'Missing/duplicate conditions: {oid}:{method}')
        object_hashes[oid] = sha(path)
    need(max(parity_errors) == result['batched_frozen_metric_maximum_error'], 'Batch parity diagnostic differs')

    audits = {}
    for method in METHODS:
        need(len(rows[method]) == expected_counts[method], f'Final row count differs: {method}')
        by_target = {}
        for row in rows[method]:
            by_target.setdefault((row['object_id'], row['repair_seed'], row['target_id']), []).append(row['metrics'])
        by_seed = {}
        for (oid, repair, target), values in by_target.items():
            need(len(values) == 16, 'Target drag count differs')
            by_seed.setdefault((oid, repair), []).append(mean_dict(values))
        by_object = {}
        for (oid, repair), values in by_seed.items():
            need(len(values) == len(targets[oid]), 'Seed target count differs')
            by_object.setdefault(oid, []).append(mean_dict(values))
        object_means = {oid: mean_dict(values) for oid, values in by_object.items()}
        by_category = {}
        for oid, metrics in object_means.items():
            by_category.setdefault(categories[oid], []).append(metrics)
        category_means = {cat: mean_dict(values) for cat, values in by_category.items()}
        category_macro = mean_dict(category_means.values())
        saved = result['methods'][method]
        maximum_delta = compare(category_macro, saved['aggregate']['mean'], f'{method}:mean')
        maximum_delta = max(maximum_delta, compare(category_macro, saved['aggregate']['category_macro'], f'{method}:category_macro'))
        need(set(saved['aggregate']['objects']) == set(object_means), f'Object aggregate inventory differs: {method}')
        need(set(saved['aggregate']['categories']) == set(category_means), f'Category aggregate inventory differs: {method}')
        for oid, metrics in object_means.items():
            maximum_delta = max(maximum_delta, compare(metrics, saved['aggregate']['objects'][oid]['metrics'], f'{method}:{oid}'))
        for category, metrics in category_means.items():
            maximum_delta = max(maximum_delta, compare(metrics, saved['aggregate']['categories'][category]['metrics'], f'{method}:{category}'))
        cases = all_cases[method]
        diagnostics = {'target_seed_cases': len(cases),
            'no_anchor_whole_translation_cases': sum(c['no_anchor_whole_translation_drags'] > 0 for c in cases),
            'no_anchor_whole_translation_drag_conditions': sum(c['no_anchor_whole_translation_drags'] for c in cases),
            'identity_gauge_cases': sum(c['identity_gauge_drags'] > 0 for c in cases),
            'identity_gauge_drag_conditions': sum(c['identity_gauge_drags'] for c in cases),
            'solver_seconds_sum_over_workers': math.fsum(c['solver_seconds_sum'] for c in cases),
            'post_override_control_error_maximum': max(c['post_override_control_error_maximum'] for c in cases)}
        need(set(diagnostics) == set(saved['diagnostics']), f'Diagnostic inventory differs: {method}')
        for field, value in diagnostics.items():
            need(math.isclose(value, saved['diagnostics'][field], rel_tol=1e-12, abs_tol=1e-12), f'Diagnostic arithmetic differs: {method}:{field}')
        audits[method] = {'rows': len(rows[method]), 'objects': 55, 'valid_targets': 459,
            'repair_labels': ['deterministic'] if method == 'hard_raw' else [0, 1, 2],
            'independent_category_macro': category_macro, 'maximum_saved_aggregate_difference': maximum_delta,
            'diagnostics': diagnostics}
    need(sha(result_path) == result_initial_sha, 'Result changed during audit')
    receipt = {'schema': 'c_independent_geometric_saved_output_audit_v1', 'complete': True, 'status': 'PASS',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'audit_script_sha256': sha(__file__),
        'audit_registration_sha256': sha(HERE / 'REGISTRATION.json'), 'controller_registration_sha256': sha(RUN / 'REGISTRATION.json'),
        'controller_result_sha256': result_initial_sha, 'source_sha256': reg['source_sha256'],
        'object_receipts_sha256': object_hashes, 'input_bindings_verified': 1148, 'failures': 0,
        'methods': audits, 'total_rows': sum(expected_counts.values()), 'deterministic_raw_not_seed_replicated': True,
        'thresholds_unchanged': {'hard_raw': .1, 'repaired': {0: .4, 1: .3, 2: .2}},
        'scope': 'Completed JSON arithmetic/byte-integrity audit only; no solver, model, GT rescoring, new CI/bootstrap or held-out access.',
        'quality_success_or_heldout_admission_claimed': False}
    path = HERE / 'completed_geometric_integrity_receipt.json'
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)
    print(json.dumps({'status': 'PASS', 'rows': receipt['total_rows'], 'failures': 0,
        'means': {m: a['independent_category_macro']['balanced_error'] for m, a in audits.items()},
        'receipt': str(path), 'receipt_sha256': sha(path)}, indent=2))


if __name__ == '__main__':
    main()
