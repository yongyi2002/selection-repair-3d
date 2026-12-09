#!/usr/bin/env python3
"""Post-hoc E5 continuous metrics and a fixed background-tolerance grid.

Only saved seen-validation edit records are read. No geometry/model operation,
training, threshold optimization, or test evaluation is performed. Originals
are immutable; the original tau=0.002 criterion is checked record by record.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from srepair.eval import stats

PROTOCOLS = ('text', 'click')
OPERATORS = ('stretch', 'bend')
MODES = ('soft', 'hard')
METHODS = ('raw', 'smooth16', 'pointsam_mask', 'repair_main', 'repair_pointnet2')
LEARNED = ('repair_main', 'repair_pointnet2')
SEEDS = (0, 1, 2)
CONTINUOUS = ('completion', 'target_nrmse', 'non_target_rms_over_height')
TAUS = (.002, .005, .01, .02, .05)
BOOTSTRAP = 5000
BOOTSTRAP_SEED = 20261125


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def finite(value):
    return type(value) in (int, float) and np.isfinite(value)


def targetcriteria_pass(evaluation):
    e = evaluation
    return bool(e['valid'] and not e['empty_selection']
                and .8 <= e['completion'] <= 1.2 and e['target_nrmse'] <= .5)


def background_failure(evaluation, tau):
    e = evaluation
    # Match the original multiplication order rather than comparing a rounded ratio.
    return bool(e['valid'] and e['non_target_rms'] > tau * e['object_height'])


def success_at(evaluation, tau):
    return targetcriteria_pass(evaluation) and not background_failure(evaluation, tau)


def validate_original(row):
    e = row['evaluation']
    require(type(e['valid']) is bool and type(e['success']) is bool
            and type(e['empty_selection']) is bool, 'Missing boolean validity/success/empty status')
    thresholds = e['thresholds']
    require(thresholds['completion_range'] == [.8, 1.2] and thresholds['max_target_nrmse'] == .5
            and thresholds['max_non_target_rms_ratio'] == .002, 'Original E5 thresholds changed')
    if e['valid']:
        require(all(finite(e[k]) for k in (*CONTINUOUS, 'non_target_rms', 'object_height'))
                and e['object_height'] > 0 and e['target_nrmse'] >= 0 and e['non_target_rms'] >= 0,
                'Invalid finite continuous metrics')
        require(abs(e['non_target_rms_over_height'] - e['non_target_rms'] / e['object_height']) <= 1e-12,
                'Stored normalized background RMS is inconsistent')
    require(success_at(e, .002) == e['success'], 'Original tau=0.002 success mismatch')
    require(background_failure(e, .002) == e['failed_non_target_rms'], 'Original background-failure mismatch')
    values = [success_at(e, tau) for tau in TAUS]
    require(all(a <= b for a, b in zip(values, values[1:])), 'Success curve is not monotone')


def collapse_seeds(by_seed, method):
    require(set(by_seed) == {'0', '1', '2'}, 'Expected all three saved seed slots')
    if method in LEARNED:
        return by_seed
    first = by_seed['0']
    require(all(rows == first for rows in by_seed.values()), 'Deterministic baseline changed between seeds: ' + method)
    return {'deterministic': first}


def records_for_stats(rows, *, include_continuous, valid_only=False):
    result = []
    for row in rows:
        e = row['evaluation']
        if valid_only and not e['valid']:
            continue
        values = {'targetcriteria_pass': float(targetcriteria_pass(e)),
                  'empty_selection': float(e['empty_selection']), 'invalid': float(not e['valid'])}
        for i, tau in enumerate(TAUS):
            values[f'success_{i}'] = float(success_at(e, tau))
            values[f'background_failure_{i}'] = float(background_failure(e, tau))
        if include_continuous:
            require(e['valid'], 'Undefined continuous metric cannot be replaced by zero')
            values.update({k: float(e[k]) for k in CONTINUOUS})
        result.append({'object_id': row['object_id'], 'category': row['category'],
                       'target_id': row['target_id'], 'metrics': values})
    return result


def near(actual, expected, label, tolerance=1e-12):
    require(np.shape(actual) == np.shape(expected)
            and np.allclose(actual, expected, rtol=0, atol=tolerance), 'Recomputed summary differs: ' + label)


def check_original_summary(actual, original, fields, label, *, paired=False):
    ci_key = 'paired_ci' if paired else 'ci'
    for new_key, old_key in fields.items():
        near(actual['mean'][new_key], original['mean'][old_key], label + '/mean/' + old_key)
        near(actual[ci_key][new_key], original[ci_key][old_key], label + '/CI/' + old_key)
    require(actual['n_objects'] == original['n_objects'] == 55 and actual['n_targets'] == original['n_targets'],
            'Original summary target/object count mismatch: ' + label)


def analyze_group(raw_by_method, old_group, old_paired, *, bootstrap=BOOTSTRAP):
    """Targets -> object per seed -> seed mean -> category macro/paired bootstrap."""
    collapsed = {m: collapse_seeds(rows, m) for m, rows in raw_by_method.items()}
    reference = None
    validity = None
    counts = {}
    for method, by_seed in collapsed.items():
        counts[method] = {}
        for seed, rows in by_seed.items():
            keys = {(r['object_id'], r['category'], r['target_id']) for r in rows}
            require(len(keys) == len(rows), 'Duplicate target records')
            valid_keys = {(r['object_id'], r['category'], r['target_id']) for r in rows if r['evaluation']['valid']}
            if reference is None:
                reference, validity = keys, valid_keys
            require(keys == reference and valid_keys == validity, 'Target/validity sets differ across methods or seeds')
            for row in rows:
                validate_original(row)
            counts[method][seed] = {'records': len(rows), 'valid': len(valid_keys),
                                    'invalid': len(rows) - len(valid_keys),
                                    'empty': sum(r['evaluation']['empty_selection'] for r in rows)}
    all_valid = len(validity) == len(reference)
    sensitivity_runs = {m: {s: records_for_stats(rows, include_continuous=all_valid) for s, rows in by_seed.items()}
                        for m, by_seed in collapsed.items()}
    continuous_runs = (sensitivity_runs if all_valid else
                       {m: {s: records_for_stats(rows, include_continuous=True, valid_only=True) for s, rows in by_seed.items()}
                        for m, by_seed in collapsed.items()})
    sensitivity_tables = {m: stats.summarize_runs(runs, num_resamples=bootstrap, seed=BOOTSTRAP_SEED)
                          for m, runs in sensitivity_runs.items()}
    continuous_tables = (sensitivity_tables if all_valid else
                         {m: stats.summarize_runs(runs, num_resamples=bootstrap, seed=BOOTSTRAP_SEED)
                          for m, runs in continuous_runs.items()})
    paired_sensitivity = stats.paired_comparison(sensitivity_runs['repair_pointnet2'], sensitivity_runs['repair_main'],
                                                 num_resamples=bootstrap, seed=BOOTSTRAP_SEED)
    paired_continuous = (paired_sensitivity if all_valid else
                        stats.paired_comparison(continuous_runs['repair_pointnet2'], continuous_runs['repair_main'],
                                                num_resamples=bootstrap, seed=BOOTSTRAP_SEED))
    if old_group is not None:
        for method in METHODS:
            check_original_summary(continuous_tables[method], old_group[method], {k: k for k in CONTINUOUS}, method)
            if all_valid:
                check_original_summary(sensitivity_tables[method], old_group[method],
                                       {'success_0': 'success', 'background_failure_0': 'failed_non_target_rms'}, method)
        check_original_summary(paired_continuous, old_paired, {k: k for k in CONTINUOUS}, 'PN-minus-small', paired=True)
        if all_valid:
            check_original_summary(paired_sensitivity, old_paired, {'success_0': 'success'}, 'PN-minus-small/base', paired=True)
    return {'continuous': continuous_tables, 'sensitivity': sensitivity_tables,
            'paired_continuous': paired_continuous, 'paired_sensitivity': paired_sensitivity,
            'counts': counts, 'all_records_valid': all_valid,
            'original_continuous_and_paired_summary_verified': old_group is not None,
            'original_tau_pointwise_success_verified': True}


def flatten(tables):
    continuous, sensitivity, paired = [], [], []
    for protocol in PROTOCOLS:
        for operator in OPERATORS:
            for mode in MODES:
                group = tables[protocol][f'{operator}/{mode}']
                context = dict(protocol=protocol, operator=operator, weight_mode=mode)
                for method in METHODS:
                    a, b = group['continuous'][method], group['sensitivity'][method]
                    for metric in CONTINUOUS:
                        continuous.append({**context, 'method': method, 'metric': metric,
                            'mean': a['mean'][metric], 'ci_low': a['ci'][metric][0], 'ci_high': a['ci'][metric][1],
                            'seed_std': a['seed_std'][metric], **{k: a[k] for k in ('n_objects', 'n_targets', 'n_seeds')}})
                    for i, tau in enumerate(TAUS):
                        metric, failure = f'success_{i}', f'background_failure_{i}'
                        sensitivity.append({**context, 'method': method, 'tau': tau, 'mean': b['mean'][metric],
                            'ci_low': b['ci'][metric][0], 'ci_high': b['ci'][metric][1], 'seed_std': b['seed_std'][metric],
                            **{k: b[k] for k in ('n_objects', 'n_targets', 'n_seeds')},
                            'fail_non_target_rate': b['mean'][failure],
                            'fail_non_target_ci_low': b['ci'][failure][0], 'fail_non_target_ci_high': b['ci'][failure][1],
                            'targetcriteria_pass_rate': b['mean']['targetcriteria_pass'],
                            'targetcriteria_pass_ci_low': b['ci']['targetcriteria_pass'][0],
                            'targetcriteria_pass_ci_high': b['ci']['targetcriteria_pass'][1],
                            'empty_selection_rate': b['mean']['empty_selection'], 'invalid_rate': b['mean']['invalid']})
                for kind in ('continuous', 'sensitivity'):
                    result = group['paired_' + kind]
                    choices = [(k, k, None) for k in CONTINUOUS] if kind == 'continuous' else [(f'success_{i}', 'success', tau) for i, tau in enumerate(TAUS)]
                    for key, metric, tau in choices:
                        paired.append({**context, 'analysis': kind, 'method': 'repair_pointnet2', 'baseline': 'repair_main',
                            'metric': metric, 'tau': tau, 'mean': result['mean'][key],
                            'ci_low': result['paired_ci'][key][0], 'ci_high': result['paired_ci'][key][1],
                            **{k: result[k] for k in ('n_objects', 'n_targets', 'method_n_seeds', 'baseline_n_seeds')}})
    return continuous, sensitivity, paired


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def report(summary):
    lines = ['# E5 continuous outcomes and background-tolerance sensitivity', '',
             '**Post-hoc seen-validation analysis. The original tau=0.002 results and source files are unchanged.**', '',
             'This analysis recomputes target/object/category statistics from saved per-target edit records; it does not rerun geometry, '
             'inference, or training. All five methods, both protocols, both operators and both weight modes are retained. '
             'Completion is interpreted relative to 1 (closer to 1 is preferable); target NRMSE and normalized background RMS are lower-is-better.', '',
             'Continuous metrics retain empty selections, exclude only geometrically invalid cases with undefined metrics, and report those counts. '
             'Sensitivity success requires a valid, nonempty selection, completion in [0.8,1.2], target NRMSE <=0.5, and background RMS <=tau times '
             'object height. Invalid and empty selections always fail. The background grid is fixed at 0.002, 0.005, 0.01, 0.02, 0.05; '
             'no best tau is selected and none replaces the original rule.', '',
             f"Original tau success was checked for all {summary['verification']['original_saved_records_checked']} stored target records "
             '(including deterministic-baseline copies); the baseline arrays are then collapsed to one deterministic run. '
             'All saved continuous means/intervals and PointNet++ minus small-network paired intervals were independently reproduced.', '',
             'Targets are averaged within each object and seed, then the three model seeds are averaged per object. Objects are resampled within '
             'each fixed category for 5,000 paired bootstrap draws, with categories weighted equally. The intervals do not incorporate training-seed '
             'uncertainty or repeated validation-selection uncertainty; seed SD is separate. Deterministic baselines have one run, not three fake seeds.', '',
             '## Continuous outcomes: all methods', '',
             '| Protocol | Edit | Weights | Method | Completion [95% CI] | Target NRMSE [95% CI] | Background RMS / height [95% CI] |',
             '|---|---|---|---|---|---|---|']
    for p in PROTOCOLS:
        for op in OPERATORS:
            for mode in MODES:
                for method in METHODS:
                    rows = [r for r in summary['continuous'] if (r['protocol'], r['operator'], r['weight_mode'], r['method']) == (p, op, mode, method)]
                    cells = [f"{r['mean']:.6f} [{r['ci_low']:.6f}, {r['ci_high']:.6f}]" for r in rows]
                    lines.append('| ' + ' | '.join([p, op, mode, method, *cells]) + ' |')
    lines += ['', '## Paired continuous differences: PointNet++ minus small', '',
              '| Protocol | Edit | Weights | Metric | Difference | Paired 95% CI |', '|---|---|---|---|---:|---|']
    for r in summary['paired']:
        if r['analysis'] == 'continuous':
            lines.append(f"| {r['protocol']} | {r['operator']} | {r['weight_mode']} | {r['metric']} | {r['mean']:+.6f} | [{r['ci_low']:+.6f}, {r['ci_high']:+.6f}] |")
    lines += ['', 'An interval containing zero does not establish equality or equivalence. Nonzero continuous differences are retained even when '
              'the original joint-success difference is inconclusive. Low joint-success rates alone do not establish that a floor effect explains '
              'an interval containing zero. Background and target-criterion failure rates describe distinct restrictions; they must be inspected together.', '',
              '## Full sensitivity data and scope', '',
              '- `continuous.csv`: 120 method/metric rows with means, object intervals and seed SD.',
              '- `sensitivity.csv`: 200 success-rate rows, all five taus, with intervals, background-failure rates, joint target-criterion pass rates, empty/invalid rates.',
              '- `paired.csv`: 24 continuous differences and 40 success-curve differences; positive success differences favor PointNet++, while negative error differences favor it.',
              '- `summary.json`: the same flat tables, full object/category/seed statistics, source-file hashes and exact protocol scope.', '',
              'Increasing tau makes the background constraint easier by definition; an increasing success curve is not improved model behavior. '
              'The joint target-criterion pass rate is an upper bound on success regardless of background tolerance. '
              'Intervals are pointwise and unadjusted for the many reported comparisons. Results concern these fixed 55 validation objects/categories, '
              'not final-test generalization, mesh connectivity, perceptual quality, or parameter/compute-matched architecture effects. '
              'Point-SAM retains its previously documented input-interface and external-pretraining limitations.']
    return '\n'.join(lines) + '\n'


def run(followup, baseline, output):
    followup, baseline, output = map(lambda p: Path(p).resolve(), (followup, baseline, output))
    require(not output.exists(), 'Output exists; refusing overwrite')
    hashes = {}
    def read_source(path):
        hashes[str(path)] = sha(path)
        return load(path)
    prior = read_source(followup / 'summary.json')
    old_main = read_source(baseline / 'main_summary.json')
    require(prior['test_evaluated'] is False and old_main['test_evaluated'] is False
            and prior['n_independent_objects'] == 55, 'Expected development-only original summaries')
    require(prior['baseline_main_summary_sha256'] == hashes[str(baseline / 'main_summary.json')],
            'Original baseline summary binding changed')
    sources, stored_count = {}, 0
    for protocol in PROTOCOLS:
        sources[protocol] = {method: {} for method in METHODS}
        for seed in SEEDS:
            b = read_source(baseline / 'runs/calibrated' / protocol / f'seed{seed}' / protocol / 'edit_records.json')
            pn = read_source(followup / protocol / f'seed{seed}' / 'edit_records.json')
            for method in METHODS:
                rows = {f'{op}/{mode}': pn[f'{op}/{mode}'] if method == 'repair_pointnet2' else b[f'{method}/{op}/{mode}']
                        for op in OPERATORS for mode in MODES}
                sources[protocol][method][str(seed)] = rows
                for key, records in rows.items():
                    expected_objects = prior['protocols'][protocol]['edits'][key][method]['objects']
                    actual_objects = {r['object_id']: r['category'] for r in records}
                    require(len(actual_objects) == 55 and actual_objects == {oid: r['category'] for oid, r in expected_objects.items()},
                            'Changed validation object/category set')
                    require(len(records) == {'text': 239, 'click': 460}[protocol], 'Changed protocol target count')
                    for row in records:
                        validate_original(row)
                    stored_count += len(records)
    tables = {p: {} for p in PROTOCOLS}
    for protocol in PROTOCOLS:
        for op in OPERATORS:
            for mode in MODES:
                key = f'{op}/{mode}'
                raw = {m: {s: rows[key] for s, rows in runs.items()} for m, runs in sources[protocol].items()}
                tables[protocol][key] = analyze_group(raw, prior['protocols'][protocol]['edits'][key],
                    prior['protocols'][protocol]['paired_pointnet2_minus'][key]['repair_main'])
                print(json.dumps({'completed': protocol + '/' + key, 'all_records_valid': tables[protocol][key]['all_records_valid']}), flush=True)
    continuous, sensitivity, paired = flatten(tables)
    require(len(continuous) == 120 and len(sensitivity) == 200 and len(paired) == 64, 'Incomplete output tables')
    for p in PROTOCOLS:
        for op in OPERATORS:
            for mode in MODES:
                for m in METHODS:
                    rows = [r for r in sensitivity if (r['protocol'], r['operator'], r['weight_mode'], r['method']) == (p, op, mode, m)]
                    require(all(a['mean'] <= b['mean'] + 1e-15 for a, b in zip(rows, rows[1:])), 'Nonmonotone mean curve')
                    require(all(r['mean'] <= r['targetcriteria_pass_rate'] + 1e-15 for r in rows), 'Success exceeds target-pass upper bound')
    require(all(sha(path) == digest for path, digest in hashes.items()), 'Original files changed during analysis')
    summary = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'complete_posthoc_validation_analysis', 'posthoc': True, 'test_evaluated': False,
        'n_independent_objects': 55, 'methods': list(METHODS), 'background_taus': list(TAUS),
        'original_background_tau': .002, 'best_tau_selected': False, 'original_results_modified': False,
        'fixed_other_criteria': {'completion_range': [.8, 1.2], 'max_target_nrmse': .5, 'valid_required': True, 'empty_is_failure': True},
        'aggregation': 'Targets within object per seed; average seeds per object; objects within category; equal category means.',
        'bootstrap': {'num_resamples': BOOTSTRAP, 'seed': BOOTSTRAP_SEED, 'alpha': .05, 'stratified_by_category': True,
                      'seeds_averaged_first': True, 'seed_uncertainty_in_ci': False, 'intervals': 'pointwise, not multiplicity-adjusted'},
        'continuous_invalid_policy': 'Undefined continuous metrics excluded and counted; empty valid selections retained.',
        'sensitivity_invalid_policy': 'All target records remain in the denominator; invalid and empty records always fail.',
        'rate_definition': 'Background failure = valid and background RMS > tau*height; target-pass = valid, nonempty and both fixed target criteria satisfied; all-target denominator.',
        'verification': {'original_saved_records_checked': stored_count, 'original_tau_pointwise_success_exact': True,
                         'original_background_failure_exact': True, 'all_original_continuous_summary_and_paired_ci_verified': True,
                         'summary_match_absolute_tolerance': 1e-12,
                         'all_records_valid': all(g['all_records_valid'] for t in tables.values() for g in t.values()),
                         'deterministic_baseline_seed_copies_equal': True, 'source_hashes_unchanged_after_analysis': True},
        'provenance': {'input_file_sha256': hashes, 'script_sha256': sha(__file__), 'stats_module_sha256': sha(stats.__file__),
                       'numpy_version': np.__version__, 'source_data_access': 'Saved seen-val JSON records only; no original dataset or checkpoint arrays opened.'},
        'continuous': continuous, 'sensitivity': sensitivity, 'paired': paired, 'tables': tables}
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'summary.json', summary)
    for name, rows in [('continuous', continuous), ('sensitivity', sensitivity), ('paired', paired)]:
        write_csv(output / (name + '.csv'), rows)
    (output / 'REPORT.md').write_text(report(summary))
    write(output / 'provenance.json', summary['provenance'])
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('followup', 'baseline', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    result = run(**vars(parser.parse_args(argv)))
    print(json.dumps({'status': result['status'], 'continuous_rows': len(result['continuous']),
                      'sensitivity_rows': len(result['sensitivity']), 'paired_rows': len(result['paired']),
                      'verification': result['verification']}))


if __name__ == '__main__':
    main()
