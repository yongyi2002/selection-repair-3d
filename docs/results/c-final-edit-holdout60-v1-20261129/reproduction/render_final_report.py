#!/usr/bin/env python3
"""Render completed, registered final outputs only; never reads rows or arrays.

All statistical values and success decisions are copied from RESULT.json.
No new contrasts, resampling, model calls, solver calls or selection occur.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

METHODS = ('C1', 'C2', 'C3', 'C4', 'A', 'B')
METRICS = ('balanced_error', 'target_error', 'far_background_displacement',
           'completion_deviation', 'local_distortion', 'completion', 'background_error')
GUARDS = METRICS[1:5]
ROLES = {'B-C4': 'primary', 'A-C4': 'secondary', 'A-B': 'descriptive'}
NAMES = {'C1': 'LBS + repaired hard mask', 'C2': 'Hard ARAP + raw prompt',
         'C3': 'Hard ARAP + repaired hard mask', 'C4': 'Accepted soft-ARAP cache',
         'A': 'Revision-4 network A', 'B': 'Revision-4 network B (primary method)'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def number(x):
    require(not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x),
            'A reported statistic is not a finite number')
    return f'{x:.6f}'


def table(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |',
            '| ' + ' | '.join('---' for _ in headers) + ' |'] + [
        '| ' + ' | '.join(str(x).replace('|', '\\|') for x in row) + ' |' for row in rows]


def write_csv(path, headers, rows):
    with Path(path).open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('result', 'integrity', 'receipt', 'plan', 'batch-log', 'preflight', 'out'):
        cli.add_argument('--' + name, type=Path, required=True)
    args = cli.parse_args()
    # The script may write only below this reporting directory, not into the batch.
    allowed = Path(__file__).resolve().parent
    out = args.out.resolve()
    require(allowed in out.parents, 'Output must be a NEW child of the renderer reporting directory')
    require(not out.exists(), 'Refusing to overwrite a report')
    inputs = {k: getattr(args, k) for k in ('result', 'integrity', 'receipt', 'plan', 'preflight')}
    r, audit, receipt, plan, preflight = [read(inputs[k]) for k in inputs]
    events = [json.loads(line) for line in args.batch_log.read_text().splitlines() if line.strip()]
    plan_sha = sha(args.plan)
    require(r['complete'] is True and receipt['complete'] is True and audit['passed'] is True,
            'Completed results, receipt and passed integrity audit are required')
    require(all(x['rehearsal'] is False for x in (r, receipt, audit, preflight)),
            'This renderer accepts only the completed formal batch')
    require(all(x['plan_sha256'] == plan_sha for x in (r, receipt, audit, preflight)),
            'Inputs belong to different registrations')
    require(plan['confirmed'] is True and plan['A_confirmation'] and plan['C_confirmation']
            and plan['A_separate_release'], 'Released registration required')
    require([e['event'] for e in events] == ['started', 'finished'],
            'Expected one successful started -> finished batch, without retries')
    require(events[0]['plan_sha256'] == plan_sha
            and events[0]['preflight_sha256'] == sha(args.preflight)
            and events[-1]['receipt_sha256'] == sha(args.receipt)
            and events[-1]['manifest_sha256'] == r['source_batch_manifest_sha256'],
            'Batch log identity mismatch')
    require(preflight['git_head'] == plan['execution_commit']
            and preflight['git_status_porcelain'] == ''
            and preflight['shared_memory_probe_passed'] is True
            and preflight['paths_absent_before_preflight'] is True,
            'Preflight identity or gates failed')
    require(r['counts'] == receipt['counts'] == plan['expected_rows'], 'Method coverage mismatch')
    require(receipt['total_conditions'] == audit['conditions'] == sum(plan['expected_rows'].values()),
            'Condition total mismatch')
    require(r['objects'] == receipt['objects'] == audit['objects'] == plan['objects'] == 60
            and r['valid_targets'] == receipt['valid_targets'] == audit['valid_targets']
            == plan['valid_targets'] == 496, 'Formal population mismatch')
    require(receipt['C4_recomputed'] is False and audit['network_or_solver_calls'] == 0,
            'Unexpected C4 re-solve or post-audit model/solver call')
    require(r['model_or_solver_run'] is False and r['selection_performed'] is False
            and r['noninferiority_claim'] is False, 'Unexpected analysis behavior')
    require(set(r['category_macro']) == set(METHODS), 'Expected all six methods')
    require(set(r['success']) == set(ROLES), 'Unexpected success comparison')
    comparisons = {(x['comparison'], x['metric']): x for x in r['comparisons']}
    require(len(comparisons) == len(r['comparisons']) == 21
            and set(comparisons) == {(c, m) for c in ROLES for m in METRICS},
            'Missing, duplicate or unregistered contrasts')
    means = []
    for method in METHODS:
        require(set(r['category_macro'][method]) == set(METRICS), 'Metric coverage mismatch')
        row = {'method': method, 'description': NAMES[method],
               'role': 'descriptive control' if method in ('C1', 'C2', 'C3')
               else ('fixed geometric reference' if method == 'C4'
                     else ('secondary network' if method == 'A' else 'primary network')),
               'conditions': receipt['counts'][method]}
        for metric in METRICS:
            number(r['category_macro'][method][metric])
            row[metric] = r['category_macro'][method][metric]
        means.append(row)
    ordered_comparisons = []
    decisions = []
    for comparison, role in ROLES.items():
        success = r['success'][comparison]
        require(success['role'] == role and type(success['registered_success']) is bool
                and type(success['primary_interval_below_zero']) is bool
                and set(success['guard_worsening_detected']) <= set(GUARDS),
                'Malformed stored success decision')
        decisions.append({'comparison': comparison, 'role': role,
                          'primary_interval_below_zero': success['primary_interval_below_zero'],
                          'guard_worsening_detected': ';'.join(success['guard_worsening_detected']),
                          'registered_success': success['registered_success'],
                          'decision_source': 'verbatim RESULT.json; descriptive A-B is not an overall success claim'})
        for metric in METRICS:
            row = comparisons[(comparison, metric)]
            require(row['role'] == role, 'Comparison role changed')
            for field in ('difference', 'ci95_low', 'ci95_high'):
                number(row[field])
            require(row['ci95_low'] <= row['ci95_high'], 'Reversed CI')
            ordered_comparisons.append(row)
    lines = ['# Final revision-4 editing evaluation', '',
             'Completed once-only evaluation on the new held-out population. '
             'This report renders registered saved results; it performs no model forward, '
             'geometric solve, new comparison, resampling or method selection.', '',
             f"Population: **{plan['objects']} objects, {plan['valid_targets']} common-valid targets, "
             f"{receipt['total_conditions']:,} method × condition records**. "
             'Target totals already include every object; do not multiply by 60 again.', '',
             'This is the separate edit-extension holdout of new objects from seen categories. The original selection-repair test was not rerun; this batch is not an unseen-category Q2 experiment.', '',
             '## Registered decision', '']
    for comparison in ('B-C4', 'A-C4'):
        decision = r['success'][comparison]
        lines += [f"- **{comparison}, {ROLES[comparison]}: registered_success = "
                  f"{str(decision['registered_success']).lower()}** (copied unchanged from RESULT.json).",
                  f"  Balanced-error interval wholly below zero: "
                  f"{str(decision['primary_interval_below_zero']).lower()}. "
                  'Guard worsening detected: ' + (', '.join(decision['guard_worsening_detected']) or 'none') + '.']
    lines += ['', 'The primary decision remains B−C4. A−C4 is secondary; A−B and C1–C3 '
              'are descriptive and cannot replace the registered primary comparison. '
              'A lower balanced-error mean alone is not evidence of overall superiority when '
              'the registered multi-metric success criterion fails.', '',
              '## All six methods: category-macro means', '',
              'Error, deviation and distortion metrics are lower-is-better. Completion has target 1; '
              'a signed change in completion is not itself a quality ranking. Values below are display-rounded; '
              'CSV files preserve the stored numerical values.', '',
              'Target/background error are regional RMS position errors relative to the teacher, normalized by drag length; balanced error is their equally weighted average. Far-background displacement measures movement relative to the input beyond the frozen target-distance boundary. Completion deviation is |completion−1|. Local distortion is the frozen relative background-graph-edge length-change proxy; it is not a mesh-connectivity or visual-quality guarantee.', '']
    lines += table(['Method', 'Role'] + list(METRICS), [[x['method'], x['role']] +
                   [number(x[m]) for m in METRICS] for x in means])
    for comparison in ('B-C4', 'A-C4', 'A-B'):
        lines += ['', f'## {comparison}: {ROLES[comparison]} registered contrast', '',
                  'Differences are left minus right. These are the intervals already stored in RESULT.json; '
                  'no new intervals are calculated here.', '']
        rows = []
        for metric in METRICS:
            x = comparisons[(comparison, metric)]
            guard = metric in GUARDS
            rows.append([metric, 'yes' if guard else 'no', number(x['difference']),
                         f"[{number(x['ci95_low'])}, {number(x['ci95_high'])}]",
                         ('yes' if metric in r['success'][comparison]['guard_worsening_detected'] else 'no')
                         if guard else 'not a guard'])
        lines += table(['Metric', 'Guard', 'Difference', '95% paired CI', 'Stored guard worsening'], rows)
    lines += ['', '## Run identity and audit', '',
              f"- Registration SHA-256: `{plan_sha}`.",
              f"- Execution commit: `{plan['execution_commit']}`; preflight working tree was clean.",
              f"- Batch: `{events[0]['utc']}` → `{events[-1]['utc']}` (UTC).",
              f"- Integrity audit: passed; {audit['all_output_file_hashes_verified']} output hashes verified; "
              f"clamped control maximum error {audit['clamped_control_maximum_error']}.",
              '- C4 bodies were reused without a new solve. A/B raw and clamped float64 coordinates '
              'were saved during the original forward, retaining delivered point order.',
              '- C1–C3 public geometric APIs expose clamped coordinates only; unavailable raw outputs '
              'are not fabricated. C4 retains its accepted cached coordinates.',
              '- Runtime is diagnostic only. Whole-batch duration is not per-method latency or network B '
              'end-to-end time. B depends on C4 precomputation; that cost cannot be omitted from '
              'end-to-end accounting. No speedup claim is made.',
              '- C2 is evaluated once per target/drag. Repair seeds are averaged inside each object, '
              'as are editing seeds for networks; objects are averaged within categories, then categories equally.',
              '- Paired category-stratified object bootstrap: ' + json.dumps(r['bootstrap'], sort_keys=True) + '.',
              f"- Shared bootstrap index digest: `{r['shared_bootstrap_indices_sha256']}`.",
              '- Editing controls and drags are supplied by the frozen reference protocol and held fixed across methods; this evaluation does not establish automatic handle selection or unrestricted real-user interaction reliability.',
              '- No noninferiority claim, post-result tuning, new arm or model selection is introduced.', '',
              'Authorization/provenance is reproduced in `PROVENANCE.json`, with input document hashes. '
              'A’s C4 acceptance was of metadata/evidence; it did not claim an independent download '
              'or pointwise audit of cache bodies.', '']
    provenance = {'renderer': str(Path(__file__).resolve()), 'renderer_sha256': sha(__file__),
                  'input_files': {k: {'path': str(path.resolve()), 'sha256': sha(path)} for k, path in inputs.items()},
                  'batch_log': {'path': str(args.batch_log.resolve()), 'sha256': sha(args.batch_log)},
                  'execution_commit': plan['execution_commit'], 'release_provenance': plan.get('release_provenance'),
                  'A_confirmation': plan['A_confirmation'], 'B_review': plan.get('B_review'),
                  'C_confirmation': plan['C_confirmation'], 'A_separate_release': plan['A_separate_release'],
                  'accepted_C4_delivery': plan.get('accepted_C4_delivery'),
                  'registered_success_verbatim': r['success'], 'new_contrasts_or_selection': False,
                  'models_solvers_rows_or_arrays_read': False}
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/'METHOD_MEANS.csv', ['method', 'description', 'role', 'conditions'] + list(METRICS), means)
    write_csv(out/'REGISTERED_COMPARISONS.csv', ['comparison', 'role', 'metric', 'difference', 'ci95_low', 'ci95_high'], ordered_comparisons)
    write_csv(out/'STORED_SUCCESS.csv', ['comparison', 'role', 'primary_interval_below_zero',
                                     'guard_worsening_detected', 'registered_success', 'decision_source'], decisions)
    (out/'REPORT.md').write_text('\n'.join(lines))
    (out/'PROVENANCE.json').write_text(json.dumps(provenance, indent=2, allow_nan=False)+'\n')
    manifest = {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    (out/'FILES_SHA256.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({'rendered': True, 'output': str(out), 'methods': 6,
                      'registered_comparison_metric_rows': 21, 'new_contrasts': 0,
                      'model_or_solver_calls': 0}))


if __name__ == '__main__':
    main()
