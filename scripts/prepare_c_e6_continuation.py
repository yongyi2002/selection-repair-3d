#!/usr/bin/env python3
"""Prepare an audited E6 continuation selection and cost ledger, entirely offline.

Use beside aws_e6.py in CloudShell, or from this checkout. The strict summary
must have been produced with original objects/manifest and B reference checks.
No AWS API, subprocess, training, checkpoint loading, or NumPy is used here.
"""
import argparse
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_DOWN
import hashlib
import importlib.util
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def driver_module(path=None):
    candidates = ([Path(path)] if path else [Path(__file__).with_name('aws_e6.py'),
                  Path(__file__).resolve().parents[1] / 'src/srepair/eval/aws_e6.py'])
    selected = next((p for p in candidates if p.is_file()), None)
    if selected is None:
        raise FileNotFoundError('Put aws_e6.py beside this script or supply --driver')
    spec = importlib.util.spec_from_file_location('c_e6_offline_driver', selected)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cost_ledger(prior_cost='1.503904109589041', total_cap='5'):
    try:
        prior, cap = Decimal(str(prior_cost)), Decimal(str(total_cap))
    except InvalidOperation as exc:
        raise ValueError('Costs must be finite decimal amounts') from exc
    require(prior.is_finite() and cap.is_finite() and cap > 0 and 0 <= prior <= cap,
            'Require a positive total cap and 0 <= prior cost <= cap')
    remaining = cap - prior
    next_cap = remaining.quantize(Decimal('.01'), rounding=ROUND_DOWN)
    return {'total_cap_usd': str(cap), 'prior_conservative_cost_usd': str(prior),
            'remaining_budget_usd_exact': str(remaining), 'next_job_budget_usd': str(next_cap),
            'note': 'Offline conservative reservation, not a live AWS bill. Retained resources and any other jobs must remain included; the total cap does not reset per job.'}


def prepare(summary_path, plan_path, job_id, *, driver=None,
            prior_cost='1.503904109589041', total_cap='5'):
    aws = driver_module(driver)
    summary_path, plan_path = Path(summary_path).resolve(), Path(plan_path).resolve()
    summary, plan = load(summary_path), load(plan_path)
    expected = aws.registered_run_ids()
    require(plan.get('mode') == 'b_main_pca64' and plan.get('test_evaluated') is False,
            'Expected the original development-only E6 plan')
    runs = [r for r in plan.get('runs', []) if r.get('stage') == 'development']
    require([r.get('name') for r in runs] == expected, 'Source plan must contain the exact original 18-run order')
    require(all(r.get('config', {}).get('steps') == 4000 for r in runs), 'Source plan must register 4000 steps per run')
    require(len(set(plan.get('val_ids', []))) == 55, 'Source plan must declare 55 distinct validation objects')
    recorded = summary.get('plans', [])
    plan_sha = sha(plan_path)
    require(recorded and all(r.get('sha256') == plan_sha for r in recorded),
            'Summary plan hashes do not match the supplied original plan; do not mix jobs here')
    # Absolute paths in the summary may belong to a different extraction host;
    # byte identity binds the supplied plan without trusting those old paths.
    status = load(plan_path.parent / 'status.json').get('status')
    require(status in ('complete', 'budget_blocked', 'failed'),
            'Source runner must have a terminal status; do not use a live/planned snapshot')
    require(summary.get('expected_full_runs') == 18 and summary.get('test_arrays_read') is False,
            'Summary scope/test-access evidence is unexpected')
    inventory = summary.get('runs', [])
    names = [r.get('run_id') for r in inventory]
    require(len(names) == 18 and len(set(names)) == 18 and set(names) == set(expected),
            'Summary must contain each registered run exactly once')
    table = {r['run_id']: r for r in inventory}
    declared = {r['name']: r['config'] for r in runs}
    completed, evidence = [], {}

    def safe(path):
        require(path.resolve().is_relative_to(plan_path.parent), 'Artifact path escapes original result directory')
        return path

    for name in expected:
        row = table[name]
        candidates = row.get('candidates', []) + row.get('other_incomplete_candidates', [])
        require(all(c.get('status') == 'not_present' for c in candidates),
                'Incomplete/invalid/conflicting candidate requires review: ' + name)
        if row.get('status') in ('missing_or_incomplete', 'not_present'):
            require(not (plan_path.parent / 'development' / name).exists(),
                    'A supposedly unexecuted run now has artifacts; regenerate the summary: ' + name)
            continue
        require(row.get('status') == 'complete_artifacts' and not row.get('errors'),
                'Only verified complete artifacts or genuinely not-present runs are accepted: ' + name)
        require(row.get('prediction_arrays') == 55 and row.get('updates') == 4000
                and row.get('test_arrays_read') is False
                and row.get('reported_metric_aggregation_verified') is True,
                'Completed run lacks full 4000-step/55-array evidence: ' + name)
        require(row.get('input_verification', {}).get('checked_actual_files') is True
                and row.get('input_verification', {}).get('point_order_checked_against_source') is True
                and row.get('b_reference_comparison', {}).get('checked') is True
                and row.get('b_reference_comparison', {}).get('audit_fields_match') is True,
                'Run the strict summary with original objects/manifest and B references first: ' + name)
        audit_record = row.get('completion_evidence', {})
        require(audit_record.get('status') == 'complete' and audit_record.get('updates') == 4000,
                'Missing completion_evidence: ' + name)
        folder = safe(plan_path.parent / 'development' / name)
        for filename, field in (('audit.json', 'audit_sha256'), ('results.json', 'results_sha256'),
                                ('checkpoint.pt', 'checkpoint_sha256')):
            require(sha(safe(folder / filename)) == audit_record.get(field),
                    'Artifact changed after strict summary: ' + name + '/' + filename)
        require(load(folder / 'config.json') == declared[name], 'Run configuration differs from source plan: ' + name)
        require(load(folder / 'audit.json').get('updates') == 4000
                and load(folder / 'results.json').get('status') == 'complete',
                'Actual training artifacts do not confirm completion: ' + name)
        predictions = row.get('prediction_sha256', {})
        require(set(predictions) == set(plan['val_ids']), 'Summary prediction identity mismatch: ' + name)
        prediction_root = safe(folder / 'val/identity')
        require({p.stem for p in prediction_root.glob('*.npy')} == set(predictions),
                'Validation prediction files changed after summary: ' + name)
        for oid, digest in predictions.items():
            require(Path(oid).name == oid and oid not in ('.', '..'), 'Unsafe validation object ID')
            require(sha(safe(prediction_root / (oid + '.npy'))) == digest,
                    'Validation prediction changed after summary: ' + name + '/' + oid)
        completed.append(name)
        evidence[name] = {key: audit_record[key] for key in
            ('status', 'updates', 'audit_sha256', 'results_sha256', 'checkpoint_sha256')}
    require(summary.get('completed_full_runs') == len(completed), 'Summary completion count is inconsistent')
    remaining = [name for name in expected if name not in completed]
    require(remaining, 'All 18 registered runs are complete; no continuation should be launched')
    selection = {'version': 1, 'source_job_id': job_id, 'source_plan_sha256': plan_sha,
                 'completed_run_ids': completed, 'run_ids': remaining, 'completion_audits': evidence}
    aws.validate_run_selection(selection)
    ledger = cost_ledger(prior_cost, total_cap)
    require(Decimal(ledger['next_job_budget_usd']) > 0, 'No positive remaining launch budget')
    ledger.update(created_utc=datetime.now(timezone.utc).isoformat(), source_job_id=job_id,
                  source_plan_sha256=plan_sha, source_summary_sha256=sha(summary_path),
                  completed_runs=len(completed), remaining_runs=len(remaining), source_runner_status=status,
                  aws_operations_performed=False)
    return selection, ledger


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--source-plan', type=Path, required=True)
    parser.add_argument('--source-job-id', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget-output', type=Path)
    parser.add_argument('--driver', type=Path)
    parser.add_argument('--prior-cost-usd', default='1.503904109589041')
    parser.add_argument('--total-cap-usd', default='5')
    args = parser.parse_args(argv)
    budget_path = args.budget_output or args.output.with_suffix('.budget.json')
    require(args.output.resolve() != budget_path.resolve(), 'Selection and ledger require different files')
    if args.output.exists() or budget_path.exists():
        raise FileExistsError('Refusing to overwrite an existing selection or ledger')
    selection, ledger = prepare(args.summary, args.source_plan, args.source_job_id,
        driver=args.driver, prior_cost=args.prior_cost_usd, total_cap=args.total_cap_usd)
    for path, value in ((args.output, selection), (budget_path, ledger)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as stream:
            stream.write(json.dumps(value, indent=2) + '\n')
    print(json.dumps({'selection': str(args.output), 'budget_ledger': str(budget_path),
                     'completed': len(selection['completed_run_ids']), 'remaining': len(selection['run_ids']),
                     'next_job_budget_usd': ledger['next_job_budget_usd'], 'aws_operations_performed': False}))


if __name__ == '__main__':
    main()
