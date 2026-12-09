#!/usr/bin/env python3
"""Read-only E6 artifact inventory; accepts one or more extracted result roots.

Example: python scripts/summarize_c_e6_runs.py extracted_job1 extracted_job2 \
  --json review/e6.json --markdown review/E6.md \
  --objects data/v21_release/simulator_v21/objects \
  --manifest data/v21_release/simulator_v21/bulk500.json \
  --b-reference data/b_e6_reference_20261125

Requires NumPy only. Does not load checkpoint pickle/state, train, infer, unpack
archives, tune thresholds, or read test arrays. A verified artifact is not an
independent reproduction of training/inference or a fresh-test result.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ARMS = {'b_dino': ('real', 'pca64', 'E2'), 'a_no_dino': ('real', 'none', 'E2'),
        'sim': ('sim', 'none', 'E3')}
EXPECTED = [f'{p}__{a}__pointnet2__seed{s}' for p in ('text', 'click') for a in ARMS for s in range(3)]
METRICS = ('iou', 'precision', 'recall')
HASH_FIELDS = ('sample_schedule_sha256', 'manifest_sha256', 'train_ids_sha256',
               'train_ids', 'val_ids', 'source_counts', 'updates',
               'train_files_sha256', 'val_files_sha256', 'model_code_sha256')


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, positive=False):
    return type(value) in (int, float) and math.isfinite(value) and (value > 0 if positive else value >= 0)


def inside(path, root):
    require(path.resolve().is_relative_to(root.resolve()), 'Artifact path escapes result root')
    return path


def check_run(item, plan, plan_root, *, objects=None, manifest=None, b_reference=None, cache=None):
    """No checkpoint deserialization; all claims are explicit in the result."""
    name = item['name']
    cache = {} if cache is None else cache
    require(name in EXPECTED and item['stage'] == 'development', 'Unregistered run identity')
    protocol, arm, _, seed_text = name.split('__')
    seed, settings = int(seed_text[4:]), ARMS[arm]
    folder = inside(plan_root / 'development' / name, plan_root)
    row = {'run_id': name, 'protocol': protocol, 'arm': arm, 'seed': seed, 'folder': str(folder),
           'status': 'incomplete_or_invalid', 'errors': [], 'warnings': [],
           'checkpoint_state_inspected': False, 'independent_inference_performed': False,
           'metrics_recomputed_from_gt': False, 'test_arrays_read': False}
    if not folder.exists():
        row.update(status='not_present', errors=['Registered development run directory absent'])
        return row
    try:
        cfg, result, audit = (load(inside(folder / n, plan_root)) for n in ('config.json', 'results.json', 'audit.json'))
        require(cfg == item['config'], 'Run config differs from registered config')
        required = {'protocol': protocol, 'seed': seed, 'backbone': 'pointnet2', 'source': settings[0],
                    'dino': settings[1], 'steps': 4000, 'points': 2048, 'batch_size': 4,
                    'head': 'direct', 'representation': 'raw', 'parameter_matched': False,
                    'bce_weight': 1.0, 'dice_weight': 1.0, 'transforms': ['identity']}
        require(all(cfg.get(k) == v for k, v in required.items()), 'Unexpected registered model/protocol/arm configuration')
        require(result.get('status') == 'complete' and audit.get('updates') == 4000, 'Training is not complete at 4000 updates')
        trace = result.get('trace', [])
        require(trace and trace[-1].get('step') == 4000, 'Missing final 4000-step trace')
        require(all(number(r.get('elapsed_seconds')) and number(r.get('loss')) for r in trace), 'Invalid training trace')
        require(number(result.get('elapsed_seconds')), 'Invalid recorded elapsed time')
        require(audit.get('test_arrays_read') is False and plan.get('test_evaluated') is False, 'Audit does not exclude test access')
        require(audit.get('sample_schedule_sha256') and audit.get('train_ids_sha256')
                and all(audit.get(k) for k in ('train_files_sha256', 'val_files_sha256', 'model_code_sha256')),
                'Training/input provenance audit is missing')
        require(audit.get('manifest_sha256') == plan['manifest_sha256'], 'Manifest identity differs from registration')
        for split, count in (('train', 290), ('val', 55)):
            ids = audit.get(split + '_ids', [])
            require(len(ids) == count and len(set(ids)) == count and set(ids) == set(plan[split + '_ids']), 'Wrong ' + split + ' object set')
        require(not set(audit['train_ids']) & set(audit['val_ids']), 'Train/val overlap')
        expected_sources = {'real': 0, 'sim': 0, 'legacy': 0}
        expected_sources[cfg['source']] = 16000
        require(audit.get('source_counts') == expected_sources, 'Training source sample budget mismatch')
        params = 178689 if cfg['dino'] == 'pca64' else 172545
        require(result.get('parameters') == audit.get('parameters') == params, 'Unexpected PointNet++ parameter count')
        checkpoint = inside(folder / 'checkpoint.pt', plan_root)
        require(checkpoint.is_file() and checkpoint.stat().st_size > 0, 'Checkpoint absent/empty')
        checkpoint_sha = sha(checkpoint)
        pred_dir = folder / 'val' / 'identity'
        exported, metrics = load(inside(pred_dir / 'config.json', plan_root)), load(inside(pred_dir / 'metrics.json', plan_root))
        require(exported.get('checkpoint_sha256') == checkpoint_sha, 'Predictions are not bound to actual checkpoint bytes')
        require(exported.get('config') == cfg, 'Prediction export config mismatch')
        require(exported.get('split') == 'val' and exported.get('transform') == 'identity'
                and exported.get('protocol') == protocol and exported.get('evaluation_source') == 'real', 'Wrong prediction split/protocol/source')
        require(exported.get('format_version') == 1 and exported.get('dtype') == 'float32'
                and exported.get('point_order') == 'points.npy'
                and exported.get('row_order') == 'meta.json/' + ('set_targets' if protocol == 'text' else 'instance_targets'), 'Unsupported prediction contract')
        threshold = result['output_threshold']
        require(number(threshold) and 0 < threshold < 1 and threshold == exported['output_threshold']
                and threshold in cfg['output_thresholds'], 'Frozen threshold mismatch')
        threshold_table = result['threshold_selection']
        require(len(threshold_table) == len(set(cfg['output_thresholds']))
                and {r['threshold'] for r in threshold_table} == set(cfg['output_thresholds']), 'Threshold grid mismatch')
        require(all(number(r.get('seen_val_category_macro_iou')) and r['seen_val_category_macro_iou'] <= 1 for r in threshold_table), 'Invalid threshold-selection metric')
        chosen = max(threshold_table, key=lambda r: (r['seen_val_category_macro_iou'], -abs(r['threshold']-.5), -r['threshold']))
        require(chosen['threshold'] == threshold, 'Frozen threshold violates B selection key')
        entries = exported['objects']
        require(set(entries) == set(audit['val_ids']) == {p.stem for p in pred_dir.glob('*.npy')}, 'Expected all and only 55 val probability arrays')
        prediction_hashes, target_counts = {}, {}
        for oid, meta in entries.items():
            require(Path(oid).name == oid and oid not in ('.', '..'), 'Unsafe object ID')
            path = inside(pred_dir / (oid + '.npy'), plan_root)
            value = np.load(path, allow_pickle=False)
            require(value.dtype == np.float32 and value.shape == tuple(meta['shape'])
                    == (len(meta['targets']), 2048) and value.shape[0] > 0
                    and np.isfinite(value).all() and np.all((value >= 0) & (value <= 1)), 'Invalid probability array: ' + oid)
            require(meta.get('seen') is True, 'Prediction export contains unseen object')
            prediction_hashes[oid] = sha(path)
            require(prediction_hashes[oid] == meta['sha256'], 'Probability SHA mismatch: ' + oid)
            target_counts[oid] = len(value)
            if objects:
                original = load(inside(objects / oid / 'meta.json', objects))
                target_key = 'set_targets' if protocol == 'text' else 'instance_targets'
                require(original['split'] == 'val' and original['seen'] is True
                        and original['category'] == meta['category'] and original[target_key] == meta['targets'], 'Original target order/metadata mismatch')
        require(sum(target_counts.values()) == plan['val_targets'][protocol], 'Target count differs from plan')
        # Recompute aggregation from saved metric rows, not IoU from GT labels.
        grouped, seen_targets = defaultdict(list), set()
        for r in metrics['targets']:
            oid, index = r['object_id'], r['target_index']
            require(oid in entries and type(index) is int and 0 <= index < target_counts[oid]
                    and (oid, index) not in seen_targets and r.get('seen') is True
                    and r['category'] == entries[oid]['category'], 'Invalid/duplicate target metric identity')
            require(all(number(r.get(k)) and r[k] <= 1 for k in METRICS), 'Invalid recorded target metric')
            seen_targets.add((oid, index)); grouped[oid].append([r[k] for k in METRICS])
        require(len(seen_targets) == sum(target_counts.values()), 'Missing per-target metrics')
        cats = defaultdict(list)
        for oid, values in grouped.items():
            cats[entries[oid]['category']].append(np.mean(values, axis=0))
        macro = dict(zip(METRICS, np.mean([np.mean(v, axis=0) for v in cats.values()], axis=0).tolist()))
        reported = metrics['all']['category_macro']
        require(all(abs(macro[k] - reported[k]) <= 1e-12 for k in METRICS), 'Reported metrics fail category-macro aggregation')
        require(result['evaluation']['identity']['all'] == metrics['all'], 'Results/export metric mismatch')
        require(metrics['all']['n_objects'] == 55 and metrics['all']['n_targets'] == len(seen_targets), 'Reported metric counts mismatch')
        require(abs(chosen['seen_val_category_macro_iou'] - macro['iou']) <= 1e-12, 'Threshold table and selected IoU disagree')
        if cfg['dino'] != 'none':
            pca, pa = inside(folder / 'pca.npz', plan_root), load(inside(folder / 'pca.json', plan_root))
            require(sha(pca) == plan['pca_sha256'] == pa['pca_sha256'], 'PCA bytes mismatch')
            require(pa['train_ids_sha256'] == audit['train_ids_sha256'] and pa['manifest_sha256'] == plan['manifest_sha256'], 'PCA training scope mismatch')
            require(pa == audit['pca'] and number(pa.get('feature_scale'), positive=True), 'PCA/scale audit mismatch')
        input_status = {'checked_actual_files': False, 'verified_unique_hashes': 0,
                        'point_order_checked_against_source': bool(objects), 'reason': 'No --objects/--manifest supplied'}
        if objects:
            require(manifest and sha(manifest) == audit['manifest_sha256'], 'Local manifest is missing or mismatched')
            admitted = {r['object_id']: r for r in load(manifest)['objects'] if r['split'] in ('train', 'val') and r['seen'] is True}
            verified_paths = set()
            for split in ('train', 'val'):
                allowed = set(audit[split + '_ids'])
                require(all(oid in admitted and admitted[oid]['split'] == split for oid in allowed), 'Local split mismatch')
                hashed = audit.get(split + '_files_sha256', {})
                require(hashed, 'Missing input hashes')
                for file_name, expected in hashed.items():
                    if file_name == '../status.json':
                        path = objects.parent / 'status.json'
                    else:
                        pieces = Path(file_name).parts
                        require(len(pieces) == 2 and pieces[0] in allowed and pieces[1] not in ('.', '..'), 'Unsafe/non-development audited input')
                        path = inside(objects / file_name, objects)
                    key = str(path.resolve())
                    if key not in cache:
                        cache[key] = sha(path)
                    require(cache[key] == expected, 'Actual input hash mismatch: ' + file_name)
                    verified_paths.add(key)
            input_status.update(checked_actual_files=True, verified_unique_hashes=len(verified_paths), reason=None)
        reference_status = {'checked': False, 'reason': 'No --b-reference supplied'}
        if b_reference:
            reference = b_reference / settings[2] / protocol / arm / f'seed{seed}'
            ba, bc = load(reference / 'audit.json'), load(reference / 'config.json')
            differences = [k for k in HASH_FIELDS if audit.get(k) != ba.get(k)]
            pca_source_fields = None
            if cfg['dino'] != 'none':
                # Frozen B code adds only this provenance key when importing
                # the same PCA instead of fitting it. All other fields remain exact.
                actual_pca, baseline_pca = dict(audit['pca']), dict(ba['pca'])
                source_actual = actual_pca.pop('source_pca_sha256', None)
                source_baseline = baseline_pca.pop('source_pca_sha256', None)
                if (actual_pca != baseline_pca or any(v is not None and v != plan['pca_sha256']
                                                      for v in (source_actual, source_baseline))):
                    differences.append('pca_and_feature_scale')
                pca_source_fields = {'e6_source_pca_sha256': source_actual,
                                     'b_source_pca_sha256': source_baseline,
                                     'verified_pca_sha256': plan['pca_sha256'],
                                     'only_normalized_field': 'source_pca_sha256'}
            ignored = {'objects', 'manifest', 'output', 'device', 'backbone', 'pca'}
            differences += ['config.' + k for k in set(cfg) | set(bc) if k not in ignored and cfg.get(k) != bc.get(k)]
            require(not differences, 'B input/training configuration audit mismatch: ' + ', '.join(differences))
            reference_status = {'checked': True, 'audit_fields_match': True,
                                'device_difference': [bc.get('device'), cfg.get('device')],
                                'versions': {'b_torch': ba.get('torch_version'), 'e6_torch': audit.get('torch_version'),
                                             'b_numpy': ba.get('numpy_version'), 'e6_numpy': audit.get('numpy_version')},
                                'pca_source_provenance': pca_source_fields,
                                'fully_matched_training_claim': False}
        runtime_path = plan_root / 'logs' / ('development__' + name + '.runtime.json')
        runtime = load(runtime_path) if runtime_path.exists() else None
        row.update(status='complete_artifacts', device=cfg.get('device'), parameters=params, updates=4000,
                   checkpoint_sha256=checkpoint_sha, prediction_arrays=55, targets=len(seen_targets),
                   completion_evidence={'status': 'complete', 'updates': 4000,
                                        'audit_sha256': sha(folder / 'audit.json'),
                                        'results_sha256': sha(folder / 'results.json'),
                                        'checkpoint_sha256': checkpoint_sha},
                   prediction_sha256=prediction_hashes, category_macro=macro, output_threshold=threshold,
                   elapsed_seconds=result['elapsed_seconds'], training_trace_seconds=trace[-1]['elapsed_seconds'],
                   process_wall_seconds=runtime.get('wall_seconds') if runtime else None,
                   input_verification=input_status, b_reference_comparison=reference_status,
                   audit_claims={'manifest_sha256': audit['manifest_sha256'], 'sample_schedule_sha256': audit.get('sample_schedule_sha256'),
                                 'model_code_sha256': audit.get('model_code_sha256'), 'test_arrays_read': False},
                   reported_metric_aggregation_verified=True)
        row['artifact_identity'] = hashlib.sha256(json.dumps({'checkpoint': checkpoint_sha, 'predictions': prediction_hashes}, sort_keys=True).encode()).hexdigest()
        if not objects:
            row['warnings'].append('Input hashes and declared point order were not compared to original files.')
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        row['errors'].append(str(exc))
    return row


def summarize(roots, *, objects=None, manifest=None, b_reference=None):
    roots = list(dict.fromkeys(Path(p).resolve() for p in roots))
    objects, manifest, b_reference = [Path(p).resolve() if p else None for p in (objects, manifest, b_reference)]
    require(bool(objects) == bool(manifest), '--objects and --manifest must be supplied together')
    candidates, excluded, plans, cache, discovered = defaultdict(list), [], [], {}, set()
    scope = None
    for root in roots:
        require(root.is_dir(), 'Extracted result root does not exist: ' + str(root))
        for path in sorted(root.rglob('plan.json')):
            path = inside(path, root)
            if path in discovered:
                continue
            discovered.add(path)
            plan = load(path)
            if plan.get('mode') != 'b_main_pca64':
                continue
            current_scope = {k: plan[k] for k in ('manifest_sha256', 'train_ids', 'val_ids', 'pca_sha256')}
            require(scope is None or scope == current_scope, 'Multiple result roots use different registered data/PCA scopes')
            scope = current_scope
            plans.append({'path': str(path), 'sha256': sha(path), 'device': plan.get('device')})
            for item in plan['runs']:
                if item.get('stage') == 'benchmark':
                    excluded.append({'plan': str(path), 'name': item['name'], 'reason': 'Benchmark is not a 4000-step study run'})
                    continue
                if item.get('stage') != 'development':
                    continue
                row = check_run(item, plan, path.parent, objects=objects, manifest=manifest, b_reference=b_reference, cache=cache)
                candidates[row['run_id']].append(row)
    require(plans, 'No E6 b_main_pca64 plan.json found under the extracted roots')
    inventory = []
    for name in EXPECTED:
        alternatives = candidates[name]
        good = [r for r in alternatives if r['status'] == 'complete_artifacts']
        if len({r['artifact_identity'] for r in good}) > 1:
            inventory.append({'run_id': name, 'status': 'conflicting_complete_artifacts', 'candidates': alternatives})
        elif good:
            inventory.append({**good[0], 'equivalent_complete_copies': len(good),
                              'other_locations': [r['folder'] for r in good[1:]],
                              'other_incomplete_candidates': [r for r in alternatives if r['status'] != 'complete_artifacts']})
        else:
            inventory.append({'run_id': name, 'status': 'missing_or_incomplete', 'candidates': alternatives})
    groups = []
    for protocol in ('text', 'click'):
        for arm in ARMS:
            available = [r for r in inventory if r['status'] == 'complete_artifacts'
                         and r['protocol'] == protocol and r['arm'] == arm]
            complete = {r['seed'] for r in available} == {0, 1, 2}
            groups.append({'protocol': protocol, 'arm': arm, 'completed_seeds': sorted(r['seed'] for r in available),
                           'complete_three_seeds': complete,
                           'iou_mean': float(np.mean([r['category_macro']['iou'] for r in available])) if complete else None,
                           'iou_seed_std': float(np.std([r['category_macro']['iou'] for r in available], ddof=1)) if complete else None})
    return {'created_utc': datetime.now(timezone.utc).isoformat(), 'roots': list(map(str, roots)), 'plans': plans,
            'expected_full_runs': 18, 'completed_full_runs': sum(r['status'] == 'complete_artifacts' for r in inventory),
            'study_complete': all(r['status'] == 'complete_artifacts' for r in inventory),
            'runs': inventory, 'groups': groups, 'excluded_benchmarks': excluded,
            'test_arrays_read': False, 'checkpoint_states_loaded': False, 'independent_inference_performed': False,
            'limitations': ['Artifact integrity and recorded-metric aggregation only; no checkpoint state deserialization or independent inference.',
                            'Validation IoU uses the frozen per-run threshold; threshold selection occurred on these same development objects.',
                            'Three-seed means are omitted until all seeds 0, 1 and 2 are present without conflicting complete artifacts.',
                            'Saved elapsed_seconds and trace times exclude some setup; process wall time is supplied separately if its log exists.']}


def markdown(summary):
    lines = ['# C/E6 artifact inventory', '',
             f"Completed artifact sets: **{summary['completed_full_runs']}/18**. Full study complete: **{summary['study_complete']}**.", '',
             'This is a read-only artifact check, not an independent training/inference replay. Benchmarks are excluded. Missing seeds remain missing.', '',
             '| Registered run | Status | Device | IoU (%) | Threshold | Updates | Run elapsed (s) | Process wall (s) |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for r in summary['runs']:
        good = r['status'] == 'complete_artifacts'
        lines.append('| ' + ' | '.join(map(str, [r['run_id'], r['status'], r.get('device', '—'),
            f"{100*r['category_macro']['iou']:.3f}" if good else '—', r.get('output_threshold', '—'),
            r.get('updates', '—'), f"{r['elapsed_seconds']:.2f}" if good else '—', r.get('process_wall_seconds') or '—'])) + ' |')
    lines += ['', '## Three-seed coverage', '', '| Protocol | Arm | Completed seeds | Complete 0/1/2 | IoU mean (%) | Seed SD (pp) |',
              '|---|---|---|---|---:|---:|']
    for g in summary['groups']:
        lines.append('| ' + ' | '.join(map(str, [g['protocol'], g['arm'], ','.join(map(str,g['completed_seeds'])) or 'none',
            g['complete_three_seeds'], f"{100*g['iou_mean']:.3f}" if g['complete_three_seeds'] else '—',
            f"{100*g['iou_seed_std']:.3f}" if g['complete_three_seeds'] else '—'])) + ' |')
    lines += ['', '## Audit scope and incomplete products', '']
    for r in summary['runs']:
        if r['status'] == 'complete_artifacts':
            lines.append(f"- {r['run_id']}: 55 probability arrays checked; actual input files verified: {r['input_verification']['checked_actual_files']}; B audit compared: {r['b_reference_comparison']['checked']}; checkpoint file SHA verified, state not loaded.")
            if r['b_reference_comparison'].get('pca_source_provenance'):
                lines.append('  PCA import-origin hashes, when present, match the verified PCA file; only source_pca_sha256 was normalized. Every other PCA/scale field matches B exactly. Original values remain in JSON.')
        else:
            problems = [e for c in r.get('candidates', []) for e in c.get('errors', [])]
            lines.append(f"- {r['run_id']}: " + ('; '.join(problems) if problems else r['status']))
    lines += ['', '## Limits', ''] + ['- ' + s for s in summary['limitations']]
    return '\n'.join(lines) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('roots', nargs='+', type=Path)
    p.add_argument('--objects', type=Path); p.add_argument('--manifest', type=Path)
    p.add_argument('--b-reference', type=Path)
    p.add_argument('--json', type=Path, required=True); p.add_argument('--markdown', type=Path, required=True)
    args = p.parse_args(argv)
    require(args.json.resolve() != args.markdown.resolve(), 'JSON and Markdown destinations must differ')
    require(not args.json.exists() and not args.markdown.exists(), 'Refusing to overwrite an existing report')
    result = summarize(args.roots, objects=args.objects, manifest=args.manifest, b_reference=args.b_reference)
    for path, value in ((args.json, json.dumps(result, indent=2, allow_nan=False) + '\n'), (args.markdown, markdown(result))):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as f:
            f.write(value)
    print(json.dumps({'completed_full_runs': result['completed_full_runs'], 'expected_full_runs': 18,
                      'study_complete': result['study_complete'], 'json': str(args.json), 'markdown': str(args.markdown)}))


if __name__ == '__main__':
    main()
