#!/usr/bin/env python3
"""Analyze a fully audited 18-run E6 export; never train or read final test data.

Example:
  python scripts/analyze_c_e6_comparison.py --summary review/summary.json \
    --roots extracted_job1 extracted_job2 --b-reference data/b_e6_reference_20261125 \
    --objects data/v21_release/simulator_v21/objects \
    --manifest data/v21_release/simulator_v21/bulk500.json \
    --json review/comparison.json --markdown review/COMPARISON.md

Requires NumPy and the repository's existing srepair.eval.stats module. Outputs
are new files only. Incomplete, conflicting or no-longer-matching artifacts fail
before any formal group statistics are written. Checkpoints are hashed, not loaded.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_c_e6_runs as inventory
from srepair.eval.stats import aggregate_target_records, summarize_runs, paired_comparison

PROTOCOLS = ('text', 'click')
BACKBONES = ('small', 'pointnet2')
ARMS = tuple(inventory.ARMS)
SEEDS = (0, 1, 2)
BOOTSTRAP = 5000
BOOTSTRAP_SEED = 20261125
load, sha, require = inventory.load, inventory.sha, inventory.require


def require_complete(summary):
    require(summary.get('study_complete') is True and summary.get('expected_full_runs') == 18
            and summary.get('completed_full_runs') == 18, 'Formal E6 comparison requires all 18/18 audited full runs')
    rows = summary.get('runs', [])
    require(len(rows) == 18 and {r.get('run_id') for r in rows} == set(inventory.EXPECTED), 'Incomplete or duplicate 18-run registry')
    require(summary.get('test_arrays_read') is False, 'Summary does not exclude final test access')
    for row in rows:
        require(row.get('status') == 'complete_artifacts', 'Conflicting or incomplete run: ' + row['run_id'])
        require(row.get('input_verification', {}).get('checked_actual_files') is True
                and row['input_verification'].get('point_order_checked_against_source') is True
                and row.get('b_reference_comparison', {}).get('audit_fields_match') is True,
                'Original inputs, point order and B audit must already be verified: ' + row['run_id'])
        require(row.get('completion_evidence'), 'Recreate the audited inventory with completion_evidence hashes')


def bind_actual_roots(summary, roots, b_reference, objects, manifest):
    """Rehash exported products and the original admitted train/val inputs."""
    require_complete(summary)
    refreshed = inventory.summarize(roots, objects=objects, manifest=manifest, b_reference=b_reference)
    require(refreshed['study_complete'] and refreshed['completed_full_runs'] == 18,
            'Actual extracted products are no longer complete/valid')
    require({p['sha256'] for p in summary['plans']} == {p['sha256'] for p in refreshed['plans']},
            'Actual plans differ from the audited inventory')
    previous = {r['run_id']: r for r in summary['runs']}
    for row in refreshed['runs']:
        saved = previous[row['run_id']]
        for field in ('artifact_identity', 'completion_evidence', 'prediction_sha256',
                      'output_threshold', 'category_macro', 'updates', 'parameters'):
            require(row.get(field) == saved.get(field), 'Artifact changed since strict audit: ' + row['run_id'] + '/' + field)
    return refreshed


def load_validation_gt(objects, manifest, expected_ids):
    """Only open explicitly admitted seen-val paths; never construct a test store."""
    root = Path(objects).resolve()
    manifest_sha = sha(manifest)
    rows = [r for r in load(manifest)['objects'] if r['split'] == 'val' and r['seen'] is True]
    require(len(rows) == 55 and {r['object_id'] for r in rows} == set(expected_ids), 'GT validation split differs from audited 55 objects')
    result = {p: {'protocol': p, 'manifest_sha256': manifest_sha, 'objects': {}} for p in PROTOCOLS}
    for row in rows:
        oid = row['object_id']
        require(Path(oid).name == oid and oid not in ('.', '..'), 'Unsafe validation object ID')
        folder = inventory.inside(root / oid, root)
        meta_path = inventory.inside(folder / 'meta.json', root)
        meta = load(meta_path)
        require(all(meta[k] == row[k] for k in ('object_id', 'category', 'split', 'seen')), 'GT manifest/meta mismatch')
        points_path = inventory.inside(folder / 'points.npy', root)
        points = np.load(points_path, allow_pickle=False)
        require(points.shape == (2048, 3) and np.isfinite(points).all(), 'Invalid GT point order/shape')
        for protocol, target_key, filename in (('text', 'set_targets', 'gt_mask_set.npy'), ('click', 'instance_targets', 'gt_mask_instance.npy')):
            path = inventory.inside(folder / filename, root)
            labels = np.load(path, allow_pickle=False)
            require(labels.shape == (len(meta[target_key]), 2048) and len(labels) > 0
                    and np.isin(labels, [0, 1]).all(), 'Invalid binary validation GT')
            result[protocol]['objects'][oid] = {'category': meta['category'], 'targets': meta[target_key],
                'mask': labels.astype(bool), 'filename': filename, 'gt_sha256': sha(path),
                'meta_sha256': sha(meta_path), 'points_sha256': sha(points_path)}
    return result


def numpy_binary_metrics(probabilities, targets, threshold):
    """Independent vectorized counts; rows are targets, columns IoU/P/R.

    The frozen protocol uses >=, empty/empty=1, and either one-sided empty=0.
    No B metric, score_predictions, model or torch function is called.
    """
    p, y = np.asarray(probabilities), np.asarray(targets)
    require(p.ndim == 2 and p.shape == y.shape and np.isfinite(p).all()
            and ((p >= 0) & (p <= 1)).all() and np.isin(y, [0, 1]).all(), 'Invalid probabilities or binary targets')
    mask, truth = p >= threshold, y.astype(bool)
    tp = np.count_nonzero(mask & truth, axis=1)
    predicted, positive = np.count_nonzero(mask, axis=1), np.count_nonzero(truth, axis=1)
    union = predicted + positive - tp
    iou = np.divide(tp, union, out=np.ones(len(p), dtype=float), where=union != 0)
    precision = np.divide(tp, predicted, out=(positive == 0).astype(float), where=predicted != 0)
    recall = np.divide(tp, positive, out=(predicted == 0).astype(float), where=positive != 0)
    return np.column_stack((iou, precision, recall))


def verify_probability_gt(probabilities, ground_truth, exported, metrics, result, audit):
    """Scan all seven thresholds for both backbones and verify frozen target scores."""
    entries, gt = exported['objects'], ground_truth['objects']
    require(set(probabilities) == set(entries) == set(gt), 'GT/prediction object mismatch')
    require(exported['protocol'] == ground_truth['protocol'] and audit['manifest_sha256'] == ground_truth['manifest_sha256'], 'GT protocol/manifest mismatch')
    for oid in sorted(gt):
        g = gt[oid]
        require(entries[oid]['category'] == g['category'] and entries[oid]['targets'] == g['targets']
                and probabilities[oid].shape == g['mask'].shape, 'GT target or point order mismatch')
        for name, digest in ((g['filename'], g['gt_sha256']), ('meta.json', g['meta_sha256']), ('points.npy', g['points_sha256'])):
            require(audit['val_files_sha256'].get(oid+'/'+name) == digest, 'GT/source hash differs from training audit: '+oid+'/'+name)
    scans, frozen = [], None
    for threshold in (.1, .2, .3, .4, .5, .6, .7):
        values = {oid: numpy_binary_metrics(probabilities[oid], gt[oid]['mask'], threshold) for oid in sorted(gt)}
        categories = sorted({g['category'] for g in gt.values()})
        macro = np.mean([np.mean([values[oid].mean(axis=0) for oid in sorted(gt) if gt[oid]['category'] == category], axis=0)
                         for category in categories], axis=0)
        scans.append({'threshold': threshold, 'category_macro': dict(zip(inventory.METRICS, macro.tolist())),
                      'seen_val_category_macro_iou': float(macro[0])})
        if threshold == result['output_threshold']:
            frozen = values
    require(frozen is not None, 'Frozen threshold is outside independent scan')
    stored_scan = {r['threshold']: r['seen_val_category_macro_iou'] for r in result['threshold_selection']}
    require(set(stored_scan) == {r['threshold'] for r in scans}, 'Independent threshold grid mismatch')
    scan_error = max(abs(r['seen_val_category_macro_iou'] - stored_scan[r['threshold']]) for r in scans)
    require(scan_error <= 1e-12, 'Independent probability/GT threshold scores differ from saved scan')
    selected = max(scans, key=lambda r: (r['seen_val_category_macro_iou'], -abs(r['threshold']-.5), -r['threshold']))
    require(selected['threshold'] == result['output_threshold'] == exported['output_threshold'], 'Independent probability/GT threshold tie-rule mismatch')
    saved = {(r['object_id'], r['target_index']): r for r in metrics['targets']}
    expected_keys = {(oid, i) for oid, values in frozen.items() for i in range(len(values))}
    require(len(saved) == len(metrics['targets']) and set(saved) == expected_keys, 'Frozen target metrics missing or duplicated')
    records, target_error = [], 0.
    for oid, values in frozen.items():
        for i, values_row in enumerate(values):
            numbers = dict(zip(inventory.METRICS, values_row.tolist()))
            target_error = max(target_error, *(abs(numbers[k] - saved[(oid, i)][k]) for k in inventory.METRICS))
            records.append({'object_id': oid, 'category': gt[oid]['category'], 'target_id': i, 'metrics': numbers})
    require(target_error <= 1e-12, 'Independent probability/GT target metrics differ from saved metrics')
    return records, {'verified': True, 'method': 'Independent NumPy TP/predicted/positive counts; no model inference',
        'threshold_scan': scans, 'selected_threshold': selected['threshold'],
        'tie_rule': 'max(category_macro_iou, -abs(threshold-0.5), -threshold), exact Python floats',
        'mask_rule': 'probability >= threshold', 'empty_rule': 'empty/empty=1; one-sided empty=0 for IoU/precision/recall',
        'max_absolute_target_metric_error': target_error, 'max_absolute_threshold_iou_error': scan_error,
        'gt_file_sha256': {oid+'/'+g['filename']: g['gt_sha256'] for oid, g in gt.items()},
        'test_arrays_read': False, 'independent_inference_performed': False}


def recorded_metrics(metrics, exported, results):
    """Verify saved target -> object -> category aggregation, without loading GT."""
    entries = exported['objects']
    rows = []
    keys = set()
    for r in metrics['targets']:
        oid, index = r['object_id'], r['target_index']
        require(oid in entries and type(index) is int and 0 <= index < len(entries[oid]['targets'])
                and (oid, index) not in keys and r.get('seen') is True
                and r['category'] == entries[oid]['category'], 'Target metric identity/order mismatch')
        values = {k: r[k] for k in inventory.METRICS}
        require(all(inventory.number(v) and v <= 1 for v in values.values()), 'Invalid recorded metric')
        keys.add((oid, index))
        rows.append({'object_id': oid, 'category': r['category'], 'target_id': index, 'metrics': values})
    require(keys == {(oid, i) for oid, entry in entries.items() for i in range(len(entry['targets']))},
            'Missing target metrics')
    aggregate = aggregate_target_records(rows)
    saved = metrics['all']
    require(results['evaluation']['identity']['all'] == saved, 'Result/export metric mismatch')
    require(saved['n_objects'] == 55 == aggregate['n_objects'] and saved['n_targets'] == aggregate['n_targets'], 'Metric counts mismatch')
    require(set(saved['objects']) == set(aggregate['objects']) and set(saved['categories']) == set(aggregate['categories']),
            'Saved object/category metric identity mismatch')
    for field in inventory.METRICS:
        require(abs(saved['category_macro'][field] - aggregate['category_macro'][field]) <= 1e-12, 'Category-macro aggregation mismatch')
    for oid, row in aggregate['objects'].items():
        actual = saved['objects'][oid]
        require(actual['category'] == row['category'] and actual['seen'] is True and actual['n_targets'] == row['n_targets']
                and all(abs(actual[k] - row['metrics'][k]) <= 1e-12 for k in inventory.METRICS), 'Object mean mismatch: ' + oid)
    for cat, row in aggregate['categories'].items():
        actual = saved['categories'][cat]
        require(actual['n_objects'] == row['n_objects'] and all(abs(actual[k] - row['metrics'][k]) <= 1e-12 for k in inventory.METRICS),
                'Category mean mismatch: ' + cat)
    return rows, aggregate


def read_run(folder, protocol, arm, backbone, seed, *, ground_truth=None):
    folder = Path(folder).resolve()
    cfg, audit, result = (load(folder / f) for f in ('config.json', 'audit.json', 'results.json'))
    pred = folder / 'val/identity'
    exported, metrics = load(pred / 'config.json'), load(pred / 'metrics.json')
    source, dino, _ = inventory.ARMS[arm]
    expected = dict(protocol=protocol, seed=seed, backbone=backbone, source=source, dino=dino,
                    steps=4000, points=2048, batch_size=4, head='direct', representation='raw', parameter_matched=False)
    require(all(cfg.get(k) == v for k, v in expected.items()), 'Unexpected run configuration: ' + str(folder))
    parameters = (15009 if dino == 'pca64' else 11937) if backbone == 'small' else (178689 if dino == 'pca64' else 172545)
    require(result.get('status') == 'complete' and audit.get('updates') == 4000 and audit.get('test_arrays_read') is False
            and result['trace'][-1]['step'] == 4000 and audit['parameters'] == result['parameters'] == parameters,
            'Run is not a complete audited 4000-step model')
    checkpoint = folder / 'checkpoint.pt'
    require(checkpoint.is_file() and checkpoint.stat().st_size > 0 and sha(checkpoint) == exported['checkpoint_sha256'], 'Checkpoint binding mismatch')
    require(exported['config'] == cfg and exported['split'] == 'val' and exported['transform'] == 'identity'
            and exported['evaluation_source'] == 'real' and exported['protocol'] == protocol
            and exported['format_version'] == 1 and exported['dtype'] == 'float32'
            and exported['point_order'] == 'points.npy'
            and exported['row_order'] == 'meta.json/' + ('set_targets' if protocol == 'text' else 'instance_targets'), 'Wrong export contract')
    thresholds = result['threshold_selection']
    require(len(thresholds) == len(set(cfg['output_thresholds']))
            and {r['threshold'] for r in thresholds} == set(cfg['output_thresholds']) == {.1,.2,.3,.4,.5,.6,.7}, 'Wrong threshold grid')
    require(all(inventory.number(r['seen_val_category_macro_iou']) and r['seen_val_category_macro_iou'] <= 1 for r in thresholds), 'Invalid threshold score')
    chosen = max(thresholds, key=lambda r: (r['seen_val_category_macro_iou'], -abs(r['threshold']-.5), -r['threshold']))
    require(chosen['threshold'] == result['output_threshold'] == exported['output_threshold'], 'Frozen per-run threshold mismatch')
    entries = exported['objects']
    require(len(entries) == 55 and set(entries) == set(audit['val_ids']) == {p.stem for p in pred.glob('*.npy')}, 'Not exactly 55 validation objects')
    prediction_hashes, signature, probabilities = {}, {}, {}
    for oid, meta in entries.items():
        require(Path(oid).name == oid and oid not in ('.', '..') and meta['seen'] is True, 'Invalid validation object')
        path = inventory.inside(pred / (oid + '.npy'), folder)
        a = np.load(path, allow_pickle=False)
        require(a.dtype == np.float32 and a.shape == tuple(meta['shape']) == (len(meta['targets']), 2048)
                and len(a) > 0 and np.isfinite(a).all() and ((a >= 0) & (a <= 1)).all(), 'Invalid probability array')
        prediction_hashes[oid] = sha(path)
        require(prediction_hashes[oid] == meta['sha256'], 'Prediction SHA mismatch')
        probabilities[oid] = a
        signature[oid] = {k: meta[k] for k in ('category', 'seen', 'targets')}
    require(sum(len(m['targets']) for m in entries.values()) == {'text': 239, 'click': 460}[protocol], 'Wrong target count')
    rows, aggregate = recorded_metrics(metrics, exported, result)
    require(abs(chosen['seen_val_category_macro_iou'] - aggregate['category_macro']['iou']) <= 1e-12, 'Selected threshold score differs from frozen result')
    independent_gt = {'verified': False, 'reason': 'GT not supplied to this interface check'}
    if ground_truth is not None:
        rows, independent_gt = verify_probability_gt(probabilities, ground_truth, exported, metrics, result, audit)
        aggregate = aggregate_target_records(rows)
    evidence = {'protocol': protocol, 'arm': arm, 'backbone': backbone, 'seed': seed, 'folder': str(folder),
                'output_threshold': result['output_threshold'], 'parameters': parameters, 'updates': 4000,
                'device': cfg.get('device'), 'torch_version': audit.get('torch_version'), 'numpy_version': audit.get('numpy_version'),
                'category_macro': aggregate['category_macro'], 'elapsed_seconds': result['elapsed_seconds'],
                'file_sha256': {f: sha(folder / f) for f in ('config.json', 'audit.json', 'results.json', 'checkpoint.pt',
                                  'val/identity/config.json', 'val/identity/metrics.json')},
                'prediction_sha256': prediction_hashes, 'checkpoint_loaded': False, 'independent_inference_performed': False}
    evidence['independent_gt_recomputation'] = independent_gt
    return rows, signature, evidence


def aggregate_comparisons(data, *, num_resamples=BOOTSTRAP):
    """Same object/category/seed statistics as main_comparison; no point bootstrap."""
    groups, comparisons = {}, []
    for protocol in PROTOCOLS:
        groups[protocol] = {}
        for backbone in BACKBONES:
            groups[protocol][backbone] = {}
            for arm in ARMS:
                records = data[protocol][backbone][arm]
                require(set(records) == {'0', '1', '2'}, 'Each formal group needs exactly seeds 0, 1 and 2')
                groups[protocol][backbone][arm] = summarize_runs(records, num_resamples=num_resamples, seed=BOOTSTRAP_SEED)

        def compare(kind, method, baseline):
            mb, ma = method; bb, ba = baseline
            values = paired_comparison(data[protocol][mb][ma], data[protocol][bb][ba], num_resamples=num_resamples, seed=BOOTSTRAP_SEED)
            deltas = {str(s): {k: groups[protocol][mb][ma]['seed_scores'][str(s)][k] - groups[protocol][bb][ba]['seed_scores'][str(s)][k]
                              for k in inventory.METRICS} for s in SEEDS}
            comparisons.append({'protocol': protocol, 'contrast': kind, 'method': '/'.join(method), 'baseline': '/'.join(baseline),
                                'statistics': values, 'same_seed_deltas': deltas,
                                'same_seed_delta_sd': {k: float(np.std([d[k] for d in deltas.values()], ddof=1)) for k in inventory.METRICS}})

        for arm in ARMS:
            compare('PointNet++ minus corresponding B small network', ('pointnet2', arm), ('small', arm))
        for backbone in BACKBONES:
            compare('Real DINO minus real no-DINO', (backbone, 'b_dino'), (backbone, 'a_no_dino'))
            compare('Real no-DINO minus simulated no-DINO', (backbone, 'a_no_dino'), (backbone, 'sim'))
    return groups, comparisons


def analyze(summary_path, roots, b_reference, objects, manifest):
    summary = load(summary_path)
    audited = bind_actual_roots(summary, roots, b_reference, objects, manifest)
    current = {r['run_id']: r for r in audited['runs']}
    ground_truth = load_validation_gt(objects, manifest, next(iter(current.values()))['prediction_sha256'])
    data = {p: {b: {a: {} for a in ARMS} for b in BACKBONES} for p in PROTOCOLS}
    signatures, evidence = {}, []
    for protocol in PROTOCOLS:
        for arm in ARMS:
            for seed in SEEDS:
                name = f'{protocol}__{arm}__pointnet2__seed{seed}'
                for backbone in BACKBONES:
                    folder = (Path(current[name]['folder']) if backbone == 'pointnet2' else
                              Path(b_reference) / inventory.ARMS[arm][2] / protocol / arm / f'seed{seed}')
                    rows, signature, audit = read_run(folder, protocol, arm, backbone, seed, ground_truth=ground_truth[protocol])
                    require(protocol not in signatures or signatures[protocol] == signature,
                            'Object/category/target order differs across methods or seeds')
                    signatures[protocol] = signature
                    data[protocol][backbone][arm][str(seed)] = rows
                    evidence.append(audit)
    groups, comparisons = aggregate_comparisons(data)
    return {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'complete_development_comparison',
            'e6_completed_full_runs': 18, 'b_reference_runs': 18, 'formal_groups': 12, 'prespecified_contrasts': 14,
            'n_independent_objects': 55, 'seeds_per_group': 3, 'test_evaluated': False,
            'threshold_policy': 'Each run uses its frozen identity seen-val IoU-selected threshold from .1,.2,.3,.4,.5,.6,.7; no recalibration.',
            'aggregation': 'Targets within object, then objects within category, then equal category means. Seeds averaged per object before category-stratified paired-object bootstrap.',
            'bootstrap': {'num_resamples': BOOTSTRAP, 'seed': BOOTSTRAP_SEED, 'alpha': .05,
                          'seeds_averaged_first': True, 'seed_uncertainty_in_ci': False},
            'provenance': {'audited_summary': str(Path(summary_path).resolve()), 'audited_summary_sha256': sha(summary_path),
                           'analysis_script_sha256': sha(__file__), 'stats_module_sha256': sha(REPO/'src/srepair/eval/stats.py'),
                           'actual_plans': audited['plans'], 'input_files_rehashed_in_this_analysis': True,
                           'objects': str(Path(objects).resolve()), 'manifest_sha256': sha(manifest),
                           'pca_source_provenance': {r['run_id']: r['b_reference_comparison']['pca_source_provenance'] for r in audited['runs']},
                           'input_files_verified_in_supplied_audit': True, 'checkpoint_states_loaded': False,
                           'metrics_recomputed_from_gt': True, 'threshold_grids_independently_recomputed': 36,
                           'independent_inference_performed': False},
            'groups': groups, 'comparisons': comparisons, 'runs': evidence,
            'limitations': [
                'These are repeatedly inspected/tuned seen-validation development results, not final-test generalization. Final test data were not read.',
                'Per-run thresholds were selected on the same validation objects. Bootstrap intervals condition on those choices and do not correct selection optimism.',
                'Targets, prompts and seeds do not create additional independent objects. Category-stratified intervals condition on the six observed categories; seed SD is reported separately.',
                'All 14 prespecified comparisons are reported. The 95% intervals are descriptive and not adjusted for multiple comparisons.',
                'PointNet++ and the B small network are not parameter matched. Identical update/sample budgets and audited inputs do not isolate architecture from capacity or compute.',
                'Device and software labels are recorded per run. These are CPU experiments; GPU speed, hardware/precision parity and bitwise equivalence across environments are not established.',
                'B checkpoints and prediction artifacts are reused, not newly retrained. All 36 runs have independent NumPy metrics recomputed from saved probabilities and admitted validation GT, including all seven thresholds; training execution and checkpoint inference are not independently repeated.',
                'Real-versus-simulated comparisons train on different prompt sources and evaluate on the same real validation prompts. They do not establish unseen-category or final-test robustness.'
            ]}


def markdown(result):
    lines = ['# C/E6 development comparison', '',
             '**18/18 E6 training artifact sets verified; all groups contain seeds 0, 1 and 2.**', '',
             'These are seen-validation development results, not final-test results. Every run uses its own frozen validation-selected threshold. '
             'All 36 probability exports were independently scored against the original validation GT with NumPy at thresholds 0.1–0.7; frozen target metrics and threshold tie-breaking were checked. '
             'Confidence intervals resample paired objects within categories 5,000 times after averaging seeds per object; targets and seeds are not independent objects.', '',
             '## Three-seed groups', '',
             '| Protocol | Backbone | Training arm | IoU mean (%) | Seed SD (pp) | Object CI (%) | Precision (%) | Recall (%) |',
             '|---|---|---|---:|---:|---|---:|---:|']
    for p in PROTOCOLS:
        for b in BACKBONES:
            for a in ARMS:
                g = result['groups'][p][b][a]; ci = g['ci']['iou']
                lines.append(f"| {p} | {b} | {a} | {100*g['mean']['iou']:.3f} | {100*g['seed_std']['iou']:.3f} | [{100*ci[0]:.3f}, {100*ci[1]:.3f}] | {100*g['mean']['precision']:.3f} | {100*g['mean']['recall']:.3f} |")
    lines += ['', 'Arm definitions: `b_dino` = real prompts + DINO; `a_no_dino` = real prompts without DINO; `sim` = simulated prompts without DINO. All evaluate on real validation prompts.', '',
              '## All prespecified paired comparisons', '',
              '| Protocol | Method minus baseline | IoU delta (pp) | Paired object CI (pp) | Seed-delta SD (pp) |',
              '|---|---|---:|---|---:|']
    for c in result['comparisons']:
        s = c['statistics']; ci = s['paired_ci']['iou']
        lines.append(f"| {c['protocol']} | {c['method']} minus {c['baseline']} | {100*s['mean']['iou']:.3f} | [{100*ci[0]:.3f}, {100*ci[1]:.3f}] | {100*c['same_seed_delta_sd']['iou']:.3f} |")
    lines += ['', 'Positive deltas favor the first method. These unadjusted intervals describe the fixed development comparisons; they are not a post-selection significance claim.', '',
              '## Frozen thresholds and execution records', '',
              '| Protocol | Backbone | Arm | Seed | Threshold | IoU (%) | Parameters | Device | Torch / NumPy | Elapsed (s) |',
              '|---|---|---|---:|---:|---:|---:|---|---|---:|']
    for r in result['runs']:
        lines.append(f"| {r['protocol']} | {r['backbone']} | {r['arm']} | {r['seed']} | {r['output_threshold']} | {100*r['category_macro']['iou']:.3f} | {r['parameters']} | {r['device']} | {r['torch_version']} / {r['numpy_version']} | {r['elapsed_seconds']:.2f} |")
    lines += ['', 'Elapsed time is the saved run timer, not a hardware-matched speed benchmark; setup and archival time are not fully included.', '',
              '## Category results', '', '| Protocol | Backbone | Arm | Category | Objects | Seed-averaged IoU (%) |', '|---|---|---|---|---:|---:|']
    for p in PROTOCOLS:
        for b in BACKBONES:
            for a in ARMS:
                for cat, row in result['groups'][p][b][a]['categories'].items():
                    lines.append(f"| {p} | {b} | {a} | {cat} | {row['n_objects']} | {100*row['metrics']['iou']:.3f} |")
    lines += ['', '## Interpretation limits', ''] + ['- '+x for x in result['limitations']]
    lines += ['', 'The companion JSON preserves independently recomputed threshold scans, per-object means/deltas, per-seed scores, category differences, GT/probability/source-file hashes and maximum metric discrepancies. Checkpoints were not loaded and no new inference was performed.']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--roots', type=Path, nargs='+', required=True)
    parser.add_argument('--b-reference', type=Path, required=True)
    parser.add_argument('--objects', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--json', type=Path, required=True)
    parser.add_argument('--markdown', type=Path, required=True)
    args = parser.parse_args(argv)
    require(args.json.resolve() != args.markdown.resolve(), 'Output paths must differ')
    require(not args.json.exists() and not args.markdown.exists(), 'Refusing to overwrite existing analysis')
    result = analyze(args.summary, args.roots, args.b_reference, args.objects, args.manifest)
    for path, content in ((args.json, json.dumps(result, indent=2, allow_nan=False)+'\n'), (args.markdown, markdown(result))):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as stream:
            stream.write(content)
    print(json.dumps({'status': result['status'], 'groups': 12, 'comparisons': 14,
                      'json': str(args.json), 'markdown': str(args.markdown)}))


if __name__ == '__main__':
    main()
