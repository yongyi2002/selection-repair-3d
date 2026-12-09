#!/usr/bin/env python3
"""Strict CPU checkpoint replay of the 18 E6 and 18 B seen-val references.

Never trains, refits PCA, selects a new threshold, or opens test arrays. Original
products are read-only; replay exports and per-array differences are separate.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_c_e6_comparison as analysis
from srepair.eval.replay_b_reference import compare_arrays
from srepair.model import experiment
from srepair.model.configuration import ExperimentConfig
from srepair.model.data import ObjectStore, read_manifest

load, sha, require = analysis.load, analysis.sha, analysis.require
METRICS = ('iou', 'precision', 'recall')
PCA_SHA = '4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913'
MANIFEST_SHA = '70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b'


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def load_model(folder, objects, manifest, output):
    """Actually deserialize weights and strictly bind all model state keys."""
    folder = Path(folder)
    expected, audit, result = (load(folder / n) for n in ('config.json', 'audit.json', 'results.json'))
    checkpoint = folder / 'checkpoint.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    require(state.get('format_version') == 1 and state['config'] == expected,
            'Checkpoint configuration differs from its original run')
    require(state.get('steps_completed') == expected['steps'] == audit['updates'] == 4000,
            'Checkpoint is not the completed 4000-update model')
    require(state['manifest_sha256'] == audit['manifest_sha256'] == sha(manifest),
            'Checkpoint manifest mismatch')
    require(state['train_ids_sha256'] == audit['train_ids_sha256'], 'Checkpoint training IDs mismatch')
    require(state['output_threshold'] == result['output_threshold'], 'Checkpoint changed frozen threshold')
    require(expected['threads'] == 4 and expected['transforms'] == ['identity'],
            'Expected four threads and identity-only replay')
    cfg = replace(ExperimentConfig(**expected), objects=str(objects), manifest=str(manifest),
                  output=str(output), device='cpu', threads=4).resolved()
    pca = None
    if cfg.dino != 'none':
        path = folder / 'pca.npz'
        pca_audit = load(folder / 'pca.json')
        require(sha(path) == state['pca_sha256'] == pca_audit['pca_sha256'] == PCA_SHA,
                'Frozen PCA file hash mismatch')
        require(pca_audit['train_ids_sha256'] == state['train_ids_sha256']
                and pca_audit['manifest_sha256'] == state['manifest_sha256']
                and pca_audit['centered'] is True and pca_audit['whiten'] is False,
                'Frozen PCA provenance mismatch')
        scale = state['dino_feature_scale']
        require(type(scale) in (int, float) and np.isfinite(scale) and scale > 0
                and scale == pca_audit['feature_scale'], 'Frozen DINO scale mismatch')
        with np.load(path, allow_pickle=False) as data:
            pca = (data['mean'].copy(), data['components'].copy(), scale)
        require(pca[0].shape == (384,) and pca[1].shape == (64, 384)
                and np.isfinite(pca[0]).all() and np.isfinite(pca[1]).all(), 'Invalid PCA arrays')
    else:
        require(state.get('pca_sha256') is None and state.get('dino_feature_scale') is None,
                'Unexpected PCA on a no-DINO checkpoint')
    torch.set_num_threads(4)
    model = experiment.build_model(cfg).to('cpu')
    incompatible = model.load_state_dict(state['model'], strict=True)
    require(not incompatible.missing_keys and not incompatible.unexpected_keys, 'Non-strict state load')
    require(experiment.parameter_count(model) == audit['parameters'], 'Checkpoint parameter count mismatch')
    model.eval()
    proof = {'checkpoint_sha256': sha(checkpoint), 'torch_load_weights_only': True,
             'strict_state_dict_load': True, 'missing_keys': list(incompatible.missing_keys),
             'unexpected_keys': list(incompatible.unexpected_keys), 'state_tensor_count': len(state['model']),
             'parameters': experiment.parameter_count(model), 'device': 'cpu',
             'threads': torch.get_num_threads(), 'steps_completed': state['steps_completed'],
             'output_threshold': state['output_threshold'], 'pca_sha256': state.get('pca_sha256'),
             'dino_feature_scale': state.get('dino_feature_scale')}
    return model, cfg, pca, proof


def frozen_metrics(probabilities, ground_truth, threshold):
    """Independent binary counts at the original threshold, with no retuning."""
    require(set(probabilities) == set(ground_truth['objects']), 'Frozen metric object mismatch')
    records = []
    for oid in sorted(probabilities):
        gt = ground_truth['objects'][oid]
        values = analysis.numpy_binary_metrics(probabilities[oid], gt['mask'], threshold)
        records.extend({'object_id': oid, 'category': gt['category'], 'target_id': i,
                        'metrics': dict(zip(METRICS, row.tolist()))} for i, row in enumerate(values))
    return records, analysis.aggregate_target_records(records)


def compare_target_metrics(original, replay):
    index = lambda rows: {(r['object_id'], r['target_id']): r for r in rows}
    a, b = index(original), index(replay)
    require(len(a) == len(original) and len(b) == len(replay) and set(a) == set(b),
            'Duplicate or mismatched target metrics')
    differences = []
    for key in sorted(a):
        delta = {k: b[key]['metrics'][k] - a[key]['metrics'][k] for k in METRICS}
        differences.append({'object_id': key[0], 'target_index': key[1],
                            'original': a[key]['metrics'], 'replay': b[key]['metrics'], 'delta': delta})
    return differences, {k: max(abs(r['delta'][k]) for r in differences) for k in METRICS}


def jobs_from_summary(summary, b_reference):
    analysis.require_complete(summary)
    e6 = {r['run_id']: r for r in summary['runs']}
    jobs = []
    # Pair each newly trained model with its B reference; every registered seed is kept.
    for protocol in analysis.PROTOCOLS:
        for arm in analysis.ARMS:
            for seed in analysis.SEEDS:
                e6_id = f'{protocol}__{arm}__pointnet2__seed{seed}'
                for backbone in ('pointnet2', 'small'):
                    folder = (Path(e6[e6_id]['folder']) if backbone == 'pointnet2' else
                              Path(b_reference) / analysis.inventory.ARMS[arm][2] / protocol / arm / f'seed{seed}')
                    jobs.append({'run_id': f'{protocol}__{arm}__{backbone}__seed{seed}',
                                 'protocol': protocol, 'arm': arm, 'seed': seed, 'backbone': backbone,
                                 'folder': str(folder.resolve()),
                                 'summary_row': e6[e6_id] if backbone == 'pointnet2' else None})
    require(len(jobs) == 36 and len({j['run_id'] for j in jobs}) == 36, 'Incomplete replay registry')
    return jobs


def preflight(jobs, manifest, objects, admitted, ground_truth):
    source_hashes, input_hashes, records = {}, {}, []
    model_root = Path(experiment.__file__).parent
    for job in jobs:
        folder = Path(job['folder']); audit = load(folder / 'audit.json')
        require(audit['test_arrays_read'] is False and set(audit['val_ids']) == set(admitted),
                'Source audit does not bind the admitted validation set')
        require(audit['manifest_sha256'] == sha(manifest), 'Source manifest mismatch')
        for name, expected in audit['model_code_sha256'].items():
            require(Path(name).name == name and name.endswith('.py'), 'Unsafe model source name')
            actual = source_hashes.setdefault(name, sha(model_root / name))
            require(actual == expected, 'Frozen model source mismatch: ' + name)
        for name, expected in audit['val_files_sha256'].items():
            if name == '../status.json':
                path = objects.parent / 'status.json'
            else:
                parts = Path(name).parts
                require(len(parts) == 2 and parts[0] in admitted and parts[1] not in ('.', '..'),
                        'Non-validation source input path')
                path = analysis.inventory.inside(objects / name, objects)
            if name not in input_hashes:
                input_hashes[name] = sha(path)
            require(input_hashes[name] == expected, 'Validation input changed: ' + name)
        _, _, evidence = analysis.read_run(folder, job['protocol'], job['arm'], job['backbone'], job['seed'],
                                            ground_truth=ground_truth[job['protocol']])
        if job['summary_row'] is not None:
            saved = job['summary_row']
            require(saved['checkpoint_sha256'] == evidence['file_sha256']['checkpoint.pt']
                    and saved['prediction_sha256'] == evidence['prediction_sha256'],
                    'E6 artifacts changed since the strict summary')
            for filename, key in [('audit.json', 'audit_sha256'), ('results.json', 'results_sha256')]:
                require(saved['completion_evidence'][key] == sha(folder / filename), 'E6 completion audit changed')
        records.append({'run_id': job['run_id'], 'source': job['folder'],
                        'original_environment': {'torch': audit.get('torch_version'), 'numpy': audit.get('numpy_version')},
                        'source_file_sha256': evidence['file_sha256'],
                        'original_metrics_verified': evidence['independent_gt_recomputation']['verified']})
    return source_hashes, input_hashes, records


def replay_run(job, objects, manifest, rows, gt, output):
    started = time.monotonic()
    folder = Path(job['folder']); destination = output / 'runs' / job['run_id']
    destination.mkdir(parents=True, exist_ok=False)
    original_cfg = load(folder / 'val/identity/config.json')
    source_audit = load(folder / 'audit.json')
    original_rows, _, source_evidence = analysis.read_run(folder, job['protocol'], job['arm'], job['backbone'], job['seed'],
                                                        ground_truth=gt)
    model, cfg, pca, proof = load_model(folder, objects, manifest, destination)
    write(destination / 'checkpoint_load.json', proof)
    store = ObjectStore(cfg, rows, 'val', pca=pca, allow_test=False)
    try:
        started_inference = time.monotonic()
        probabilities, diagnostics = experiment.infer(model, store, change='identity')
        inference_seconds = time.monotonic() - started_inference
        require(set(probabilities) == set(original_cfg['objects']) == set(store.ids), 'Replay object mismatch')
        threshold = proof['output_threshold']
        exported = experiment.export_predictions(destination, store, probabilities, cfg, threshold,
                                                  'identity', proof['checkpoint_sha256'])
        report = experiment.score_predictions(store, probabilities, threshold)
        report['input_diagnostics'] = diagnostics
        write(exported / 'metrics.json', report)
        require(store.hashes == source_audit['val_files_sha256'], 'Replay consumed different validation inputs')
        replay_rows, aggregate = frozen_metrics(probabilities, gt, threshold)
        for metric in METRICS:
            require(abs(aggregate['category_macro'][metric] - report['all']['category_macro'][metric]) <= 1e-12,
                    'Independent replay metric mismatch')
        target_rows, target_max = compare_target_metrics(original_rows, replay_rows)
        arrays = []
        target_key = 'set_targets' if job['protocol'] == 'text' else 'instance_targets'
        for oid in sorted(probabilities):
            require(original_cfg['objects'][oid]['targets'] == store.metadata[oid][target_key],
                    'Replay target order changed')
            original_path = folder / 'val/identity' / (oid + '.npy')
            replay_path = exported / (oid + '.npy')
            original = np.load(original_path, allow_pickle=False)
            replay = probabilities[oid]
            detail = {'run_id': job['run_id'], 'object_id': oid,
                      **compare_arrays(original, replay, threshold),
                      'array_bytes_equal': original.tobytes(order='C') == replay.tobytes(order='C'),
                      'original_sha256': sha(original_path), 'replay_sha256': sha(replay_path)}
            detail['file_bytes_equal'] = detail['original_sha256'] == detail['replay_sha256']
            detail['per_target_max_absolute_metric_delta'] = {
                k: max(abs(t['delta'][k]) for t in target_rows if t['object_id'] == oid) for k in METRICS}
            arrays.append(detail)
        values = sum(a['values'] for a in arrays)
        original_macro = source_evidence['category_macro']
        summary = {k: job[k] for k in ('run_id', 'protocol', 'arm', 'seed', 'backbone')}
        summary.update(status='complete', source_folder=str(folder), replay_folder=str(destination),
                       checkpoint_load=proof, objects=len(arrays), targets=len(target_rows), values=values,
                       elapsed_seconds=time.monotonic() - started, inference_seconds=inference_seconds,
                       max_absolute_error=max(a['max_absolute_error'] for a in arrays),
                       mean_absolute_error=sum(a['sum_absolute_error'] for a in arrays) / values,
                       rmse=(sum(a['sum_squared_error'] for a in arrays) / values) ** .5,
                       exact_equal_arrays=sum(a['array_equal'] for a in arrays),
                       array_bytes_equal_arrays=sum(a['array_bytes_equal'] for a in arrays),
                       file_bytes_equal_arrays=sum(a['file_bytes_equal'] for a in arrays),
                       allclose_atol_1e_6_rtol_1e_5_arrays=sum(a['allclose_atol_1e-6_rtol_1e-5'] for a in arrays),
                       frozen_threshold_mask_differences=sum(a['frozen_threshold_mask_differences'] for a in arrays),
                       fixed_0_5_mask_differences=sum(a['fixed_0_5_mask_differences'] for a in arrays),
                       original_category_macro=original_macro, replay_category_macro=aggregate['category_macro'],
                       category_macro_delta={k: aggregate['category_macro'][k] - original_macro[k] for k in METRICS},
                       per_target_max_absolute_metric_delta=target_max,
                       replay_inputs_match_original_audit=True, checkpoint_inference_performed=True,
                       training_performed=False, test_arrays_read=False, threshold_refitted=False, pca_refitted=False)
        write(destination / 'input_hashes.json', store.hashes)
        write(destination / 'target_comparisons.json', target_rows)
        write(destination / 'comparison.json', {'summary': summary, 'arrays': arrays})
        return summary, arrays
    finally:
        store._cache.clear()


def markdown(audit, runs):
    lines = ['# Follow-up: strict replay of all 36 checkpoints', '',
             'All 18 PointNet++ and 18 B small-network checkpoints were loaded with `torch.load(weights_only=True)`, '
             'strictly applied to their frozen model architectures, and evaluated on the same 55 seen-validation objects. '
             'Original PCA, feature scale, target/point order, and output thresholds were retained. No training, threshold selection, '
             'PCA fitting, or final-test array access occurred.', '',
             f"Replay environment: `{audit['environment']}`. Source training environment is recorded for each run in `preflight.json`.", '',
             f"Arrays replayed: **{audit['replayed_arrays']}**. File-byte-identical arrays: **{audit['file_bytes_equal_arrays']}**. "
             f"Maximum absolute probability difference: **{audit['max_absolute_error']:.12g}**. "
             f"Frozen-threshold point classifications changed: **{audit['frozen_threshold_mask_differences']}**.", '',
             'Numerical differences are retained as cross-environment observations; this audit does not silently overwrite original predictions '
             'or reinterpret small probability differences as guaranteed identical masks. Seen-validation scores remain development results. '
             'Training execution is not independently repeated.', '',
             '| Protocol | Backbone | Arm | Seed | Threshold | Original IoU | Replay IoU | Max probability error | Changed mask bits | Seconds |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in runs:
        lines.append(f"| {r['protocol']} | {r['backbone']} | {r['arm']} | {r['seed']} | {r['checkpoint_load']['output_threshold']} | "
                     f"{r['original_category_macro']['iou']:.9f} | {r['replay_category_macro']['iou']:.9f} | "
                     f"{r['max_absolute_error']:.3g} | {r['frozen_threshold_mask_differences']} | {r['elapsed_seconds']:.2f} |")
    lines += ['', 'Evidence: `audit.json`, `preflight.json`, `run_summary.json`, `array_comparisons.json`, '
              '`execution.jsonl`, and each `runs/<run_id>/{checkpoint_load,comparison,target_comparisons,input_hashes}.json`. '
              'Each run also preserves newly generated `val/identity/` probability arrays, export metadata, and metrics.']
    return '\n'.join(lines) + '\n'


def run(summary, b_reference, objects, manifest, output):
    summary, b_reference, objects, manifest, output = map(lambda p: Path(p).resolve(),
                                                        (summary, b_reference, objects, manifest, output))
    require(not output.exists(), 'Replay output exists; refusing overwrite')
    require(sha(manifest) == MANIFEST_SHA, 'Unexpected frozen input manifest')
    jobs = jobs_from_summary(load(summary), b_reference)
    rows = [r for r in read_manifest(manifest) if r['split'] == 'val' and r['seen'] is True]
    admitted = {r['object_id'] for r in rows}
    require(len(rows) == len(admitted) == 55, 'Expected exactly 55 seen-validation objects')
    gt = analysis.load_validation_gt(objects, manifest, admitted)
    torch.set_num_threads(4)
    source_hashes, input_hashes, records = preflight(jobs, manifest, objects, admitted, gt)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    environment = {'python': platform.python_version(), 'platform': platform.platform(), 'machine': platform.machine(),
                   'torch': torch.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__,
                   'device': 'cpu', 'threads': torch.get_num_threads()}
    initial = {'created_utc': utc(), 'environment': environment, 'summary_sha256': sha(summary),
               'manifest_sha256': sha(manifest), 'val_ids': sorted(admitted), 'expected_runs': 36,
               'expected_arrays': 1980, 'model_code_sha256': source_hashes, 'input_files_sha256': input_hashes,
               'script_sha256': sha(__file__), 'metric_analysis_script_sha256': sha(analysis.__file__),
               'source_records': records, 'test_arrays_read': False, 'training_performed': False}
    write(output / 'preflight.json', initial)
    runs, arrays = [], []
    def event(value):
        value = {'time_utc': utc(), **value}
        with (output / 'execution.jsonl').open('a') as log:
            log.write(json.dumps(value, allow_nan=False) + '\n')
        print(json.dumps(value), flush=True)
    try:
        for index, job in enumerate(jobs):
            event({'stage': 'replay_started', 'run_id': job['run_id'], 'completed_runs': len(runs), 'total_runs': 36})
            one, items = replay_run(job, objects, manifest, rows, gt[job['protocol']], output)
            runs.append(one); arrays.extend(items)
            write(output / 'run_summary.json', runs)
            elapsed = time.monotonic() - started
            event({'stage': 'replay_completed', 'run_id': job['run_id'], 'completed_runs': len(runs),
                   'elapsed_seconds': one['elapsed_seconds'], 'max_absolute_error': one['max_absolute_error'],
                   'frozen_threshold_mask_differences': one['frozen_threshold_mask_differences'],
                   'estimated_remaining_seconds': elapsed / len(runs) * (36 - len(runs))})
        write(output / 'array_comparisons.json', arrays)
        total_values = sum(a['values'] for a in arrays)
        final = {'created_utc': initial['created_utc'], 'completed_utc': utc(), 'status': 'complete',
                 'environment': environment, 'replayed_runs': len(runs), 'replayed_arrays': len(arrays),
                 'original_objects': 55, 'elapsed_seconds': time.monotonic() - started,
                 'checkpoint_loads_strict': sum(r['checkpoint_load']['strict_state_dict_load'] for r in runs),
                 'exact_equal_arrays': sum(a['array_equal'] for a in arrays),
                 'array_bytes_equal_arrays': sum(a['array_bytes_equal'] for a in arrays),
                 'file_bytes_equal_arrays': sum(a['file_bytes_equal'] for a in arrays),
                 'max_absolute_error': max(a['max_absolute_error'] for a in arrays),
                 'mean_absolute_error': sum(a['sum_absolute_error'] for a in arrays) / total_values,
                 'frozen_threshold_mask_differences': sum(a['frozen_threshold_mask_differences'] for a in arrays),
                 'max_absolute_macro_metric_delta': {k: max(abs(r['category_macro_delta'][k]) for r in runs) for k in METRICS},
                 'max_absolute_target_metric_delta': {k: max(r['per_target_max_absolute_metric_delta'][k] for r in runs) for k in METRICS},
                 'input_files_verified': len(input_hashes), 'model_source_files_verified': len(source_hashes),
                 'preflight_sha256': sha(output / 'preflight.json'), 'checkpoint_inference_performed': True,
                 'training_performed': False, 'test_arrays_read': False, 'threshold_refitted': False, 'pca_refitted': False,
                 'original_predictions_overwritten': False}
        require(final['replayed_runs'] == 36 and final['replayed_arrays'] == 1980, 'Incomplete final replay')
        write(output / 'audit.json', final)
        (output / 'AUDIT.md').write_text(markdown(final, runs))
        event({'stage': 'all_complete', 'replayed_runs': 36, 'replayed_arrays': 1980,
               'elapsed_seconds': final['elapsed_seconds']})
        return final
    except Exception as exc:
        write(output / 'failure.json', {'time_utc': utc(), 'completed_runs': len(runs),
                                       'error_type': type(exc).__name__, 'error': str(exc)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('summary', 'b-reference', 'objects', 'manifest', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    result = run(**vars(parser.parse_args(argv)))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
