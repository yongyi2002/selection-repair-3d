#!/usr/bin/env python3
"""Execute registered identity baselines/E5 from the immutable final tag.

Synthetic uses copied validation objects and the strict test-shaped interfaces.
Validation preserves its true split and uses the same statistics cores directly.
Production requires both saved rehearsal gates. No thresholds, PCA, transforms,
operators or method choices are fitted here.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from srepair.eval import run_log, summarize_test_batch as batch_api
from srepair.eval import summarize_test_sensitivity as sensitivity
from srepair.eval.predictions import write_prediction, read_prediction
from srepair.model.configuration import ExperimentConfig
from srepair.model.experiment import build_model

PROTOCOLS = ('text', 'click')
METHODS = ('main', 'raw', 'smooth16', 'pointsam_mask')
BASELINES = METHODS[1:]
SEEDS = ('0', '1', '2')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def resolve(path):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def binding(config, name):
    value = config.get(name, config.get('bindings', {}).get(name))
    require(isinstance(value, dict) and set(value) >= {'path', 'sha256'}, 'Missing execution binding: ' + name)
    path = resolve(value['path'])
    require(sha(path) == value['sha256'], 'Changed execution binding: ' + name)
    return path


def native_contract(native):
    mode = native.get('mode')
    require(mode in ('synthetic', 'val', 'test') and native.get('complete') is True, 'Incomplete native execution')
    require(native.get('checkpoint_count') == 57 and native.get('condition_cells') == 249,
            'Native run does not cover all registered models/conditions')
    rows = native['object_rows']
    require(len(rows) == {'synthetic': 2, 'val': 55, 'test': 155}[mode]
            and len({r['object_id'] for r in rows}) == len(rows), 'Wrong complete object population')
    require(all(isinstance(r['object_id'], str) and batch_api.NAME.fullmatch(r['object_id']) for r in rows), 'Unsafe object ID')
    expected_split = 'val' if mode == 'val' else 'test'
    require(all(r['split'] == expected_split and type(r['seen']) is bool for r in rows), 'Wrong native split/group')
    if mode == 'val':
        require(all(r['seen'] for r in rows), 'Validation must remain seen-only')
    else:
        require({r['seen'] for r in rows} == {True, False}, 'Both registered groups must be retained')
    selected = [r for r in native['runs'] if r['arm'] in ('B01', 'B02')]
    require(len(selected) == 6 and {(r['protocol'], str(r['seed'])) for r in selected}
            == {(p, s) for p in PROTOCOLS for s in SEEDS}, 'Require all six original main runs')
    require(all(r['arm'] == ('B01' if r['protocol'] == 'text' else 'B02')
                and r['split'] == expected_split and 'identity' in r['transforms'] for r in selected), 'Wrong selected main identity')
    if mode != 'synthetic':
        require(all(r['checkpoint_sha256'] == r['original_checkpoint_sha256'] for r in selected),
                'Only synthetic smoke may use manifest-rebound checkpoint derivatives')
    return selected


def command(argv, label, output, artifact, *, deps, resume=False):
    """Resume only complete, hash-bound stage outputs; never overwrite evidence."""
    marker = output / 'stages' / (label + '.json')
    if marker.exists():
        require(resume, 'Existing stage requires --resume: ' + label)
        old = read(marker)
        require(old['argv'] == argv and old['complete'] and old['exit_code'] == 0, 'Changed/failed stage: ' + label)
        require(all(sha(p) == h for p, h in old['artifact_sha256'].items()), 'Completed stage changed: ' + label)
        return old
    require(not artifact.exists(), 'Partial stage output needs explicit diagnosis; refusing overwrite: ' + str(artifact))
    logs = output / 'logs'; logs.mkdir(exist_ok=True)
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'src'), str(deps), env.get('PYTHONPATH', '')])
    env['OMP_NUM_THREADS'] = env['MKL_NUM_THREADS'] = '4'
    start = time.monotonic()
    with (logs / (label + '.log')).open('x') as stream:
        proc = subprocess.run(argv, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, text=True)
    value = {'argv': argv, 'complete': proc.returncode == 0, 'exit_code': proc.returncode,
             'seconds': time.monotonic() - start, 'artifact_sha256':
             {str(p): sha(p) for p in sorted(artifact.rglob('*')) if p.is_file()} if artifact.exists() else {}}
    write(marker, value)
    require(proc.returncode == 0 and value['artifact_sha256'], label + ' failed; see immutable stage/log')
    return value


def import_val(source, objects, rows, output, checkpoint, checkpoint_sha, expected, manifest_sha):
    """Strict val bridge without pretending validation is a test split."""
    source, objects, output, checkpoint = map(Path, (source, objects, output, checkpoint))
    require(not output.exists(), 'Refusing to overwrite val import')
    cfg = read(source / 'config.json'); audit = read(source.parents[1] / 'audit.json')
    protocol = expected['protocol']; seed = int(expected['seed'])
    require(cfg['split'] == 'val' and cfg['transform'] == 'identity' and cfg['protocol'] == protocol
            and cfg['point_order'] == 'points.npy' and cfg['evaluation_source'] == 'real', 'Not an identity val export')
    require(sha(checkpoint) == checkpoint_sha == cfg['checkpoint_sha256'] == audit['checkpoint_sha256'], 'Val checkpoint mismatch')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    c = ExperimentConfig(**state['config'])
    require(state.get('format_version') == 1 and state.get('steps_completed') == c.steps
            and c.protocol == protocol and c.seed == seed and c.dino == 'pca64' and c.representation == 'raw'
            and c.source == 'real' and c.head == 'direct' and c.train_ids is None
            and c.backbone == ('small' if protocol == 'text' else 'pointnet2')
            and c.steps == (4000 if protocol == 'text' else 8000), 'Wrong val main configuration')
    model = build_model(c); model.load_state_dict(state['model'], strict=True); del model
    require(state['manifest_sha256'] == manifest_sha and cfg['output_threshold'] == expected['output_threshold']
            == state['output_threshold'] and audit['threshold_refitted'] is False and audit['pca_refitted'] is False,
            'Val threshold/manifest/refit mismatch')
    target_key = 'set_targets' if protocol == 'text' else 'instance_targets'
    require(cfg['row_order'] == 'meta.json/' + target_key and set(cfg['objects']) == {r['object_id'] for r in rows}, 'Val target population mismatch')
    sources = {str(p): sha(p) for p in (checkpoint, source / 'config.json', source / 'metrics.json', source.parents[1] / 'audit.json')}
    pca = checkpoint.parent / 'pca.npz'; pca_meta = pca.with_suffix('.json'); info = read(pca_meta)
    require(sha(pca) == state['pca_sha256'] == expected['pca_sha256'] == info['pca_sha256']
            and info['train_ids_sha256'] == state['train_ids_sha256']
            and info['feature_scale'] == state['dino_feature_scale'], 'Val PCA/scale mismatch')
    sources.update({str(p): sha(p) for p in (pca, pca_meta)})
    required_names = {'meta.json', 'points.npy', 'feat_vis.npy', 'dino_feat.npy',
                      'gt_mask_set.npy' if protocol == 'text' else 'gt_mask_instance.npy', f'raw_prompt_{protocol}_logit.npy'}
    if protocol == 'click': required_names.add('prompt_vis_click.npy')
    expected_inputs = {r['object_id'] + '/' + n for r in rows for n in required_names}
    require(set(audit['files_sha256']) in (expected_inputs, expected_inputs | {'../status.json'}), 'Incomplete native val input audit')
    for name, expected_sha in audit['files_sha256'].items():
        path = objects.parent / 'status.json' if name == '../status.json' else objects / name
        require(sha(path) == expected_sha, 'Val native input audit changed: ' + name); sources[str(path)] = expected_sha
    arrays = {}
    for row in rows:
        oid = row['object_id']; folder = objects / oid; meta = read(folder / 'meta.json')
        require(meta['split'] == 'val' and meta['seen'] is True
                and all(meta[k] == row[k] for k in ('object_id', 'category', 'seen', 'split')), 'Non-val input in val bridge')
        entry = cfg['objects'][oid]
        require(entry['targets'] == meta[target_key] and entry['category'] == meta['category'] and entry['seen'] is True,
                'Val native target/category identity mismatch')
        path = source / (oid + '.npy'); require(sha(path) == entry['sha256'], 'Val prediction changed')
        array = np.load(path, allow_pickle=False)
        require(array.dtype == np.float32 and array.shape == (len(meta[target_key]), c.points)
                and np.isfinite(array).all() and ((array >= 0) & (array <= 1)).all(), 'Bad val probabilities')
        sources[str(path)] = entry['sha256']; arrays[oid] = array
    for oid, scores in arrays.items():
        write_prediction(output / protocol, objects / oid, protocol, scores)
        require(np.array_equal(read_prediction(output / protocol, objects / oid, protocol), scores), 'Val bridge changed probabilities')
    receipt = {'schema': 'srepair_val_identity_import_v1', 'split': 'val', 'protocol': protocol, 'seed': seed,
               'checkpoint_sha256': checkpoint_sha, 'output_threshold': cfg['output_threshold'], 'manifest_sha256': manifest_sha,
               'strict_state_dict_load': True, 'probabilities_modified': False, 'threshold_retuned': False,
               'object_ids': sorted(arrays), 'source': str(source), 'source_file_sha256': sources,
               'complete_registered_val_split': True, 'test_evaluated': False, 'training_performed': False}
    write(output / protocol / 'import_metadata.json', receipt)
    return receipt


def make_receipt(native, executions, imported, pointsam, output, log, e5, e5_sha):
    mode = native['mode']; is_val = mode == 'val'; rows = native['object_rows']
    receipt = {'schema': 'srepair_identity_val_batch_v1' if is_val else 'srepair_identity_test_batch_v1',
               'synthetic_test': mode == 'synthetic', 'condition': 'identity',
               'manifest': native['effective_manifest'], 'frozen_tag': native['execution_tag'],
               'e5_config_sha256': e5_sha, 'protocols': {}, 'tasks': [], 'mode': mode}
    baseline_doc = read(ROOT / e5['baseline_candidate'])
    bt = {(r['protocol'], r['method']): r['output_threshold'] for r in baseline_doc['settings']}
    repetition = {}
    for protocol in PROTOCOLS:
        contracts = {}
        first = executions[(protocol, '0')]
        inputs = read(first / 'input_hashes.json')
        for row in rows:
            oid = row['object_id']; sidecar = read(first / 'predictions/main' / protocol / (oid + '.json'))
            contracts[oid] = {'category': row['category'], 'seen': row['seen'],
                              'identity': {k: sidecar[k] for k in batch_api.IDENTITY_FIELDS}, 'input_sha256': inputs[oid][protocol]}
        thresholds = {s: read(imported[(protocol, s)] / protocol / 'import_metadata.json')['output_threshold'] for s in SEEDS}
        methods = {'main': {'kind': 'learned', 'seeds': list(SEEDS), 'thresholds': thresholds}}
        methods.update({m: {'kind': 'deterministic', 'seeds': ['deterministic'],
                           'thresholds': {'deterministic': bt[(protocol, m)]}} for m in BASELINES})
        spec = {'objects': contracts, 'methods': methods,
                'baseline_thresholds': {m: bt[(protocol, m)] for m in ('raw', 'smooth16')},
                'comparisons': [{'method': 'main', 'baseline': m} for m in BASELINES]}
        receipt['protocols'][protocol] = spec
        repetition[protocol] = {}
        for method in BASELINES:
            mask = {}; edits = {cell: {} for cell in batch_api.EDIT_CELLS}; probabilities = {}
            for seed in SEEDS:
                root = executions[(protocol, seed)]
                mask[seed] = read(root / protocol / 'records.json')[method]
                for cell in edits:
                    edits[cell][seed] = read(root / protocol / 'edit_records.json')[method + '/' + cell]
                probabilities[seed] = {r['object_id']: sha(root / 'predictions' / method / protocol / (r['object_id'] + '.npy')) for r in rows}
            batch_api.fold_runs(mask, 'deterministic')
            for values in edits.values(): batch_api.fold_runs(values, 'deterministic')
            require(all(v == probabilities['0'] for v in probabilities.values()), 'Deterministic baseline probability drift')
            repetition[protocol][method] = {'mask_and_all_edit_records_equal': True,
                                           'probability_sha256': probabilities['0'], 'observations': 3, 'retained_runs': 1}
        for method, setting in methods.items():
            for seed in setting['seeds']:
                root = executions[(protocol, '0' if method != 'main' else seed)]
                cfg = read(root / 'config.json')
                task = {'protocol': protocol, 'method': method, 'seed': seed, 'source_method': method, 'output_root': str(root)}
                task['file_sha256'] = {n: sha(root / n) for n in sorted(batch_api.required_files(task, contracts))}
                task['summary_sha256'] = task['file_sha256'][protocol + '/summary.json']
                if not is_val:
                    task.update(evaluation_log=str(log), log_entry_sha256=batch_api.digest(cfg['test_log_entry']))
                if method == 'main':
                    path = imported[(protocol, seed)] / protocol / 'import_metadata.json'
                    task['learned_binding'] = {'kind': 'c_import_metadata', 'path': str(path), 'sha256': sha(path),
                                               'expected_checkpoint_sha256': read(path)['checkpoint_sha256']}
                receipt['tasks'].append(task)
    require(len(receipt['tasks']) == 12, 'Incorrect collapsed task count')
    write(output / 'BASELINE_REPETITION_AUDIT.json', repetition)
    return receipt


def aggregate_val(receipt, e5, output, bootstrap, seed):
    """Reuse exact statistic cores while retaining genuine validation provenance."""
    admitted = {}
    for task in receipt['tasks']:
        protocol, method, label = task['protocol'], task['method'], task['seed']; root = Path(task['output_root'])
        require(all(sha(root / p) == h for p, h in task['file_sha256'].items()), 'Val evaluation changed before aggregation')
        cfg = read(root / 'config.json'); require(cfg['split'] == 'val' and cfg['test_semantic_evaluation'] is False, 'Val relabeling forbidden')
        add_seen = lambda rows: [{**r, 'seen': True} for r in rows]
        value = {'mask': add_seen(read(root / protocol / 'records.json')[method]),
                 'edits': {c: add_seen(read(root / protocol / 'edit_records.json')[method + '/' + c]) for c in batch_api.EDIT_CELLS},
                 'controls': add_seen(read(root / protocol / 'gt_edit_controls.json'))}
        admitted[(protocol, method, label)] = value
    tables = batch_api.aggregate(receipt, admitted, bootstrap=bootstrap, seed=seed)
    sens = sensitivity.summarize_admitted(receipt, admitted, e5, bootstrap=bootstrap, seed=seed)
    continuous, curves, paired = sensitivity.flatten(sens, e5)
    result = {'schema': 'srepair_final_val_identity_summary_v1', 'complete': True, 'mode': 'val',
              'validation_only': True, 'final_test_evaluated': False, 'bootstrap_resamples': bootstrap,
              'bootstrap_seed': seed, 'task_count': 12, 'tables': tables}
    write(output / 'aggregate/summary.json', result)
    write(output / 'sensitivity/summary.json', {'schema': 'srepair_final_val_sensitivity_v1', 'complete': True,
          'validation_only': True, 'final_test_evaluated': False, 'tables': sens, 'continuous': continuous,
          'sensitivity': curves, 'paired': paired, 'background_taus': e5['sensitivity']['background_taus'],
          'best_tau_selected': False, 'bootstrap_resamples': bootstrap, 'bootstrap_seed': seed})
    return result


def run(native_summary, output, execution_config, *, gates=None, resume=False):
    native_summary, output, execution_config = map(lambda p: Path(p).resolve(), (native_summary, output, execution_config))
    native = read(native_summary); selected = native_contract(native); mode = native['mode']
    api = module(ROOT / 'scripts/validate_final_execution.py', 'final_execution_validator')
    config = api.validate(execution_config, require_tag=True)
    require(native['execution_tag'] == config['execution_tag'] and native['execution_commit'] == config['execution_commit']
            and native['execution_config_sha256'] == config['config_sha256'], 'Native execution/tag configuration differs')
    if mode == 'test':
        require(gates is not None, 'Production downstream requires both rehearsal gates')
        api.check_gates(Path(gates), execution_config, config['execution_commit'])
    e5_path, baseline_path = binding(config, 'e5'), binding(config, 'baseline')
    e5 = sensitivity.validator.validate(read(e5_path))
    require(e5['status'] == 'frozen' and e5['frozen_tag'] == config['execution_tag'], 'Unsigned E5 configuration')
    for item in selected:
        expected = e5['selected_main_checkpoints'][item['protocol']][str(item['seed'])]
        require(item['original_checkpoint_sha256'] == expected['checkpoint_sha256']
                and item['output_threshold'] == expected['output_threshold'], 'Native selected main differs from signed E5 binding')
    objects = Path(native['objects_root']).resolve(); manifest = Path(native['effective_manifest']['path']).resolve()
    require(sha(manifest) == native['effective_manifest']['sha256'], 'Native effective manifest changed')
    if mode != 'synthetic':
        require(objects == Path(config['dataset']['objects_path']).resolve()
                and sha(manifest) == config['dataset']['manifest_sha256'], 'Wrong production/val dataset root')
    plan = {'schema': 'srepair_final_downstream_plan_v1', 'mode': mode, 'native_summary_sha256': sha(native_summary),
            'execution_config_sha256': config['config_sha256'], 'execution_tag': config['execution_tag'],
            'execution_commit': config['execution_commit'], 'e5_config_sha256': sha(e5_path),
            'baseline_sha256': sha(baseline_path), 'objects_root': str(objects), 'manifest_sha256': sha(manifest)}
    if output.exists(): require(resume and read(output / 'PLAN.json') == plan, 'Existing output requires an identical --resume plan')
    else: output.mkdir(parents=True); write(output / 'PLAN.json', plan)
    runtime = config['runtime']; deps = resolve(runtime['pointsam_deps']); synthetic = mode == 'synthetic'
    log = ROOT / 'docs/test_run_log.jsonl' if mode == 'test' else output / 'rehearsal_run_log.jsonl'
    reason = ('SYNTHETIC copied-validation rehearsal' if synthetic else 'Full seen-val rehearsal' if mode == 'val' else 'Frozen registered production test') + '; final downstream identity/E4/E5'
    run_log.log_test_run(reason, {'entry_point': 'run_final_downstream', **plan}, extra={
        'execution_tag': config['execution_tag'], 'tag_commit': config['execution_commit'],
        'tag_object_sha': config.get('tag_object_sha'), 'mode': mode, 'synthetic_test': synthetic,
        'stage': 'downstream_orchestration', 'no_retuning': True}, log_path=log)
    psam = output / 'pointsam'
    argv = [sys.executable, str(ROOT / 'scripts/run_registered_pointsam.py'), '--execution-config', str(execution_config),
            '--data', str(objects), '--out', str(psam),
            '--source', str(resolve(runtime['pointsam_source'])), '--checkpoint', str(resolve(runtime['pointsam_weights'])),
            '--split', 'val' if mode == 'val' else 'test', '--limit', '0', '--num-groups', '512',
            '--group-size', '64', '--threads', '4', '--device', 'cpu', '--portable']
    if mode != 'val':
        argv += ['--manifest', str(manifest), '--test-reason', reason, '--run-log', str(log)]
        if synthetic: argv += ['--synthetic-test']
        else: argv += ['--gate-summary', str(Path(gates).resolve())]
    command(argv, 'pointsam', output, psam, deps=deps, resume=resume)
    psam_cfg, psam_status = read(psam / 'config.json'), read(psam / 'summary.json')
    require(psam_status['status'] == 'complete' and psam_status['completed_objects'] == len(native['object_rows'])
            and psam_cfg['checkpoint_sha256'] == read(baseline_path)['pointsam']['weights_sha256']
            and set(psam_cfg['object_ids']) == {r['object_id'] for r in native['object_rows']}, 'Point-SAM population/weights mismatch')
    ids = output / 'object_ids.json'; write(ids, [r['object_id'] for r in native['object_rows']])
    imported = {}; executions = {}; threshold_by_protocol = {p: {} for p in PROTOCOLS}
    baseline_doc = read(baseline_path); bt = {(r['protocol'], r['method']): r['output_threshold'] for r in baseline_doc['settings']}
    draws = 20 if synthetic else runtime['bootstrap_resamples']; seed = runtime['bootstrap_seed']
    for item in sorted(selected, key=lambda x: (x['protocol'], int(x['seed']))):
        protocol, label = item['protocol'], str(item['seed']); name = protocol + '_seed' + label
        source = Path(item['native_output_root']) / item['split'] / 'identity'
        bundle = output / 'imported' / protocol / ('seed' + label)
        if mode == 'val':
            marker = output / 'stages' / ('import_' + name + '.json')
            if not marker.exists():
                proof = import_val(source, objects, native['object_rows'], bundle, item['checkpoint'], item['checkpoint_sha256'],
                                   item, native['effective_manifest']['sha256'])
                write(marker, {'complete': True, 'artifact_sha256': {str(p): sha(p) for p in bundle.rglob('*') if p.is_file()}})
            else:
                require(resume and all(sha(p) == h for p, h in read(marker)['artifact_sha256'].items()), 'Val resume import changed')
        else:
            argv = [sys.executable, '-m', 'srepair.eval.import_test_predictions', '--source', str(source), '--objects', str(objects),
                    '--manifest', str(manifest), '--output', str(bundle), '--checkpoint', str(item['checkpoint']),
                    '--expected-checkpoint-sha', item['checkpoint_sha256'], '--test-reason', reason, '--run-log', str(log)]
            if synthetic: argv += ['--synthetic-test']
            command(argv, 'import_' + name, output, bundle, deps=deps, resume=resume)
        threshold = read(bundle / protocol / 'import_metadata.json')['output_threshold']
        require(threshold == item['output_threshold'], 'Imported frozen threshold differs')
        threshold_by_protocol[protocol][label] = threshold; imported[(protocol, label)] = bundle
        evalout = output / 'c_evaluation' / protocol / ('seed' + label)
        argv = [sys.executable, '-m', 'srepair.eval.evaluate', '--objects', str(objects), '--output', str(evalout),
                '--split', 'val' if mode == 'val' else 'test', '--protocol', protocol, '--object-list', str(ids),
                '--edits', '--bootstrap', str(draws), '--seed', str(seed), '--prediction', 'main=' + str(bundle),
                '--prediction', 'pointsam_mask=' + str(psam / 'predictions/mask')]
        for method, threshold in {**{m: bt[(protocol, m)] for m in BASELINES}, 'main': threshold}.items():
            argv += ['--method-threshold', method + '=' + str(threshold)]
        if mode != 'val':
            argv += ['--test-reason', reason, '--run-log', str(log)]
            if synthetic: argv += ['--synthetic-test']
        command(argv, 'evaluate_' + name, output, evalout, deps=deps, resume=resume)
        executions[(protocol, label)] = evalout
        print(json.dumps({'complete': name, 'mode': mode}), flush=True)
    receipt = make_receipt(native, executions, imported, psam, output, log, e5, sha(e5_path))
    batch = output / 'identity_batch.json'; write(batch, receipt)
    if mode == 'val':
        aggregated = aggregate_val(receipt, e5, output, draws, seed)
    else:
        argv = [sys.executable, '-m', 'srepair.eval.summarize_test_batch', '--batch', str(batch), '--output', str(output / 'aggregate'),
                '--reason', reason, '--run-log', str(log), '--bootstrap', str(draws), '--seed', str(seed)]
        if synthetic: argv += ['--synthetic-test']
        command(argv, 'aggregate', output, output / 'aggregate', deps=deps, resume=resume)
        argv = [sys.executable, '-m', 'srepair.eval.summarize_test_sensitivity', '--batch', str(batch), '--config', str(e5_path),
                '--output', str(output / 'sensitivity'), '--reason', reason, '--run-log', str(log), '--bootstrap', str(draws)]
        if synthetic: argv += ['--synthetic-test']
        command(argv, 'sensitivity', output, output / 'sensitivity', deps=deps, resume=resume)
        aggregated = read(output / 'aggregate/summary.json')
    require(aggregated['complete'], 'Incomplete downstream aggregate')
    baseline_reference = None
    if mode == 'val':
        reference = {(r['protocol'], r['method']): r['selected_validation_metrics']['iou'] for r in baseline_doc['settings']}
        differences = {p + '/' + m: abs(aggregated['tables'][p]['seen']['segmentation'][m]['mean']['iou'] - reference[(p, m)])
                       for p in PROTOCOLS for m in BASELINES}
        require(max(differences.values()) <= 1e-10, 'Fresh full-val baseline metrics differ from original references')
        baseline_reference = {'all_match': True, 'max_absolute_metric_error': max(differences.values()), 'by_baseline': differences}
    result = {'schema': 'srepair_final_downstream_summary_v1', 'complete': True, 'mode': mode, 'task_count': 12,
              'execution_tag': config['execution_tag'], 'execution_commit': config['execution_commit'],
              'execution_config_sha256': config['config_sha256'], 'native_summary': {'path': str(native_summary), 'sha256': sha(native_summary)},
              'manifest': native['effective_manifest'], 'objects': len(native['object_rows']), 'bootstrap_resamples': draws,
              'baseline_reference_comparison': baseline_reference, 'fresh_pointsam_inference': True,
              'valid_gt_controls_all_pass': True, 'original_tau_recordwise_exact': True,
              'deterministic_repetitions_verified_before_collapse': True,
              'registered_pointsam_adapter': 'text mask and exact clicks only; no topk computation or export',
              'test_evaluated': mode == 'test', 'synthetic_test': synthetic, 'training_performed': False,
              'thresholds_refitted': False, 'aggregate_sha256': sha(output / 'aggregate/summary.json'),
              'sensitivity_sha256': sha(output / 'sensitivity/summary.json'), 'batch_sha256': sha(batch),
              'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__), ROOT / 'src/srepair/eval/evaluate.py',
                               ROOT / 'src/srepair/eval/summarize_test_batch.py', ROOT / 'src/srepair/eval/summarize_test_sensitivity.py')}}
    write(output / 'SUMMARY.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native-summary', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execution-config', type=Path, default=ROOT / 'configs/final_test/execution.json')
    p.add_argument('--gates', '--gate-summary', dest='gates', type=Path)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args(); result = run(**vars(a))
    print(json.dumps({k: result[k] for k in ('complete', 'mode', 'task_count', 'test_evaluated')}))


if __name__ == '__main__':
    main()
