#!/usr/bin/env python3
"""Execute the approved 57-checkpoint registry from the immutable execution tag.

Modes preserve their true meaning: synthetic uses copied seen-val objects and
manifest-only checkpoint derivatives; val reloads the original checkpoints and
compares every original metric; test requires both hash-bound rehearsal gates.
No training, threshold selection, PCA fitting, or frozen model edit occurs.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from srepair.eval import run_log, summarize_native_test_batch as native
from srepair.model import predict as predictor
import run_synthetic_test_rehearsal as synthetic_api

METRIC_GROUPS = ('all', 'seen', 'unseen', 'low_coverage')
INFERENCE_FUNCTIONS = ('write_json', 'build_model', 'score_predictions', 'infer', 'export_predictions')
COMPARES = {
    'text': [('B01', 'B03'), ('B01', 'B05'), ('B01', 'B06'), ('B07', 'B03'),
             ('B09', 'B01'), ('B10', 'B01'), ('B13', 'B03'), ('B14', 'B03'), ('B15', 'B03')],
    'click': [('B02', 'B04'), ('B04', 'B08'), ('B11', 'B02'), ('B12', 'B02'),
              ('B17', 'B16'), ('B18', 'B16'), ('B19', 'B16')],
}
POINTSAM_ASSETS = ('clicks.json', 'cameras.json', 'visibility_by_view.npy',
                   *(f'rgb/view_{index:02d}.png' for index in range(8)))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def execution_api():
    path = ROOT / 'scripts/validate_final_execution.py'
    spec = importlib.util.spec_from_file_location('srepair_final_execution_validator', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git_source(commit, name):
    return subprocess.check_output(['git', '-C', str(ROOT), 'show',
        f'{commit}:src/srepair/model/{name}'], text=True)


def inference_asts(source):
    nodes = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(source).body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in INFERENCE_FUNCTIONS}
    require(set(nodes) == set(INFERENCE_FUNCTIONS), 'Incomplete inference compatibility proof')
    return nodes


def runtime_compatibility(mapping):
    """Training provenance and the actual execution tree are separate identities."""
    current = {p.name: sha(p) for p in (ROOT / 'src/srepair/model').glob('*.py')}
    proofs = {}
    for row in mapping:
        commit = row['training_commit']
        if commit in proofs:
            continue
        audit = read(Path(row['local_original_checkpoint']).with_name('audit.json'))
        old = audit['model_code_sha256']
        require(set(old) == set(current), 'Runtime model module inventory differs from training')
        differences = []
        for name, expected in old.items():
            require(Path(name).name == name and name.endswith('.py'), 'Unsafe source inventory')
            historical = git_source(commit, name)
            require(hashlib.sha256(historical.encode()).hexdigest() == expected,
                    f'Training source commit does not match audit: {commit}/{name}')
            if current[name] != expected:
                require(name == 'experiment.py', 'Inference module changed: ' + name)
                require(inference_asts(historical) == inference_asts((ROOT / 'src/srepair/model/experiment.py').read_text()),
                        'Inference functions differ from historical training implementation')
                differences.append({'module': name, 'training_sha256': expected,
                    'execution_sha256': current[name], 'inference_function_asts_equal': True,
                    'scope': 'Resume/training bookkeeping differs; execution functions are AST-identical.'})
        proofs[commit] = {'training_commit': commit, 'training_model_code_sha256': old,
                          'execution_model_code_sha256': current, 'compatible_differences': differences}
    return proofs


def registry_contract(rows, mapping):
    require(len(rows) == 57 and len(mapping) == 57, 'Exactly 57 model checkpoints are required')
    expected = {(r['arm'], r['seed']): r for r in rows}
    local = {(r['arm'], r['seed']): r for r in mapping}
    require(len(expected) == len(local) == 57 and set(expected) == set(local), 'Registry/local mapping differs')
    require(len({r['arm'] for r in rows}) == 19 and
            all({r['seed'] for r in rows if r['arm'] == arm} == {0, 1, 2}
                for arm in {r['arm'] for r in rows}), 'Require 19 arms and three original seeds')
    require(len({r['checkpoint_sha256'] for r in rows}) == 57 and
            sum(len(r['transforms']) for r in rows) == 249 and
            sum(len(r['transforms']) == 9 for r in rows) == 24, 'Final condition inventory differs')
    result = []
    for key, row in expected.items():
        match = local[key]
        require(all(match[k] == v for k, v in row.items()), 'Local mapping changes registered semantics')
        checkpoint = Path(match['local_original_checkpoint'])
        require(checkpoint.is_file() and not checkpoint.is_symlink() and sha(checkpoint) == row['checkpoint_sha256'],
                f'Original checkpoint changed: {key}')
        for name, digest in match['source_metadata_sha256'].items():
            require(Path(name).name == name and sha(checkpoint.with_name(name)) == digest,
                    f'Original model/PCA/metadata changed: {key}/{name}')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        require(state.get('format_version') == 1 and state['manifest_sha256'] == row['manifest_sha256']
                and state['config']['seed'] == row['seed'] and state['config']['protocol'] == row['protocol']
                and state['config']['transforms'] == row['transforms'] and
                state['output_threshold'] == row['output_threshold'] and
                state['steps_completed'] == row['updates_trained'] == state['config']['steps'],
                f'Checkpoint fields differ from final registration: {key}')
        if row['pca_sha256'] is not None:
            require(sha(checkpoint.with_name('pca.npz')) == row['pca_sha256'] and
                    state['pca_sha256'] == row['pca_sha256'] and
                    state['dino_feature_scale'] == row['dino_feature_scale'], 'PCA or scale differs')
        result.append({**match, 'run_id': f"{row['arm']}_seed{row['seed']}",
                       'checkpoint_config_sha256': native.digest(state['config'])})
    return result


def compare_metrics(actual, reference, tolerance=1e-10):
    """Compare every saved original object/category/aggregate metric, not paths."""
    errors = []
    count = 0
    def visit(a, b, path):
        nonlocal count
        if isinstance(b, dict):
            require(isinstance(a, dict) and set(a) == set(b), 'Metric keys differ: ' + path)
            for key in b:
                visit(a[key], b[key], path + '/' + key)
        elif isinstance(b, list):
            require(isinstance(a, list) and len(a) == len(b), 'Metric list shape differs: ' + path)
            for i, (x, y) in enumerate(zip(a, b)):
                visit(x, y, path + '/' + str(i))
        elif type(b) in (float, int):
            require(type(a) in (float, int), 'Metric type differs: ' + path)
            error = abs(a - b)
            count += 1
            if error > tolerance:
                errors.append({'path': path, 'actual': a, 'reference': b, 'absolute_error': error})
        else:
            require(a == b, 'Metric identity differs: ' + path)
    for condition, expected in reference.items():
        require(condition in actual, 'Missing original condition: ' + condition)
        for group in METRIC_GROUPS:
            visit(actual[condition][group], expected[group], condition + '/' + group)
    maximum = max((e['absolute_error'] for e in errors), default=0.0)
    # Include sub-tolerance differences in the reported maximum as well.
    def numeric_delta(a, b):
        if isinstance(b, dict): return max((numeric_delta(a[k], v) for k, v in b.items()), default=0.0)
        if isinstance(b, list): return max((numeric_delta(x, y) for x, y in zip(a, b)), default=0.0)
        return abs(a-b) if type(b) in (float, int) else 0.0
    maximum = max([maximum] + [numeric_delta(actual[c][g], reference[c][g])
                              for c in reference for g in METRIC_GROUPS])
    return {'all_match': not errors, 'numeric_values_compared': count,
            'max_absolute_metric_error': maximum, 'tolerance': tolerance, 'mismatches': errors[:30]}


@contextmanager
def tagged_logger(extra, destination):
    original = run_log.log_test_run
    def wrapped(reason, config, extra=None, *, log_path=None):
        return original(reason, config, {**dict(extra or {}), **provenance}, log_path=destination)
    provenance = dict(extra)
    run_log.log_test_run = wrapped
    try:
        yield original
    finally:
        run_log.log_test_run = original


def output_hashes(folder):
    return {str(p.relative_to(folder)): sha(p) for p in sorted(Path(folder).rglob('*')) if p.is_file()}


def verify_input_release(audit, inventory, *, synthetic=False, objects=None):
    """Bind hashes actually observed by B to A's immutable released inventory."""
    for name, digest in audit['files_sha256'].items():
        if name == '../status.json':
            continue  # Admission metadata is retained in the audit, not an object file.
        parts = Path(name).parts
        require(len(parts) == 2 and parts[0] in inventory['objects'], 'Unknown observed object input')
        oid, filename = parts
        expected = inventory['objects'][oid].get(filename)
        require(expected is not None, 'Input absent from the frozen release: ' + name)
        if synthetic and filename == 'meta.json':
            meta = read(Path(objects) / oid / filename)
            require(meta.get('synthetic_test') is True and meta.get('source_meta_sha256') == expected,
                    'Synthetic metadata is not a declared copy of the frozen val source')
        else:
            require(digest == expected, 'Observed input differs from the frozen release: ' + name)


def enrich_synthetic_pointsam(source_objects, copied_objects, rows, inventory):
    """Copy rendered RGB/click/camera inputs for the same admitted val objects."""
    proof = {}
    for row in rows:
        oid = row['object_id']
        source = Path(source_objects) / oid
        target = Path(copied_objects) / oid
        original, copied = read(source / 'meta.json'), read(target / 'meta.json')
        require(original['split'] == 'val' and original['seen'] is True and
                original['object_id'] == copied['object_id'] == oid and copied.get('synthetic_test') is True,
                'Point-SAM synthetic assets must come from the same admitted seen-val object')
        require(sha(source / 'meta.json') == copied['source_meta_sha256'] == inventory['objects'][oid]['meta.json'],
                'Point-SAM source metadata differs from the frozen val release')
        proof[oid] = {}
        for name in POINTSAM_ASSETS:
            src, dst = source / name, target / name
            require(src.is_file() and not src.is_symlink() and sha(src) == inventory['objects'][oid][name],
                    'Frozen Point-SAM source asset changed: ' + oid + '/' + name)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
            require(not dst.is_symlink() and sha(dst) == sha(src), 'Synthetic Point-SAM copy differs')
            proof[oid][name] = sha(src)
    return proof


def validate_completed(receipt, expected):
    require(receipt['complete'] is True and receipt['binding'] == expected, 'Resume binding differs')
    folder = Path(receipt['native_output_root'])
    require(output_hashes(folder) == receipt['output_sha256'], 'Completed run outputs changed')
    return receipt['run']


def object_contract(manifest, objects, split, protocols):
    rows = [r for r in read(manifest)['objects'] if r['split'] == split]
    require(rows and len({r['object_id'] for r in rows}) == len(rows), 'Empty/duplicate evaluation population')
    contracts = {}
    for protocol in protocols:
        contract = {}
        for row in rows:
            meta = read(Path(objects) / row['object_id'] / 'meta.json')
            require(all(meta[k] == row[k] for k in ('object_id', 'category', 'seen', 'split')), 'Object metadata differs from manifest')
            targets = meta['set_targets' if protocol == 'text' else 'instance_targets']
            contract[row['object_id']] = {'category': row['category'], 'seen': row['seen'],
                'targets': targets, 'shape': [len(targets), 2048]}
        contracts[protocol] = contract
    return rows, contracts


def build_receipt(runs, contracts, manifest, mode, log):
    receipt = {'schema': 'srepair_native_test_batch_v1', 'synthetic_test': mode == 'synthetic',
        'manifest': {'path': str(manifest), 'sha256': sha(manifest)}, 'protocols': {}, 'runs': []}
    for protocol, objects in contracts.items():
        receipt['protocols'][protocol] = {'objects': objects, 'input_sha256': {}, 'methods': {},
            'comparisons': [{'method': a, 'baseline': b} for a, b in COMPARES[protocol]]}
    for item in runs:
        protocol, arm = item['protocol'], item['arm']
        spec = receipt['protocols'][protocol]
        cfg = torch.load(item['checkpoint'], map_location='cpu', weights_only=True)['config']
        method = spec['methods'].setdefault(arm, {'seeds': [], 'conditions': item['transforms'],
                                                'representation': cfg['representation']})
        method['seeds'].append(str(item['seed']))
        folder = Path(item['native_output_root'])
        audit = read(folder / 'audit.json')
        for path, digest in audit['files_sha256'].items():
            require(path not in spec['input_sha256'] or spec['input_sha256'][path] == digest, 'Input hash differs across checkpoints')
            spec['input_sha256'][path] = digest
        receipt['runs'].append({'protocol': protocol, 'method': arm, 'seed': str(item['seed']),
            'checkpoint': item['checkpoint'], 'expected_checkpoint_sha256': item['checkpoint_sha256'],
            'expected_updates': item['steps'], 'checkpoint_config_sha256': item['checkpoint_config_sha256'],
            'output_threshold': item['output_threshold'], 'source_root': str(folder),
            'audit_sha256': sha(folder / 'audit.json'), 'results_sha256': sha(folder / 'results.json'),
            'source_log_path': str(log), 'source_log_entry_sha256': native.digest(audit['test_log_entry']),
            'export_json_sha256': {f"test/{c}/{n}.json": sha(folder / 'test' / c / (n + '.json'))
                for c in item['transforms'] for n in ('config', 'metrics')}})
    return receipt


def collect_records(runs, contracts, split):
    data = {}
    for item in runs:
        conditions = {}
        for condition in item['transforms']:
            folder = Path(item['native_output_root']) / split / condition
            export, metrics = read(folder / 'config.json'), read(folder / 'metrics.json')
            require(export['checkpoint_sha256'] == item['checkpoint_sha256'] and
                    export['output_threshold'] == item['output_threshold'] and
                    export['transform'] == condition and export['split'] == split,
                    'Native export changed frozen checkpoint/threshold/split/condition')
            objects = contracts[item['protocol']]
            require(set(export['objects']) == set(objects), 'Export object population differs')
            for oid, obj in objects.items():
                require(all(export['objects'][oid][k] == obj[k] for k in ('category','seen','targets','shape')),
                        'Export target/point order differs')
                native.probability_header(folder / (oid + '.npy'), obj['shape'], export['objects'][oid]['sha256'])
            records = native.metric_records(metrics, objects)
            for group, selected in [('all', records), ('seen', [r for r in records if r['seen']]),
                    ('unseen', [r for r in records if not r['seen']])]:
                native.verify_saved_aggregation(selected, metrics[group])
            conditions[condition] = records
        data[(item['protocol'], item['arm'], str(item['seed']))] = conditions
    return data


def run(mode, output, execution_config, *, objects=None, manifest=None, tag=None,
        preflight_only=False, resume=False, gate_summary=None):
    require(mode in ('synthetic', 'val', 'test'), 'Unknown execution mode')
    api = execution_api()
    execution_config = Path(execution_config).resolve()
    execution = api.validate(execution_config, require_tag=not preflight_only)
    require(tag is None or tag == execution['execution_tag'], 'CLI tag differs from frozen execution settings')
    manifest = Path(manifest or execution['dataset']['manifest_path']).resolve()
    objects = Path(objects or execution['dataset']['objects_path']).resolve()
    require(sha(manifest) == execution['dataset']['manifest_sha256'] and
            manifest == Path(execution['dataset']['manifest_path']).resolve() and
            objects == Path(execution['dataset']['objects_path']).resolve(), 'Dataset location/binding differs')
    require(not preflight_only or mode != 'test', 'Pre-tag preflight must not claim formal test mode')
    if mode == 'test':
        require(gate_summary is not None, 'Production test requires both rehearsal gates')
        api.check_gates(gate_summary, execution_config, execution['execution_commit'])
    rows = read(api.resolve(execution['registry']['path']))
    mapping = read(api.resolve(execution['local_mapping']['path']))
    items = registry_contract(rows, mapping)
    compatibility = runtime_compatibility(items)
    output = Path(output).resolve()
    binding = {'mode': mode, 'execution_tag': execution['execution_tag'],
        'execution_commit': execution['execution_commit'], 'execution_config_sha256': sha(execution_config),
        'registry_sha256': execution['registry']['sha256'],
        'mapping_sha256': execution['local_mapping']['sha256'],
        'source_manifest_sha256': sha(manifest), 'source_objects': str(objects), 'output_root': str(output)}
    if output.exists():
        require(resume and read(output / 'RUN_BINDING.json') == binding, 'Output exists or resume binding differs')
    else:
        output.mkdir(parents=True)
        write(output / 'RUN_BINDING.json', binding)
    write(output / 'preflight.json', {'complete': True, 'checkpoint_count': 57, 'condition_cells': 249,
        'runtime_compatibility': compatibility, 'metadata_only': True, 'binding': binding})
    if preflight_only:
        return {'complete': True, 'preflight_only': True, 'checkpoint_count': 57, 'condition_cells': 249}
    effective_manifest, effective_objects = manifest, objects
    release_inventory = read(execution['dataset']['verified_hashes_path'])
    pointsam_assets = None
    if mode == 'synthetic':
        target = output / 'synthetic_data'
        if target.exists():
            effective_manifest = target / 'manifest.json'
        else:
            effective_manifest, _, _, _ = synthetic_api.prepare_data(objects, manifest, target)
        effective_objects = effective_manifest.parent / 'objects'
        pointsam_assets = enrich_synthetic_pointsam(objects, effective_objects,
            read(effective_manifest)['objects'], release_inventory)
        write(output / 'synthetic_data/pointsam_assets.json', pointsam_assets)
    split = 'test' if mode == 'synthetic' else mode
    log = ROOT / 'docs/test_run_log.jsonl' if mode == 'test' else output / (mode + '_run_log.jsonl')
    provenance = {'execution_tag': execution['execution_tag'], 'execution_commit': execution['execution_commit'],
        'tag_object_sha': execution.get('tag_object_sha'), 'execution_config_sha256': sha(execution_config),
        'synthetic_test': mode == 'synthetic', 'evaluation_mode': mode, 'no_retuning': True}
    # Log admission before even evaluation-object metadata is opened.
    run_log.log_test_run('Frozen registry batch admission: ' + mode,
        {'entry_point': 'scripts/run_final_model_registry.py', **binding}, extra=provenance, log_path=log)
    object_rows, contracts = object_contract(effective_manifest, effective_objects, split, ('text', 'click'))
    require(len(object_rows) == (2 if mode == 'synthetic' else 55 if mode == 'val' else 155), 'Evaluation population count differs')
    if mode == 'val':
        require(all(r['seen'] is True for r in object_rows), 'Val rehearsal must use seen categories only')
    if mode == 'test':
        require(sum(r['seen'] for r in object_rows) == 55 and sum(not r['seen'] for r in object_rows) == 100,
                'Formal test seen/unseen counts differ')
    completed, references = [], []
    for item in items:
        run_id = item['run_id']; checkpoint = Path(item['local_original_checkpoint'])
        actual_checkpoint, proof = checkpoint, None
        if mode == 'synthetic':
            actual_checkpoint = output / 'checkpoints' / run_id / 'checkpoint.pt'
            if actual_checkpoint.exists():
                proof = read(actual_checkpoint.parent / 'SYNTHETIC_CHECKPOINT_PROVENANCE.json')
                require(proof['source_checkpoint_sha256'] == item['checkpoint_sha256'] and
                        proof['derived_checkpoint_sha256'] == sha(actual_checkpoint), 'Synthetic derivative differs')
            else:
                proof = synthetic_api.derive_checkpoint(checkpoint, actual_checkpoint, sha(effective_manifest))
        target = output / 'predictions' / run_id
        local_binding = {**binding, 'run_id': run_id, 'original_checkpoint_sha256': item['checkpoint_sha256'],
                         'actual_checkpoint_sha256': sha(actual_checkpoint), 'effective_manifest_sha256': sha(effective_manifest)}
        receipt_path = output / 'runs' / (run_id + '.json')
        if receipt_path.exists():
            value = validate_completed(read(receipt_path), local_binding)
        else:
            if target.exists():
                require(resume, 'Partial native output requires explicit --resume')
                attempts = output / 'failed_attempts'
                attempts.mkdir(exist_ok=True)
                destination = attempts / (run_id + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f'))
                shutil.move(str(target), str(destination))
                write(destination / 'RECOVERY.json', {'exact_binding': local_binding,
                    'reason': 'Explicit resume of incomplete run; no method/threshold/PCA choice or prior output overwritten.'})
            start = time.monotonic()
            extra = {**provenance, 'stage': 'registered_native_prediction', 'registry_arm': item['arm'],
                'original_checkpoint_sha256': item['checkpoint_sha256'],
                'actual_checkpoint_sha256': sha(actual_checkpoint), 'manifest_binding_modified_for_synthetic_rehearsal': mode == 'synthetic'}
            with tagged_logger(extra, log):
                if split == 'val':
                    run_log.log_test_run('Full seen-val frozen-checkpoint replay: ' + run_id,
                        {'checkpoint': str(actual_checkpoint), 'split': split, 'output': str(target)}, extra=extra, log_path=log)
                predictor.predict(actual_checkpoint, target, split=split, objects=effective_objects,
                    manifest=effective_manifest, device=execution['runtime']['device'],
                    test_reason=('SYNTHETIC ONLY: copied val inputs; ' if mode == 'synthetic' else
                                 'Frozen approved final test; ') + run_id if split == 'test' else None)
            value = {**item, 'original_checkpoint': str(checkpoint),
                'original_checkpoint_sha256': item['checkpoint_sha256'], 'checkpoint': str(actual_checkpoint),
                'checkpoint_sha256': sha(actual_checkpoint), 'native_output_root': str(target),
                'source_training_commit': item['training_commit'],
                'split': split, 'wall_seconds': time.monotonic() - start, 'synthetic_checkpoint_proof': proof}
        require(set(read(target / 'results.json')) == set(item['transforms']), 'Registered conditions not all executed')
        verify_input_release(read(target / 'audit.json'), release_inventory,
                             synthetic=mode == 'synthetic', objects=effective_objects)
        if mode == 'val':
            original = read(checkpoint.with_name('results.json'))['evaluation']
            require(set(original) == set(item['transforms']), 'Original reference condition list differs')
            comparison = compare_metrics(read(target / 'results.json'), original)
            references.append({'run_id': run_id, **comparison})
            require(comparison['all_match'], 'Validation reference mismatch: ' + run_id)
        if not receipt_path.exists():
            write(receipt_path, {'complete': True, 'binding': local_binding,
                                 'native_output_root': str(target), 'run': value, 'output_sha256': output_hashes(target)})
        completed.append(value)
        write(output / 'progress.json', {**binding, 'completed': len(completed), 'total': 57,
                                        'completed_condition_cells': sum(len(r['transforms']) for r in completed)})
        print(json.dumps({'mode': mode, 'completed': len(completed), 'total': 57,
                          'run_id': run_id, 'wall_seconds': round(value['wall_seconds'], 3)}), flush=True)
    data = collect_records(completed, contracts, split)
    receipt = build_receipt(completed, contracts, effective_manifest, mode, log) if split == 'test' else {
        'protocols': {p: {'methods': {arm: {'conditions': next(r['transforms'] for r in completed if r['arm'] == arm),
            'seeds': [str(r['seed']) for r in completed if r['arm'] == arm]} for arm in sorted({r['arm'] for r in completed if r['protocol'] == p})},
            'comparisons': [{'method': a, 'baseline': b} for a, b in COMPARES[p]]} for p in contracts}}
    if split == 'test':
        native.validate_receipt(receipt, mode == 'synthetic', 20 if mode == 'synthetic' else 5000)
        write(output / 'native_batch.json', receipt)
    bootstrap = 20 if mode == 'synthetic' else execution['runtime']['bootstrap_resamples']
    print(json.dumps({'mode': mode, 'stage': 'native_statistics', 'bootstrap': bootstrap}), flush=True)
    tables = native.summarize(receipt, data, bootstrap=bootstrap, seed=execution['runtime']['bootstrap_seed'])
    reference = {'all_match': all(r['all_match'] for r in references),
        'max_absolute_metric_error': max((r['max_absolute_metric_error'] for r in references), default=0.0),
        'numeric_values_compared': sum(r['numeric_values_compared'] for r in references), 'runs': references}
    if mode == 'val': write(output / 'reference_comparison.json', reference)
    summary = {'schema': 'srepair_final_model_registry_summary_v1', 'complete': True, **binding,
        'checkpoint_count': 57, 'condition_cells': 249, 'synthetic_test': mode == 'synthetic',
        'source_manifest': {'path': str(manifest), 'sha256': sha(manifest)},
        'effective_manifest': {'path': str(effective_manifest), 'sha256': sha(effective_manifest)},
        'objects_root': str(effective_objects), 'object_rows': object_rows, 'runs': completed,
        'reference_comparison': reference if mode == 'val' else None,
        'statistics': {'bootstrap_resamples': bootstrap, 'bootstrap_seed': execution['runtime']['bootstrap_seed'],
                       'tables': tables}, 'runtime_compatibility': compatibility,
        'synthetic_pointsam_assets': pointsam_assets,
        'original_weights_unchanged': all(sha(r['original_checkpoint']) == r['original_checkpoint_sha256'] for r in completed),
        'source_log': {'path': str(log), 'sha256_at_completion': sha(log)},
        'model_training_performed': False, 'threshold_or_pca_refitted': False,
        'real_test_arrays_read': mode == 'test',
        'limitations': ['Object bootstrap is conditional on fixed training seeds and selected models.',
            'Synthetic flags are artificial; synthetic results are interface checks only.',
            'Text Q3 pair B07-minus-B03 is sim-minus-real so the same-condition raw-trained baseline covers all declared method conditions.']}
    write(output / 'SUMMARY.json', summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('synthetic', 'val', 'test'), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execution-config', type=Path, default=ROOT / 'configs/final_test/execution.json')
    p.add_argument('--objects', type=Path); p.add_argument('--manifest', type=Path)
    p.add_argument('--tag'); p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--resume', action='store_true'); p.add_argument('--gate-summary', type=Path)
    args = p.parse_args()
    result = run(args.mode, args.output, args.execution_config, objects=args.objects, manifest=args.manifest,
                 tag=args.tag, preflight_only=args.preflight_only, resume=args.resume, gate_summary=args.gate_summary)
    print(json.dumps({k: result[k] for k in ('complete', 'checkpoint_count', 'condition_cells')}, indent=2))


if __name__ == '__main__':
    main()
