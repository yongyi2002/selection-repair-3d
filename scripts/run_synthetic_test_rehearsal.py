#!/usr/bin/env python3
"""Exercise B/C test interfaces on relabeled seen-validation COPIES only.

This is NOT real test evaluation or a test replay of original checkpoints.
Derived checkpoint copies change only their top-level manifest binding. Model
tensors, config, PCA bytes, feature scale and thresholds remain unchanged.
The original B CLI is run through runpy in a separate process with only its
logger wrapped to add synthetic provenance and use a dedicated shared log.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from srepair.eval.predictions import write_prediction, read_prediction

ARRAYS = ('points.npy', 'feat_vis.npy', 'dino_feat.npy', 'gt_mask_set.npy', 'gt_mask_instance.npy',
          'raw_prompt_text_logit.npy', 'raw_prompt_click_logit.npy', 'prompt_vis_click.npy')
PROTOCOLS = ('text', 'click')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def choose_validation_objects(manifest):
    """No metrics-based selection and no fallback to train/unseen/test rows."""
    rows = [r for r in manifest['objects'] if r['split'] == 'val' and r['seen'] is True]
    categories = sorted({r['category'] for r in rows})
    require(len(categories) >= 2, 'Need two distinct seen-validation categories')
    chosen = [min((r for r in rows if r['category'] == c), key=lambda r: r['object_id']) for c in categories[:2]]
    for row in chosen:
        require(Path(row['object_id']).name == row['object_id'] and row['object_id'] not in ('.', '..'), 'Unsafe source object ID')
    return chosen


def prepare_data(source_objects, source_manifest, destination):
    source_objects, source_manifest, destination = map(Path, (source_objects, source_manifest, destination))
    require(not destination.exists(), 'Synthetic data directory already exists')
    chosen = choose_validation_objects(load(source_manifest))
    destination.mkdir(parents=True)
    (destination / 'objects').mkdir()
    hashes = {str(source_manifest.resolve()): sha(source_manifest)}
    rows, changes = [], []
    for index, original in enumerate(chosen):
        oid = original['object_id']; source = source_objects / oid
        require(source.resolve().is_relative_to(source_objects.resolve()) and not source.is_symlink(), 'Source folder escapes original data')
        meta = load(source / 'meta.json')
        require(all(meta[k] == original[k] for k in ('object_id', 'category', 'split', 'seen'))
                and meta['split'] == 'val' and meta['seen'] is True, 'Source is not an admitted seen-val object')
        hashes[str((source / 'meta.json').resolve())] = sha(source / 'meta.json')
        target = destination / 'objects' / oid; target.mkdir()
        for name in ARRAYS:
            path = source / name
            require(path.is_file() and not path.is_symlink(), 'Missing/link source array: ' + name)
            hashes[str(path.resolve())] = sha(path)
            shutil.copyfile(path, target / name)
            require(sha(target / name) == hashes[str(path.resolve())], 'Copied array changed')
        changed = copy.deepcopy(meta)
        changed.update(split='test', seen=index == 0, synthetic_test=True,
                       synthetic_source_split='val', synthetic_source_seen=True,
                       source_meta_sha256=sha(source / 'meta.json'), development_only=True,
                       excluded_from_final_test=True)
        write(target / 'meta.json', changed)
        row = copy.deepcopy(original)
        row.update(split='test', seen=index == 0, synthetic_test=True, development_only=True)
        rows.append(row)
        changes.append({'object_id': oid, 'category': row['category'], 'source_split': 'val', 'source_seen': True,
                        'synthetic_split': 'test', 'synthetic_seen': index == 0,
                        'source_meta_sha256': sha(source / 'meta.json'), 'synthetic_meta_sha256': sha(target / 'meta.json'),
                        'array_bytes_unchanged': True})
    manifest = {'purpose': 'SYNTHETIC interface rehearsal: seen-val copies relabeled test; not real held-out evaluation',
                'synthetic_test': True, 'source_manifest_sha256': sha(source_manifest), 'objects': rows}
    write(destination / 'manifest.json', manifest)
    write(destination / 'status.json', {'training_ready': True, 'synthetic_test': True, 'objects': len(rows),
                                       'real_test_arrays_read': False, 'semantic_test_metrics_evaluated': False})
    return destination / 'manifest.json', rows, hashes, changes


def tensor_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)], separators=(',', ':')).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def derive_checkpoint(source, destination, new_manifest_sha):
    """Only top-level manifest_sha256 may change; never rewrite original bytes."""
    source, destination = Path(source), Path(destination)
    require(not destination.exists(), 'Synthetic checkpoint destination exists')
    original_sha = sha(source)
    original = torch.load(source, map_location='cpu', weights_only=True)
    require(original.get('format_version') == 1, 'Expected the unified checkpoint format')
    derived = dict(original)
    derived['manifest_sha256'] = new_manifest_sha
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(derived, destination)
    reloaded = torch.load(destination, map_location='cpu', weights_only=True)
    require(set(reloaded) == set(original), 'Synthetic checkpoint keys changed')
    for key in original:
        if key == 'model':
            require(set(original[key]) == set(reloaded[key]) and all(torch.equal(value, reloaded[key][name])
                    for name, value in original[key].items()), 'Synthetic checkpoint changed model tensors')
        elif key != 'manifest_sha256':
            require(original[key] == reloaded[key], 'Synthetic checkpoint changed field: ' + key)
    require(sha(source) == original_sha, 'Original checkpoint bytes changed')
    pca_files = {}
    if original['config']['dino'] != 'none':
        for name in ('pca.npz', 'pca.json'):
            shutil.copyfile(source.parent / name, destination.parent / name)
            require(sha(source.parent / name) == sha(destination.parent / name), 'PCA file bytes changed')
            pca_files[name] = sha(source.parent / name)
        require(pca_files['pca.npz'] == original['pca_sha256'], 'Source checkpoint/PCA mismatch')
    proof = {'synthetic_test': True, 'source_checkpoint_sha256': original_sha, 'derived_checkpoint_sha256': sha(destination),
             'changed_fields': {'manifest_sha256': {'source': original['manifest_sha256'], 'synthetic': new_manifest_sha}},
             'model_tensor_sha256': tensor_digest(original['model']), 'model_tensors_equal': True,
             'all_other_checkpoint_fields_equal': True, 'original_checkpoint_unchanged': True,
             'pca_files_copied_unchanged': pca_files, 'output_threshold': original['output_threshold'],
             'scope': 'Synthetic-only derivative. Not an original-checkpoint real-test replay; no retraining or threshold/PCA refit.'}
    write(destination.parent / 'SYNTHETIC_CHECKPOINT_PROVENANCE.json', proof)
    return proof


B_LAUNCHER = r'''"""Run the unmodified B argparse CLI with a dedicated synthetic logger."""
import json, runpy, sys
from pathlib import Path
from srepair.eval import run_log
context = json.loads(Path(sys.argv[1]).read_text())
original_logger = run_log.log_test_run
def synthetic_logger(reason, config, extra=None, *, log_path=None):
    evidence = dict(extra or {})
    evidence.update(context['synthetic_extra'])
    return original_logger(reason, config, evidence, log_path=context['run_log'])
run_log.log_test_run = synthetic_logger
sys.argv = ['srepair.model.predict'] + context['argv']
runpy.run_module('srepair.model.predict', run_name='__main__')
'''


def execute(command, label, output):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'src')
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    (output / (label + '.stdout.log')).write_text(result.stdout)
    (output / (label + '.stderr.log')).write_text(result.stderr)
    write(output / (label + '.command.json'), {'argv': list(map(str, command)), 'exit_code': result.returncode,
                                              'synthetic_test': True, 'cwd': str(ROOT)})
    require(result.returncode == 0, f'{label} failed; see its stderr log')


def run(source_objects, source_manifest, text_checkpoint, click_checkpoint, output):
    source_objects, source_manifest, text_checkpoint, click_checkpoint, output = map(lambda p: Path(p).resolve(),
        (source_objects, source_manifest, text_checkpoint, click_checkpoint, output))
    require(not output.exists(), 'Output exists; refusing overwrite')
    checkpoints = {'text': text_checkpoint, 'click': click_checkpoint}
    source_hashes, model_hashes = {}, {}
    production_log = ROOT / 'docs/test_run_log.jsonl'
    production_log_before = sha(production_log) if production_log.exists() else None
    for protocol, checkpoint in checkpoints.items():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        cfg = state['config']; audit = load(checkpoint.parent / 'audit.json')
        require(cfg['protocol'] == protocol and cfg['backbone'] == ('small' if protocol == 'text' else 'pointnet2')
                and cfg['source'] == 'real' and cfg['dino'] == 'pca64' and cfg['seed'] == 0
                and cfg['steps'] == state['steps_completed'] == 4000 and cfg['transforms'] == ['identity'],
                'Expected seed0 real+DINO text-small/click-PointNet++ reference checkpoints')
        require(state['manifest_sha256'] == audit['manifest_sha256'] == sha(source_manifest), 'Original source manifest mismatch')
        for name, expected in audit['model_code_sha256'].items():
            require(Path(name).name == name, 'Unsafe frozen model source path')
            actual = sha(ROOT / 'src/srepair/model' / name)
            require(actual == expected, 'Frozen B source changed: ' + name)
            model_hashes[name] = actual
        for name in ('checkpoint.pt', 'audit.json', 'pca.npz', 'pca.json'):
            source_hashes[str(checkpoint.parent / name)] = sha(checkpoint.parent / name)
    output.mkdir(parents=True, exist_ok=False)
    try:
        manifest, rows, inputs, changes = prepare_data(source_objects, source_manifest, output / 'synthetic_data')
        source_hashes.update(inputs)
        objects = manifest.parent / 'objects'
        log = output / 'synthetic_test_run_log.jsonl'
        launcher = output / 'b_cli_launcher.py'; launcher.write_text(B_LAUNCHER)
        c_bundle = output / 'c_prediction_bundle'
        outcomes, derivatives = {}, {}
        for protocol, checkpoint in checkpoints.items():
            derived = output / 'synthetic_checkpoints' / protocol / 'checkpoint.pt'
            proof = derive_checkpoint(checkpoint, derived, sha(manifest)); derivatives[protocol] = proof
            pred = output / 'b_predictions' / protocol
            reason = f'SYNTHETIC ONLY: relabeled seen-val copies; {protocol} test-interface rehearsal; not final-test evidence'
            argv = ['--checkpoint', str(derived), '--output', str(pred), '--split', 'test', '--objects', str(objects),
                    '--manifest', str(manifest), '--device', 'cpu', '--test-reason', reason]
            context = output / (protocol + '_b_cli_context.json')
            write(context, {'argv': argv, 'run_log': str(log), 'synthetic_extra': {
                'synthetic_test': True, 'synthetic_source_split': 'val', 'real_test_arrays_read': False,
                'source_checkpoint_sha256': proof['source_checkpoint_sha256'],
                'derived_checkpoint_sha256': proof['derived_checkpoint_sha256'],
                'manifest_binding_modified_for_synthetic_rehearsal': True}})
            execute([sys.executable, str(launcher), str(context)], 'b_predict_' + protocol, output)
            b_audit = load(pred / 'audit.json'); b_results = load(pred / 'results.json')['identity']
            require(b_audit['test_log_entry']['extra']['synthetic_test'] is True
                    and b_results['seen']['n_objects'] == b_results['unseen']['n_objects'] == 1,
                    'B test log or seen/unseen grouping did not execute')
            exported = load(pred / 'test/identity/config.json')
            require(exported['output_threshold'] == proof['output_threshold'], 'B changed frozen output threshold')
            require(set(exported['objects']) == {r['object_id'] for r in rows}, 'B synthetic object set changed')
            for row in rows:
                oid = row['object_id']; folder = objects / oid
                scores = np.load(pred / 'test/identity' / (oid + '.npy'), allow_pickle=False)
                write_prediction(c_bundle / protocol, folder, protocol, scores)
                require(np.array_equal(read_prediction(c_bundle / protocol, folder, protocol), scores), 'B-to-C bridge changed probabilities')
            c_output = output / 'c_evaluation' / protocol
            command = [sys.executable, '-m', 'srepair.eval.evaluate', '--objects', str(objects), '--output', str(c_output),
                       '--split', 'test', '--protocol', protocol, '--test-reason', reason, '--run-log', str(log),
                       '--synthetic-test', '--prediction', 'model_rehearsal=' + str(c_bundle),
                       '--method-threshold', 'model_rehearsal=' + str(proof['output_threshold']), '--edits', '--bootstrap', '20']
            execute(command, 'c_evaluate_' + protocol, output)
            c_status = load(c_output / 'status.json'); c_groups = load(c_output / protocol / 'summary.json')
            require(c_status['complete'] is True and c_status['test_evaluated'] is False
                    and c_status['test_split_executed'] is True and c_status['synthetic_test'] is True,
                    'C did not label synthetic test execution correctly')
            for group in ('seen', 'unseen'):
                require(c_groups[group]['model_rehearsal']['n_objects'] == 1
                        and c_groups[group]['raw']['n_objects'] == 1 and c_groups[group]['smooth16']['n_objects'] == 1,
                        'C did not separate seen/unseen method results')
            edits = load(c_output / protocol / 'edit_summary.json')
            require(set(edits) == {'seen', 'unseen'} and all(len(edits[g]) == 12 for g in edits), 'C edit grouping incomplete')
            outcomes[protocol] = {'backbone': 'small' if protocol == 'text' else 'pointnet2',
                'b_cli_entrypoint': 'runpy -> unchanged srepair.model.predict.main argparse CLI',
                'frozen_output_threshold': proof['output_threshold'], 'b_seen_objects': b_results['seen']['n_objects'],
                'b_unseen_objects': b_results['unseen']['n_objects'], 'c_seen_objects': 1, 'c_unseen_objects': 1,
                'c_methods': ['raw', 'smooth16', 'model_rehearsal'], 'c_edit_cells_per_group': 12,
                'model_probabilities_preserved_through_bridge': True, 'b_predict_audit_sha256': sha(pred / 'audit.json'),
                'c_status_sha256': sha(c_output / 'status.json')}
        entries = [json.loads(line) for line in log.read_text().splitlines()]
        require(len(entries) == 4 and all(e['extra'].get('synthetic_test') is True for e in entries),
                'Expected four explicitly synthetic B/C shared-log entries')
        require(all(sha(path) == digest for path, digest in source_hashes.items()), 'Original source artifacts changed')
        require(model_hashes == {name: sha(ROOT / 'src/srepair/model' / name) for name in model_hashes}, 'Frozen B model code changed')
        production_log_after = sha(production_log) if production_log.exists() else None
        require(production_log_before == production_log_after, 'Production test-run log was modified')
        result = {'status': 'complete_synthetic_interface_rehearsal', 'created_utc': datetime.now(timezone.utc).isoformat(),
            'synthetic_test': True, 'real_test_arrays_read': False, 'training_performed': False, 'final_test_evaluated': False,
            'synthetic_objects': changes, 'synthetic_manifest_sha256': sha(manifest), 'checkpoint_derivatives': derivatives,
            'protocols': outcomes, 'shared_log_entries': len(entries), 'shared_log_sha256': sha(log),
            'source_files_sha256': source_hashes, 'frozen_model_source_sha256': model_hashes,
            'source_files_unchanged': True, 'production_test_log_unchanged': True,
            'driver_sha256': sha(__file__), 'c_evaluator_sha256': sha(ROOT / 'src/srepair/eval/evaluate.py'),
            'logger_sha256': sha(ROOT / 'src/srepair/eval/run_log.py'),
            'scope': 'Infrastructure rehearsal only. Both objects originated from seen-validation; the synthetic unseen label is artificial. '
                     'Derived checkpoint manifest bindings differ from original checkpoints. No real held-out generalization claim.'}
        write(output / 'SUMMARY.json', result)
        (output / 'README.md').write_text('# Synthetic test-interface rehearsal\n\n'
            'This is not final-test evaluation. Two seen-validation object copies were relabeled as test; one category was artificially marked unseen. '
            'Seed-0 real+DINO text/small and click/PointNet++ checkpoints were copied with only the top-level manifest binding changed. '
            'Model tensors, original config, thresholds and PCA files remain identical. Original checkpoints and B source files were not changed.\n\n'
            'The original B CLI ran through argparse/runpy in separate processes. A temporary logger wrapper adds synthetic provenance and directs '
            'entries to the dedicated shared synthetic log. C used its explicit synthetic test CLI, evaluated raw/smoothing/model predictions and '
            'reported segmentation and E5 edits separately for synthetic seen/unseen groups. Four B/C log entries completed; the production log was unchanged.\n\n'
            'The 20 bootstrap draws are an interface smoke check, not a statistical experiment. Inspect SUMMARY.json, synthetic_test_run_log.jsonl, '
            'per-command logs, synthetic checkpoint provenance and B/C outputs. Do not merge these scores into project test results.\n')
        return result
    except Exception as exc:
        write(output / 'FAILURE.json', {'synthetic_test': True, 'error_type': type(exc).__name__, 'error': str(exc),
                                        'real_test_arrays_read': False})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source-objects', 'source-manifest', 'text-checkpoint', 'click-checkpoint', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    result = run(**vars(parser.parse_args(argv)))
    print(json.dumps({'status': result['status'], 'shared_log_entries': result['shared_log_entries'],
                      'real_test_arrays_read': False, 'source_files_unchanged': True}, indent=2))


if __name__ == '__main__':
    main()
