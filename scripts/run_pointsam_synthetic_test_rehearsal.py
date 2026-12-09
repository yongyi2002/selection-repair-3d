#!/usr/bin/env python3
"""Real Point-SAM weights on marked copies of two already-inspected seen-val objects.

No training, sealed-test inputs, checkpoint editing, or threshold selection.
The old B/C rehearsal and all original assets remain untouched.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


WEIGHT_SHA = 'bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2'
OFFICIAL_COMMIT = '25f4fd9675479f3c951e830771595855ff7ed466'
SOURCE_FILES = ['src/srepair/baselines/pointsam_predict.py',
                'src/srepair/baselines/pointsam_backend.py',
                'src/srepair/baselines/pointsam_adapter.py',
                'src/srepair/eval/test_access.py', 'src/srepair/eval/evaluate.py',
                'src/srepair/eval/run_log.py', 'src/srepair/eval/predictions.py',
                'src/srepair/eval/lbs_edit.py', 'src/srepair/eval/metrics.py',
                'src/srepair/eval/stats.py']
THRESHOLDS = {'text': {'raw': .5, 'smooth16': .5, 'pointsam_mask': .5},
              'click': {'raw': .1, 'smooth16': .3, 'pointsam_mask': .7}}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def tree_hashes(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob('*')) if p.is_file()}


def prepare_dataset(old_data, source_objects, destination, selections):
    """Only the old rehearsal's declared seen-val source objects may be enriched."""
    expected = {r['object_id'] for r in selections}
    if len(expected) != 2 or len(selections) != 2:
        raise ValueError('Expected exactly the two prior synthetic rehearsal objects')
    document = json.loads((old_data / 'manifest.json').read_text())
    if document.get('synthetic_test') is not True:
        raise ValueError('Input manifest must be marked synthetic')
    rows = document['objects']
    if {r['object_id'] for r in rows} != expected or len(rows) != len(expected):
        raise ValueError('Prior synthetic manifest differs from its summary')
    prepared = []
    for selection in selections:
        oid = selection['object_id']
        if Path(oid).name != oid or oid in ('', '.', '..'):
            raise ValueError('Invalid object ID')
        source = source_objects / oid
        original = json.loads((source / 'meta.json').read_text())
        if original['split'] != 'val' or original['seen'] is not True:
            raise ValueError('Only already-selected seen-val sources are permitted')
        if sha(source / 'meta.json') != selection['source_meta_sha256']:
            raise ValueError('Source metadata changed since the original rehearsal')
        copied_meta = json.loads((old_data / 'objects' / oid / 'meta.json').read_text())
        if copied_meta['split'] != 'test' or copied_meta.get('synthetic_test') is not True:
            raise ValueError('Old synthetic metadata is not explicitly marked')
        if copied_meta['seen'] != selection['synthetic_seen']:
            raise ValueError('Synthetic group changed')
        cameras = json.loads((source / 'cameras.json').read_text())['views']
        extra = ['clicks.json', 'cameras.json', 'visibility_by_view.npy']
        extra += [f'rgb/view_{i:02d}.png' for i in range(len(cameras))]
        if len(cameras) != 8 or any(not (source / rel).is_file() for rel in extra):
            raise ValueError('Expected existing eight-view rendered assets')
        for rel in extra:
            if (old_data / 'objects' / oid / rel).exists():
                raise ValueError('An added asset would overwrite prior evidence')
        prepared.append((oid, source, extra))
    shutil.copytree(old_data, destination)
    hashes = {}
    for oid, source, extra in prepared:
        for rel in extra:
            target = destination / 'objects' / oid / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / rel, target)
            digest = sha(source / rel)
            if sha(target) != digest:
                raise ValueError('Copied asset byte mismatch')
            hashes[f'{oid}/{rel}'] = {'source': str(source / rel), 'sha256': digest}
    return hashes


def run_cli(repo, env, out, name, arguments):
    command = [sys.executable, *arguments]
    write(out / f'{name}.command.json', {'argv': command, 'cwd': str(repo),
                                       'PYTHONPATH': env['PYTHONPATH']})
    start = time.perf_counter()
    with (out / f'{name}.stdout.log').open('x') as log:
        process = subprocess.run(command, cwd=repo, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, check=False)
    result = {'returncode': process.returncode, 'wall_seconds': time.perf_counter() - start}
    write(out / f'{name}.execution.json', result)
    if process.returncode:
        raise RuntimeError(f'{name} failed; inspect its saved stdout log')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--prior-rehearsal', type=Path, required=True)
    parser.add_argument('--source-objects', type=Path, required=True)
    parser.add_argument('--pointsam-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    repo, prior, out = args.repo.resolve(), args.prior_rehearsal.resolve(), args.output.resolve()
    source_objects, pointsam = args.source_objects.resolve(), args.pointsam_root.resolve()
    if out.exists():
        raise FileExistsError('Never overwrite a rehearsal output')
    old = json.loads((prior / 'SUMMARY.json').read_text())
    if not old['synthetic_test'] or old['real_test_arrays_read']:
        raise ValueError('Prior rehearsal does not establish a synthetic-only source')
    previous_hashes = tree_hashes(prior)
    source_hashes = {p: sha(repo / p) for p in SOURCE_FILES}
    frozen_model = tree_hashes(repo / 'src/srepair/model')
    production_log = repo / 'docs/test_run_log.jsonl'
    production_hash = sha(production_log) if production_log.exists() else None
    checkpoint = pointsam / 'model.safetensors'
    if sha(checkpoint) != WEIGHT_SHA:
        raise ValueError('Official weights differ from the frozen baseline')
    official_source = pointsam / 'Point-SAM'
    commit = subprocess.check_output(['git', '-C', str(official_source), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != OFFICIAL_COMMIT:
        raise ValueError('Official source differs from the frozen baseline')
    out.mkdir(parents=True)
    data = out / 'synthetic_data'
    additions = prepare_dataset(prior / 'synthetic_data', source_objects, data, old['synthetic_objects'])
    manifest = data / 'manifest.json'
    if sha(manifest) != old['synthetic_manifest_sha256']:
        raise ValueError('Manifest changed rather than being relocated byte-for-byte')
    local_log = out / 'synthetic_test_run_log.jsonl'
    provenance = {
        'synthetic_test': True, 'real_test_arrays_read': False, 'training_performed': False,
        'source_objects': old['synthetic_objects'], 'added_assets': additions,
        'previous_rehearsal_summary_sha256': sha(prior / 'SUMMARY.json'),
        'manifest_binding': {'original_path': str(prior / 'synthetic_data/manifest.json'),
                             'new_path': str(manifest), 'sha256': sha(manifest),
                             'bytes_unchanged': True, 'new_checkpoint_binding_required': False},
        'checkpoint': {'path': str(checkpoint), 'sha256': WEIGHT_SHA,
                       'bytes': checkpoint.stat().st_size, 'copied': False, 'modified': False},
        'official_source_commit': commit, 'execution_source_sha256': source_hashes,
        'driver_sha256': sha(Path(__file__)), 'thresholds': THRESHOLDS,
        'original_rehearsal_tree_sha256': previous_hashes,
        'environment': {'python': sys.version, 'executable': sys.executable},
        'scope': 'Infrastructure rehearsal on copied seen-val objects. Synthetic unseen is artificial; no final-test evidence.'}
    write(out / 'PROVENANCE.json', provenance)
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(repo / 'src'), str(pointsam / 'deps')])
    env['HF_HUB_OFFLINE'] = '1'; env['TRANSFORMERS_OFFLINE'] = '1'
    execution = {}
    common = ['--split', 'test', '--synthetic-test', '--run-log', str(local_log),
              '--test-reason', 'SYNTHETIC real-backend rehearsal: copied seen-val objects only; not final-test evidence']
    execution['pointsam'] = run_cli(repo, env, out, 'pointsam', [
        '-m', 'srepair.baselines.pointsam_predict', '--data', str(data / 'objects'),
        '--manifest', str(manifest), '--out', str(out / 'pointsam'), '--source', str(official_source),
        '--checkpoint', str(checkpoint), '--portable', '--device', 'cpu', '--threads', '4',
        '--num-groups', '512', '--group-size', '64', '--top-k', '4', '--limit', '0', *common])
    backend = json.loads((out / 'pointsam/config.json').read_text())
    inference = json.loads((out / 'pointsam/summary.json').read_text())
    assert backend['parameters'] == 311042348 and backend['checkpoint_sha256'] == WEIGHT_SHA
    assert backend['portable_ops'] and backend['threads'] == 4
    assert inference['completed_objects'] == 2 and inference['complete_registered_test_split']
    assert inference['synthetic_test'] and not inference['real_test_inputs_read'] and not inference['GT_read']
    protocol_rows = {}
    for protocol, thresholds in THRESHOLDS.items():
        output = out / 'c_evaluation' / protocol
        arguments = ['-m', 'srepair.eval.evaluate', '--objects', str(data / 'objects'),
                     '--output', str(output), '--protocol', protocol, '--bootstrap', '20', '--edits',
                     '--prediction', f'pointsam_mask={out / "pointsam/predictions/mask"}', *common]
        for method, threshold in thresholds.items():
            arguments.extend(['--method-threshold', f'{method}={threshold}'])
        execution[f'c_{protocol}'] = run_cli(repo, env, out, f'c_{protocol}', arguments)
        status = json.loads((output / 'status.json').read_text())
        summary = json.loads((output / protocol / 'summary.json').read_text())
        edit_summary = json.loads((output / protocol / 'edit_summary.json').read_text())
        assert status['complete'] and status['synthetic_test'] and not status['test_evaluated']
        assert set(summary) == {'seen', 'unseen'}
        for group in ('seen', 'unseen'):
            assert summary[group]['pointsam_mask']['n_objects'] == 1
            assert len(edit_summary[group]) == 12
        protocol_rows[protocol] = {'seen_objects': 1, 'unseen_objects': 1,
                                   'methods': ['raw', 'smooth16', 'pointsam_mask'],
                                   'edit_cells_per_group': 12, 'thresholds': thresholds}
    logs = [json.loads(line) for line in local_log.read_text().splitlines()]
    assert len(logs) == 3 and all(r['extra']['synthetic_test'] is True for r in logs)
    assert tree_hashes(prior) == previous_hashes
    assert tree_hashes(repo / 'src/srepair/model') == frozen_model
    assert {p: sha(repo / p) for p in SOURCE_FILES} == source_hashes
    assert (sha(production_log) if production_log.exists() else None) == production_hash
    assert sha(checkpoint) == WEIGHT_SHA
    for record in additions.values():
        assert sha(record['source']) == record['sha256']
    # Verify the serialized source arrays/metadata already audited by the B/C rehearsal.
    for path, digest in old['source_files_sha256'].items():
        assert sha(path) == digest
    result = {'status': 'complete_real_backend_synthetic_rehearsal',
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'synthetic_test': True, 'real_test_arrays_read': False, 'final_test_evaluated': False,
              'training_performed': False, 'official_checkpoint_strictly_loaded': True,
              'backend_parameters': backend['parameters'], 'checkpoint_sha256': WEIGHT_SHA,
              'manifest_sha256': sha(manifest), 'protocols': protocol_rows,
              'inference': inference, 'execution': execution,
              'shared_log_entries': len(logs), 'shared_log_sha256': sha(local_log),
              'prior_rehearsal_unchanged': True, 'original_model_source_unchanged': True,
              'original_assets_unchanged': True, 'production_log_unchanged': True,
              'provenance_sha256': sha(out / 'PROVENANCE.json'),
              'scope': provenance['scope']}
    write(out / 'SUMMARY.json', result)
    with (out / 'REPORT.md').open('x') as f:
        f.write('# Point-SAM actual-backend synthetic test rehearsal\n\n'
                'The official 311,042,348-parameter Point-SAM checkpoint was strictly loaded and run on two '
                'marked copies of previously inspected seen-validation objects. The new explicit test CLI '
                'completed both the synthetic seen and synthetic unseen groups, using the original RGB, '
                'camera, visibility and click assets. No sealed-test object arrays were opened.\n\n'
                'C then evaluated both protocols with frozen per-method thresholds and all stretch/bend × '
                'soft/hard edit cells. Each protocol contains both groups and all three methods '
                '(raw, smooth16, Point-SAM text-mask adaptation / click output). Three isolated shared-log '
                'entries are explicitly synthetic. No training, threshold search, or PCA fitting occurred.\n\n'
                f'Point-SAM wall time including CLI startup: {execution["pointsam"]["wall_seconds"]:.3f} seconds. '
                f'Model-reported inference time: {inference["seconds"]:.3f} seconds. '
                f'Text targets: {inference["text_targets"]}; click targets: {inference["click_targets"]}.\n\n'
                'The original B/C rehearsal, frozen model source, source assets, production test log and '
                'official weights remain unchanged. The 1.244 GB checkpoint is referenced by path/hash, '
                'not duplicated. The synthetic manifest was relocated byte-for-byte and verified by the '
                'new Point-SAM manifest gate. Commands, stdout, source hashes and input-copy hashes are retained.\n\n'
                '**Scope:** This verifies the infrastructure and real backend, not generalization. Both '
                'source objects are seen-validation objects; the unseen label is artificial. The 20-resample '
                'evaluation is a smoke check and its values must not enter a production results table. '
                'CPU-portable operations are not claimed numerically identical to the official CUDA backend; '
                'pretraining object overlap remains unresolved.\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
