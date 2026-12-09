"""Audit, import and independently replay the 18 frozen B E6 reference runs.

Only the 55 seen validation objects are admitted. B's model code, thresholds,
PCA and weights are unchanged; this is inference verification, not retraining.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
import torch

from srepair.model import experiment
from srepair.model.predict import predict
from .import_b import import_predictions
from .predictions import file_sha256


PCA_SHA = '4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913'
ARMS = {'dino': ('E2', 'b_dino', 'real', 'pca64'),
        'no_dino': ('E2', 'a_no_dino', 'real', 'none'),
        'sim': ('E3', 'sim', 'sim', 'none')}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare_arrays(original, replay, threshold):
    require(original.dtype == replay.dtype == np.float32, 'Prediction dtype mismatch')
    require(original.shape == replay.shape and original.ndim == 2, 'Prediction shape mismatch')
    require(np.isfinite(original).all() and np.isfinite(replay).all(), 'Nonfinite probability')
    delta = replay.astype(np.float64) - original.astype(np.float64)
    return {'shape': list(original.shape), 'values': original.size,
            'max_absolute_error': float(np.abs(delta).max()),
            'sum_absolute_error': float(np.abs(delta).sum()),
            'sum_squared_error': float(np.square(delta).sum()),
            'mean_absolute_error': float(np.abs(delta).mean()),
            'rmse': float(np.sqrt(np.square(delta).mean())),
            'unequal_values': int(np.count_nonzero(delta)),
            'array_equal': bool(np.array_equal(original, replay)),
            'allclose_atol_1e-6_rtol_1e-5': bool(np.allclose(original, replay, atol=1e-6, rtol=1e-5)),
            'frozen_threshold_mask_differences': int(np.count_nonzero((original >= threshold) != (replay >= threshold))),
            'fixed_0_5_mask_differences': int(np.count_nonzero((original >= .5) != (replay >= .5)))}


def run(source, objects, manifest, imports, output, previous_main):
    source, objects, manifest, imports, output, previous_main = map(
        lambda p: Path(p).resolve(), (source, objects, manifest, imports, output, previous_main))
    require(not output.exists() and not imports.exists(), 'Outputs already exist; refusing overwrite')
    rows = read(manifest)['objects']
    admitted = {r['object_id']: r for r in rows if r['split'] == 'val' and r['seen'] is True}
    train = {r['object_id']: r for r in rows if r['split'] == 'train' and r['seen'] is True}
    require(len(admitted) == 55 and len(train) == 290, 'Unexpected development split')
    jobs = []
    for arm, (suite, name, training_source, dino) in ARMS.items():
        for protocol in ('text', 'click'):
            for seed in range(3):
                folder = source / suite / protocol / name / f'seed{seed}'
                cfg = read(folder / 'config.json')
                require(cfg['source'] == training_source and cfg['dino'] == dino
                        and cfg['protocol'] == protocol and cfg['seed'] == seed
                        and cfg['backbone'] == 'small' and cfg['steps'] == 4000
                        and cfg['transforms'] == ['identity'], 'Unexpected reference configuration')
                jobs.append((arm, protocol, seed, folder))
    require({p.parent for p in source.rglob('checkpoint.pt')} == {j[3] for j in jobs},
            'Unexpected or missing checkpoint run')
    require(len(list(source.glob('**/val/identity/*.npy'))) == 990, 'Expected 990 original prediction arrays')
    pcas = list(source.rglob('pca.npz'))
    require(len(pcas) == 6 and all(file_sha256(p) == PCA_SHA for p in pcas), 'PCA artifact mismatch')

    output.mkdir(parents=True, exist_ok=False)
    preflight = {'created_utc': datetime.now(timezone.utc).isoformat(),
                 'test_arrays_read': False, 'training_performed': False,
                 'source': str(source), 'objects': str(objects), 'manifest_sha256': file_sha256(manifest),
                 'val_ids': sorted(admitted), 'runs': 18, 'predictions': 990,
                 'pca_sha256': PCA_SHA,
                 'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                                 'torch': torch.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__,
                                 'device': 'cpu'},
                 'scope': 'Checkpoint-bound artifacts and independent validation inference; no independent training reproduction.'}
    write(output / 'preflight.json', preflight)
    hashes, code_hashes, provenance_rows = {}, {}, []
    model_root = Path(experiment.__file__).parent
    for arm, protocol, seed, folder in jobs:
        audit = read(folder / 'audit.json')
        require(audit['test_arrays_read'] is False and audit['commit'] == '79dfa29c3fe0a70264bc7b2e05655af07e53d8be',
                'Unexpected declared B provenance')
        require(audit['manifest_sha256'] == preflight['manifest_sha256'], 'Manifest mismatch')
        for name, expected in audit['model_code_sha256'].items():
            require(Path(name).name == name, 'Unsafe model source name')
            actual = code_hashes.setdefault(name, file_sha256(model_root / name))
            require(actual == expected, 'Frozen B model source mismatch: ' + name)
        for split, allowed in [('train', train), ('val', admitted)]:
            require(set(audit[split + '_ids']) == set(allowed), 'Audit split IDs mismatch')
            for name, expected in audit[split + '_files_sha256'].items():
                if name == '../status.json':
                    path = objects.parent / 'status.json'
                else:
                    parts = Path(name).parts
                    require(len(parts) == 2 and parts[0] in allowed and parts[1] not in ('.', '..'),
                            'Unsafe or non-development input path')
                    path = objects / name
                actual = hashes.get(name)
                if actual is None:
                    actual = hashes[name] = file_sha256(path)
                require(actual == expected, 'Input hash mismatch: ' + name)
        provenance_rows.append({'arm': arm, 'protocol': protocol, 'seed': seed,
                                'declared_torch': audit.get('torch_version'), 'declared_numpy': audit.get('numpy_version'),
                                'declared_commit': audit['commit'], 'audit_sha256': file_sha256(folder / 'audit.json')})
    write(output / 'input_hashes.json', hashes)
    write(output / 'model_code_hashes.json', code_hashes)
    write(output / 'source_environment.json', provenance_rows)

    imported = []
    for arm, protocol, seed, folder in jobs:
        destination = imports / arm / f'seed{seed}' / f'repair_{arm}'
        meta = import_predictions(folder / 'val' / 'identity', objects, manifest, destination)
        imported.append({'arm': arm, 'protocol': protocol, 'seed': seed, 'metadata': meta})
        print(json.dumps({'stage': 'imported', 'arm': arm, 'protocol': protocol, 'seed': seed,
                          'threshold': meta['output_threshold']}), flush=True)
    write(output / 'import_audit.json', imported)
    print(json.dumps({'stage': 'all_imports_complete', 'path': str(imports)}), flush=True)

    summaries, all_arrays = [], []
    for arm, protocol, seed, folder in jobs:
        start = time.monotonic()
        replay = output / 'runs' / arm / protocol / f'seed{seed}'
        replay.parent.mkdir(parents=True, exist_ok=True)
        predict(folder / 'checkpoint.pt', replay, split='val', objects=objects, manifest=manifest, device='cpu')
        original_dir, replay_dir = folder / 'val' / 'identity', replay / 'val' / 'identity'
        original_cfg, replay_cfg = read(original_dir / 'config.json'), read(replay_dir / 'config.json')
        threshold = original_cfg['output_threshold']
        require(replay_cfg['output_threshold'] == threshold, 'Replay changed frozen threshold')
        require(set(original_cfg['objects']) == set(replay_cfg['objects']) == set(admitted), 'Replay object set mismatch')
        array_rows, original_records = [], []
        previous_equal = []
        target_key = 'set_targets' if protocol == 'text' else 'instance_targets'
        target_file = 'gt_mask_set.npy' if protocol == 'text' else 'gt_mask_instance.npy'
        for oid in sorted(admitted):
            require(original_cfg['objects'][oid]['targets'] == replay_cfg['objects'][oid]['targets']
                    == read(objects / oid / 'meta.json')[target_key], 'Replay target ordering mismatch')
            original, prediction = np.load(original_dir / f'{oid}.npy', allow_pickle=False), np.load(replay_dir / f'{oid}.npy', allow_pickle=False)
            detail = {'arm': arm, 'protocol': protocol, 'seed': seed, 'object_id': oid,
                      **compare_arrays(original, prediction, threshold),
                      'original_sha256': file_sha256(original_dir / f'{oid}.npy'),
                      'replay_sha256': file_sha256(replay_dir / f'{oid}.npy')}
            detail['file_hash_equal'] = detail['original_sha256'] == detail['replay_sha256']
            if arm == 'dino':
                old = previous_main / 'E2' / protocol / 'b_dino' / f'seed{seed}' / 'val' / 'identity' / f'{oid}.npy'
                detail['previous_main_sha256'] = file_sha256(old)
                detail['previous_main_equal'] = detail['previous_main_sha256'] == detail['original_sha256']
                require(detail['previous_main_equal'], 'New DINO reference differs from earlier main handoff')
                previous_equal.append(detail['previous_main_equal'])
            array_rows.append(detail)
            target = np.load(objects / oid / target_file, allow_pickle=False)
            for i, y in enumerate(target):
                original_records.append({'object_id': oid, 'category': admitted[oid]['category'], 'seen': True,
                                         'target_index': i, **experiment.binary_metrics(original[i] >= threshold, y)})
        original_metrics = read(original_dir / 'metrics.json')
        replay_metrics = read(replay_dir / 'metrics.json')
        recomputed = experiment.summarize(original_records)
        reported = original_metrics['all']['category_macro']
        require(recomputed['category_macro'] == reported, 'Original reported macro metrics fail recomputation')
        original_by_target = {(r['object_id'], r['target_index']): r for r in original_metrics['targets']}
        require(len(original_by_target) == len(original_records), 'Original target metric count mismatch')
        for r in original_records:
            require(all(r[k] == original_by_target[(r['object_id'], r['target_index'])][k]
                        for k in experiment.METRICS), 'Original per-target metrics mismatch')
        total = sum(r['values'] for r in array_rows)
        summary = {'arm': arm, 'protocol': protocol, 'seed': seed, 'output_threshold': threshold,
                   'objects': 55, 'targets': len(original_records), 'values': total,
                   'seconds': time.monotonic() - start,
                   'max_absolute_error': max(r['max_absolute_error'] for r in array_rows),
                   'mean_absolute_error': sum(r['sum_absolute_error'] for r in array_rows) / total,
                   'rmse': (sum(r['sum_squared_error'] for r in array_rows) / total) ** .5,
                   'exact_equal_arrays': sum(r['array_equal'] for r in array_rows),
                   'file_hash_equal_arrays': sum(r['file_hash_equal'] for r in array_rows),
                   'frozen_threshold_mask_differences': sum(r['frozen_threshold_mask_differences'] for r in array_rows),
                   'fixed_0_5_mask_differences': sum(r['fixed_0_5_mask_differences'] for r in array_rows),
                   'original_reported_metrics_exactly_recomputed': True,
                   'original_category_macro': reported,
                   'replay_category_macro': replay_metrics['all']['category_macro'],
                   'metric_delta': {k: replay_metrics['all']['category_macro'][k] - reported[k] for k in experiment.METRICS},
                   'previous_main_equal_arrays': sum(previous_equal) if arm == 'dino' else None}
        write(replay / 'comparison.json', {'summary': summary, 'arrays': array_rows})
        summaries.append(summary)
        all_arrays.extend(array_rows)
        write(output / 'run_summary.json', summaries)
        print(json.dumps({'stage': 'replayed', **summary}), flush=True)
    write(output / 'array_comparisons.json', all_arrays)
    final = {**preflight, 'completed_utc': datetime.now(timezone.utc).isoformat(), 'status': 'complete',
             'verified_unique_input_files': len(hashes), 'verified_model_source_files': len(code_hashes),
             'strict_imported_runs': len(imported), 'replayed_runs': len(summaries),
             'replayed_arrays': len(all_arrays), 'all_original_metrics_exactly_recomputed': True,
             'previous_main_dino_arrays_identical': sum(r.get('previous_main_equal', False) for r in all_arrays),
             'exact_equal_arrays': sum(r['array_equal'] for r in all_arrays),
             'max_absolute_error': max(r['max_absolute_error'] for r in all_arrays),
             'frozen_threshold_mask_differences': sum(r['frozen_threshold_mask_differences'] for r in all_arrays),
             'fixed_0_5_mask_differences': sum(r['fixed_0_5_mask_differences'] for r in all_arrays),
             'max_absolute_macro_metric_delta': max(abs(v) for s in summaries for v in s['metric_delta'].values()),
             'training_execution_independently_reproduced': False,
             'validation_inference_independently_reproduced': True}
    write(output / 'audit.json', final)
    lines = ['# B E6 reference handoff: independent validation replay', '',
             'All 18 supplied small-network checkpoints were strictly loaded and replayed on the same 55 seen-val objects. No model training, PCA fitting, threshold retuning or final-test semantic access was performed.', '',
             f"Archive: `{read(source / 'archive_verification.json')['archive_sha256']}`.",
             f'All six PCA artifacts have SHA-256 `{PCA_SHA}`. B model sources match the declared frozen commit `79dfa29` by individual file hashes.', '',
             f"Verified {len(hashes)} unique development input files. Imported and replayed 990 arrays. All 330 DINO arrays are byte-identical to the previous main handoff.", '',
             f"Replay environment: Python {platform.python_version()}, PyTorch {torch.__version__}, NumPy {np.__version__}, SciPy {scipy.__version__}; CPU. B audits declare PyTorch 2.5.1 and NumPy 1.26.4. Model weights, PCA arrays and feature scale were retained exactly.", '',
             f"Maximum absolute probability difference: {final['max_absolute_error']:.12g}; exactly equal arrays: {final['exact_equal_arrays']}/990; frozen-threshold point classifications changed: {final['frozen_threshold_mask_differences']}; fixed-0.5 classifications changed: {final['fixed_0_5_mask_differences']}. This records cross-environment numerical differences rather than assuming byte-identical inference.", '',
             '| Arm | Protocol | Seed | Frozen threshold | Original IoU | Replay IoU | Max probability error | Changed classifications |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for s in summaries:
        lines.append(f"| {s['arm']} | {s['protocol']} | {s['seed']} | {s['output_threshold']} | {s['original_category_macro']['iou']:.9f} | {s['replay_category_macro']['iou']:.9f} | {s['max_absolute_error']:.3g} | {s['frozen_threshold_mask_differences']} |")
    lines += ['', 'All original per-target IoU/precision/recall and category-macro metrics recompute exactly. Imported bundles preserve the original probabilities and frozen thresholds; replay probabilities are separate audit artifacts.', '',
              'This verifies checkpoint-bound artifact consistency and independent validation inference, not independent reproduction of training execution. Validation scores remain development estimates because the same validation split selected thresholds. No claim of final-test generalization is made.', '',
              'Detailed artifacts: `audit.json`, `array_comparisons.json`, `run_summary.json`, `input_hashes.json`, `model_code_hashes.json`, `source_environment.json`, `import_audit.json`, and each `runs/.../comparison.json`.']
    (output / 'AUDIT.md').write_text('\n'.join(lines) + '\n')
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'objects', 'manifest', 'imports', 'output', 'previous-main'):
        parser.add_argument('--' + name, required=True, type=Path)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))


if __name__ == '__main__':
    main()
