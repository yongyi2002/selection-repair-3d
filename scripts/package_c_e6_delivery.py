#!/usr/bin/env python3
"""Package only the 18 strictly audited E6 PointNet++ runs, entirely locally.

Example:
  python scripts/package_c_e6_delivery.py \
    --summary outputs/c_e6_review_20261125/summary.json \
    --output outputs/c_e6_pointnet2_delivery_20261125.zip

Requires NumPy through the existing inventory checker. No model loading,
training, AWS calls, original-data copying, or B checkpoint copying occurs.
The ZIP and its .sha256 sidecar must not already exist.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_c_e6_runs as inventory

load, sha, require = inventory.load, inventory.sha, inventory.require


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode('utf-8')


def collect_run(row, source_summary_sha):
    """Explicit allowlist; never recursively archive the source run directory."""
    protocol, arm, seed = row['protocol'], row['arm'], row['seed']
    require(row['run_id'] == f'{protocol}__{arm}__pointnet2__seed{seed}'
            and row['run_id'] in inventory.EXPECTED, 'Unexpected registered run identity')
    folder = Path(row['folder']).resolve()
    prefix = f'E6_pointnet2/{protocol}/{arm}/seed{seed}'
    required = ['checkpoint.pt', 'config.json', 'audit.json', 'results.json',
                'val/identity/config.json', 'val/identity/metrics.json']
    if arm == 'b_dino':
        required += ['pca.npz', 'pca.json']
    required += ['val/identity/' + oid + '.npy' for oid in sorted(row['prediction_sha256'])]
    files = {}
    for relative in required:
        path = folder / relative
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(folder),
                'Required product missing or is a link/outside its run: ' + relative)
        files[prefix + '/' + relative] = path
    cfg, audit = load(folder/'config.json'), load(folder/'audit.json')
    meta = {'format_version': 1, 'run_id': row['run_id'], 'protocol': protocol, 'arm': arm, 'seed': seed,
            'backbone': 'pointnet2', 'updates': 4000, 'parameters': row['parameters'],
            'output_threshold': row['output_threshold'], 'category_macro': row['category_macro'],
            'probability_arrays': 55, 'target_rows': row['targets'], 'evaluation_split': 'seen validation',
            'evaluation_transform': 'identity', 'evaluation_source': 'real',
            'row_order': 'meta.json/' + ('set_targets' if protocol == 'text' else 'instance_targets'),
            'point_order': 'points.npy; unchanged original 2048-point ordering',
            'source_summary_sha256': source_summary_sha,
            'checkpoint_sha256': row['checkpoint_sha256'], 'completion_evidence': row['completion_evidence'],
            'manifest_sha256': audit['manifest_sha256'], 'train_ids_sha256': audit['train_ids_sha256'],
            'sample_schedule_sha256': audit['sample_schedule_sha256'],
            'model_code_sha256': audit['model_code_sha256'],
            'pca_sha256': sha(folder/'pca.npz') if arm == 'b_dino' else None,
            'dino_feature_scale': audit['pca']['feature_scale'] if arm == 'b_dino' else None,
            'device': cfg.get('device'), 'torch_version': audit.get('torch_version'), 'numpy_version': audit.get('numpy_version'),
            'elapsed_seconds': row['elapsed_seconds'], 'process_wall_seconds': row.get('process_wall_seconds'),
            'source_input_verification': row['input_verification'],
            'source_b_reference_comparison': row['b_reference_comparison'],
            'packager_loaded_checkpoint': False, 'packager_performed_inference': False,
            'test_arrays_read': False, 'data_included': False,
            'note': 'Original configs retain training-host paths as provenance; point the project loader at your existing matching dataset. This package is development evidence, not final-test evaluation.'}
    return files, {prefix + '/delivery_metadata.json': json_bytes(meta)}


def prepare(summary_path):
    summary_path = Path(summary_path).resolve()
    summary = load(summary_path)
    require(summary.get('study_complete') is True and summary.get('expected_full_runs') == 18
            and summary.get('completed_full_runs') == 18 and summary.get('test_arrays_read') is False,
            'Packaging requires a complete, development-only 18/18 audited summary')
    original = summary.get('runs', [])
    require(len(original) == 18 and {r['run_id'] for r in original} == set(inventory.EXPECTED),
            'Summary must contain all 18 distinct registered runs')
    for row in original:
        require(row.get('status') == 'complete_artifacts' and row.get('prediction_arrays') == 55
                and row.get('updates') == 4000 and row.get('reported_metric_aggregation_verified') is True
                and row.get('input_verification', {}).get('checked_actual_files') is True
                and row['input_verification'].get('point_order_checked_against_source') is True
                and row.get('b_reference_comparison', {}).get('audit_fields_match') is True,
                'Run is not fully audited: ' + row['run_id'])
    # Recheck E6 products only. Do not open B checkpoints or original data here.
    fresh = inventory.summarize(summary['roots'])
    require(fresh['study_complete'] and fresh['completed_full_runs'] == 18, 'Actual E6 products are incomplete or conflicting')
    require({p['sha256'] for p in summary['plans']} == {p['sha256'] for p in fresh['plans']}, 'Registered plans changed after audit')
    current = {r['run_id']: r for r in fresh['runs']}
    files, generated, registry = {}, {}, []
    summary_sha = sha(summary_path)
    for row in sorted(original, key=lambda r: (r['protocol'], r['arm'], r['seed'])):
        checked = current[row['run_id']]
        for field in ('artifact_identity', 'completion_evidence', 'prediction_sha256', 'category_macro',
                      'output_threshold', 'parameters', 'updates', 'checkpoint_sha256'):
            require(row.get(field) == checked.get(field), 'Product differs from strict summary: ' + row['run_id'] + '/' + field)
        # Input/B verification belongs to the supplied strict audit; refreshed
        # product location and timing can differ after a portable extraction.
        packaged = {**row, 'folder': checked['folder'], 'process_wall_seconds': checked['process_wall_seconds']}
        run_files, run_generated = collect_run(packaged, summary_sha)
        require(not (set(files) & set(run_files) or set(generated) & set(run_generated)), 'Duplicate archive entry')
        files.update(run_files); generated.update(run_generated)
        registry.append({'run_id': row['run_id'], 'archive_directory': f"E6_pointnet2/{row['protocol']}/{row['arm']}/seed{row['seed']}",
                         'checkpoint_sha256': row['checkpoint_sha256'], 'output_threshold': row['output_threshold'],
                         'parameters': row['parameters'], 'updates': 4000})
    delivery = {'format_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'source_summary_sha256': summary_sha, 'registered_full_runs': 18,
                'prediction_arrays': 990, 'pca_files': 6, 'backbone': 'pointnet2', 'runs': registry,
                'test_arrays_read': False, 'original_data_included': False, 'b_weights_included': False,
                'timing_benchmarks_included': False, 'checkpoint_loading_or_inference_performed': False,
                'artifact_products_rehashed_against_summary': True,
                'original_input_files_rechecked_by_packager': False,
                'original_input_files_verified_in_source_summary': True}
    generated['DELIVERY.json'] = json_bytes(delivery)
    generated['README.md'] = (
        '# E6 PointNet++ delivery\n\n'
        'This ZIP contains all 18 registered 4,000-update PointNet++ development runs: '
        'text/click × real DINO/real no-DINO/simulated no-DINO × seeds 0, 1 and 2. '
        'The 100-step benchmarks, original datasets and B small-network weights are excluded.\n\n'
        'Run layout: `E6_pointnet2/{protocol}/{arm}/seed{n}/`. Arm names are `b_dino` '
        '(real prompts + DINO), `a_no_dino` (real prompts, no DINO), and `sim` '
        '(simulated prompts, no DINO). Every export evaluates real, seen-validation prompts.\n\n'
        'Each run includes checkpoint.pt, original config/audit/results, 55 val/identity '
        'probability arrays, their config/metrics, and delivery_metadata.json. The six DINO '
        'runs additionally include the original PCA and its audit. Do not replace the saved '
        'per-run output_threshold with 0.5. Prediction rows follow the recorded target order; '
        'columns follow the original 2048 points. Original dataset points/GT are not included.\n\n'
        'Checkpoint loading requires the project model implementation whose source hashes '
        'are recorded in audit.json. Original configs retain their training-host paths for '
        'provenance; use your local copy of the dataset matching manifest_sha256. The ZIP '
        'does not claim to be a standalone inference environment.\n\n'
        'MANIFEST.json lists the SHA256 and byte size of every other ZIP member, including '
        'this README and generated metadata. It intentionally excludes itself. The external '
        '*.zip.sha256 sidecar identifies the complete ZIP. All member bytes are checked again '
        'after compression. Existing output files are never overwritten.\n\n'
        'These are development results on repeatedly inspected validation objects, not '
        'final-test generalization. Packaging verifies artifacts; it does not load checkpoints, '
        'retrain models or independently repeat inference.\n'
    ).encode('utf-8')
    return files, generated, delivery


def write_archive(output, files, generated, delivery):
    """Write privately, verify every member, then publish without replacement."""
    output = Path(output).resolve()
    sidecar = Path(str(output) + '.sha256')
    require(output.suffix.lower() == '.zip', 'Output must end in .zip')
    require(not output.exists() and not sidecar.exists(), 'Refusing to overwrite existing ZIP or SHA sidecar')
    require('MANIFEST.json' not in files and 'MANIFEST.json' not in generated
            and not set(files) & set(generated), 'Duplicate or reserved archive member')
    entries = {name: {'sha256': sha(path), 'bytes': Path(path).stat().st_size} for name, path in files.items()}
    entries.update({name: {'sha256': hashlib.sha256(value).hexdigest(), 'bytes': len(value)} for name, value in generated.items()})
    for name in entries:
        require(not name.startswith('/') and '..' not in Path(name).parts and '\\' not in name, 'Unsafe ZIP member path')
    manifest = {'format_version': 1, 'algorithm': 'sha256', 'files': dict(sorted(entries.items())),
                'manifest_self_excluded': True, 'source_summary_sha256': delivery['source_summary_sha256']}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix='.e6_delivery_', suffix='.zip', dir=output.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        # Deterministic source tar files use mtime=0. Clamp only the ZIP header
        # to its supported date range; never modify source-file timestamps.
        with zipfile.ZipFile(temporary_path, 'w', compression=zipfile.ZIP_DEFLATED,
                             compresslevel=6, allowZip64=True, strict_timestamps=False) as archive:
            for name in sorted(entries):
                if name in files:
                    archive.write(files[name], arcname=name)
                else:
                    archive.writestr(name, generated[name])
            archive.writestr('MANIFEST.json', json_bytes(manifest))
        with zipfile.ZipFile(temporary_path) as archive:
            expected = set(entries) | {'MANIFEST.json'}
            require(len(archive.infolist()) == len(expected) and set(archive.namelist()) == expected, 'ZIP member inventory mismatch')
            require(archive.testzip() is None, 'ZIP CRC verification failed')
            require(json.loads(archive.read('MANIFEST.json')) == manifest, 'ZIP manifest changed')
            for name, meta in entries.items():
                digest, count = hashlib.sha256(), 0
                with archive.open(name) as stream:
                    for chunk in iter(lambda: stream.read(1024*1024), b''):
                        digest.update(chunk); count += len(chunk)
                require(count == meta['bytes'] and digest.hexdigest() == meta['sha256'], 'Archived bytes changed: ' + name)
        digest = sha(temporary_path)
        os.link(temporary_path, output)  # Atomic, same-filesystem, no overwrite.
        with sidecar.open('x') as stream:
            stream.write(digest + '  ' + output.name + '\n')
    finally:
        temporary_path.unlink(missing_ok=True)
    return {'zip': str(output), 'sha256_sidecar': str(sidecar), 'zip_sha256': digest,
            'zip_bytes': output.stat().st_size, 'archive_members': len(entries)+1,
            'full_runs': delivery['registered_full_runs'], 'prediction_arrays': delivery['prediction_arrays']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=Path('outputs/c_e6_review_20261125/summary.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    require(not args.output.exists() and not Path(str(args.output)+'.sha256').exists(), 'Refusing to overwrite existing ZIP or SHA sidecar')
    files, generated, delivery = prepare(args.summary)
    print(json.dumps(write_archive(args.output, files, generated, delivery)))


if __name__ == '__main__':
    main()
