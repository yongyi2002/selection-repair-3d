#!/usr/bin/env python3
"""Relocate the audited E6 inventory to an extracted public model package.

Example (run from the project containing the frozen model implementation):
  python scripts/build_c_e6_replay_inventory.py \
    --model-root /path/to/models/E6_pointnet2 \
    --summary-template /path/to/report/audit/strict_e6_summary.json \
    --output /path/to/new/local_replay_inventory.json

The template is deliberately required: a portable export alone is not evidence
of the original input/B-reference audit. Its exact SHA is bound by DELIVERY.json
and MANIFEST.json. Only runs[].folder is relocated; metrics and audit assertions
remain unchanged, with their historical scope made explicit in relocation.
Original AWS directories are never opened. No checkpoint state, dataset array,
training code, cloud API, or final-test data is accessed by this helper.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_c_e6_comparison as analysis

load, sha, require = analysis.load, analysis.sha, analysis.require


def verify_package_files(package, manifest):
    """Verify every published member without following links or traversing out."""
    package = Path(package).resolve()
    require(manifest.get('algorithm') == 'sha256' and isinstance(manifest.get('files'), dict)
            and manifest['files'], 'Missing SHA256 package manifest')
    verified = {}
    for relative, expected in manifest['files'].items():
        parts = PurePosixPath(relative)
        require(not parts.is_absolute() and parts.as_posix() == relative
                and '..' not in parts.parts and '\\' not in relative, 'Unsafe package member path')
        path = package / relative
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(package),
                'Package member absent or linked outside package: ' + relative)
        for parent in path.parents:
            if parent == package:
                break
            require(not parent.is_symlink(), 'Linked package directory: ' + relative)
        require(path.stat().st_size == expected['bytes'] and sha(path) == expected['sha256'],
                'Package member checksum/size mismatch: ' + relative)
        verified[relative] = expected['sha256']
    return verified


def relocate_only_folders(template, mapping, provenance):
    """Preserve every original field, other than the actual per-run location."""
    result = copy.deepcopy(template)
    require(len(result['runs']) == len(mapping)
            and {r['run_id'] for r in result['runs']} == set(mapping), 'Relocation registry mismatch')
    for row in result['runs']:
        row['folder'] = str(mapping[row['run_id']])
    result['relocation'] = provenance
    return result


def build(model_root, summary_template, output):
    model_root, summary_template, output = map(lambda p: Path(p).resolve(),
                                             (model_root, summary_template, output))
    require(not output.exists(), 'Output inventory exists; refusing overwrite')
    require(model_root.name == 'E6_pointnet2' and model_root.is_dir(),
            '--model-root must be the extracted E6_pointnet2 directory')
    template = load(summary_template)
    analysis.require_complete(template)
    template_sha = sha(summary_template)
    package = model_root.parent
    delivery, manifest = load(package / 'DELIVERY.json'), load(package / 'MANIFEST.json')
    require(delivery['source_summary_sha256'] == manifest['source_summary_sha256'] == template_sha,
            'Summary template is not the exact audited summary bound by this model package')
    require(delivery['registered_full_runs'] == 18 and delivery['prediction_arrays'] == 990
            and delivery['pca_files'] == 6 and delivery['backbone'] == 'pointnet2'
            and delivery['test_arrays_read'] is False, 'Unexpected public package scope')
    require(len(delivery['runs']) == 18
            and {r['run_id'] for r in delivery['runs']} == set(analysis.inventory.EXPECTED),
            'Public package registry is incomplete or duplicated')
    files = verify_package_files(package, manifest)
    registry = {r['run_id']: r for r in delivery['runs']}
    mapping, checked = {}, []
    for row in template['runs']:
        rid, protocol, arm, seed = row['run_id'], row['protocol'], row['arm'], row['seed']
        relative = f'E6_pointnet2/{protocol}/{arm}/seed{seed}'
        require(registry[rid]['archive_directory'] == relative, 'Package run directory mismatch')
        folder = package / relative
        _, _, evidence = analysis.read_run(folder, protocol, arm, 'pointnet2', seed)
        metadata = load(folder / 'delivery_metadata.json')
        require(metadata['run_id'] == rid and metadata['source_summary_sha256'] == template_sha
                and metadata['completion_evidence'] == row['completion_evidence'], 'Run metadata/template mismatch')
        for key in ('checkpoint_sha256', 'output_threshold', 'parameters', 'updates'):
            actual = evidence['file_sha256']['checkpoint.pt'] if key == 'checkpoint_sha256' else evidence[key]
            require(row[key] == metadata[key] == registry[rid][key] == actual, 'Changed registered run field: ' + key)
        require(row['category_macro'] == metadata['category_macro']
                and all(abs(row['category_macro'][k] - evidence['category_macro'][k]) <= 1e-12
                        for k in analysis.inventory.METRICS), 'Changed category-macro metrics')
        require(row['prediction_sha256'] == evidence['prediction_sha256'], 'Changed original probabilities')
        for filename, key in [('audit.json', 'audit_sha256'), ('results.json', 'results_sha256')]:
            require(row['completion_evidence'][key] == evidence['file_sha256'][filename],
                    'Changed completion evidence: ' + filename)
        if arm == 'b_dino':
            pca_audit = load(folder / 'pca.json')
            require(sha(folder / 'pca.npz') == pca_audit['pca_sha256'] == metadata['pca_sha256']
                    and pca_audit['feature_scale'] == metadata['dino_feature_scale'], 'Changed frozen PCA/scale')
        required = set(evidence['file_sha256']) | {'delivery_metadata.json'}
        required |= {'val/identity/' + oid + '.npy' for oid in row['prediction_sha256']}
        if arm == 'b_dino':
            required |= {'pca.npz', 'pca.json'}
        require(all(relative + '/' + name in files for name in required), 'Required run member absent from package manifest')
        mapping[rid] = folder
        checked.append({'run_id': rid, 'folder': str(folder), 'prediction_arrays': len(evidence['prediction_sha256']),
                        'checkpoint_sha256': row['checkpoint_sha256'], 'artifact_hashes_verified': True})
    require({p.parent.resolve() for p in model_root.rglob('checkpoint.pt')} == set(mapping.values()),
            'Unexpected/missing checkpoint directories in extracted package')
    provenance = {'created_utc': datetime.now(timezone.utc).isoformat(),
                  'summary_template_sha256': template_sha, 'model_root': str(model_root),
                  'delivery_sha256': sha(package / 'DELIVERY.json'), 'package_manifest_sha256': sha(package / 'MANIFEST.json'),
                  'builder_script_sha256': sha(__file__), 'verified_package_members': len(files),
                  'relocated_runs': len(checked), 'prediction_arrays': sum(r['prediction_arrays'] for r in checked),
                  'runs': checked, 'changed_template_fields': ['runs[].folder'],
                  'metrics_or_audit_hashes_changed': False, 'original_input_files_rechecked_here': False,
                  'checkpoint_states_loaded_here': False, 'inference_performed_here': False, 'test_arrays_read': False,
                  'scope': 'Location-only inventory for replay_c_e6_checkpoints.py. Original input/B-reference verification flags '
                           'are historical assertions inherited unchanged from the bound template. Original roots/plans/paths '
                           'are provenance only and were not opened. The replay script independently verifies current validation '
                           'inputs and frozen model source before loading and inferring checkpoints. This is not a replacement '
                           'for the original cloud plan trees required by the original inventory CLI.'}
    result = relocate_only_folders(template, mapping, provenance)
    analysis.require_complete(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation: never replace an existing inventory, even after a race.
    with output.open('x') as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return {'output': str(output), 'sha256': sha(output), 'relocated_runs': len(checked),
            'prediction_arrays': provenance['prediction_arrays'], 'verified_package_members': len(files),
            'original_aws_paths_required': False, 'checkpoint_inference_performed': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model-root', 'summary-template', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args(argv))), indent=2))


if __name__ == '__main__':
    main()
