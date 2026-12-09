"""Verify B's identity development predictions and import C prediction bundles.

Example: python -m srepair.eval.import_b --source RUN/val/identity \
    --objects DATA/objects --manifest DATA/bulk500.json --output C_METHOD

Writes C_METHOD/text or C_METHOD/click. This is an interchange operation, not
inference or threshold selection. It never permits test or unseen objects.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import torch

from srepair.model.configuration import ExperimentConfig
from srepair.model.experiment import build_model
from srepair.preprocess.e7_subsets import train_ids_sha256
from .predictions import file_sha256, write_prediction


def _json(path):
    return json.loads(Path(path).read_text())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _safe_id(value):
    return (isinstance(value, str) and value not in ('', '.', '..')
            and Path(value).name == value and '/' not in value and '\\' not in value)


def import_predictions(source, objects, manifest, output, checkpoint=None, audit=None,
                       predictions_only=False):
    """Validate every bundle before atomically publishing one protocol directory."""
    source, objects, manifest, output = map(Path, (source, objects, manifest, output))
    source_config = source / 'config.json'
    exported = _json(source_config)
    split, protocol = exported.get('split'), exported.get('protocol')
    # Reject split/transform metadata before loading weights or object arrays.
    _require(split in ('train', 'val'), 'Only train/val development predictions may be imported')
    _require(protocol in ('text', 'click'), 'Unknown prediction protocol')
    _require(exported.get('transform') == 'identity', 'This importer accepts identity predictions only')
    _require(exported.get('format_version') == 1 and exported.get('dtype') == 'float32',
             'Expected B format_version=1 float32 predictions')
    _require(exported.get('evaluation_source') == 'real', 'Expected real-prompt development predictions')
    destination = output / protocol
    if destination.exists():
        raise FileExistsError(destination)

    checkpoint = Path(checkpoint) if checkpoint else source.parents[1] / 'checkpoint.pt'
    audit = Path(audit) if audit else source.parents[1] / 'audit.json'
    provenance = _json(audit)  # Audit is mandatory even in predictions-only mode.
    reported_checkpoint_hash = exported.get('checkpoint_sha256')
    _require(isinstance(reported_checkpoint_hash, str)
             and re.fullmatch('[0-9a-f]{64}', reported_checkpoint_hash),
             'Missing reported checkpoint SHA-256')
    pca_artifact_verified = False
    missing_artifacts = []
    if predictions_only:
        _require(not checkpoint.exists(), 'Checkpoint exists; use full verification instead of predictions-only')
        _require('val_files_sha256' in provenance and provenance.get('test_arrays_read') is False,
                 'Predictions-only import requires a complete training audit')
        checkpoint_hash = None
        missing_artifacts.append('checkpoint.pt')
        checkpoint_config = _json(source.parents[1] / 'config.json')
        results = _json(source.parents[1] / 'results.json')
        _require(results.get('status') == 'complete', 'Predictions-only run must report complete results')
        recorded_threshold = results.get('output_threshold')
        recorded_steps = provenance.get('updates')
        recorded_manifest = provenance.get('manifest_sha256')
        recorded_train_ids = provenance.get('train_ids_sha256')
        pca_reference = provenance.get('pca') or {}
        recorded_pca_hash = pca_reference.get('pca_sha256')
        recorded_scale = pca_reference.get('feature_scale')
    else:
        checkpoint_hash = file_sha256(checkpoint)
        _require(reported_checkpoint_hash == checkpoint_hash, 'Checkpoint hash mismatch')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        _require(state.get('format_version') == 1, 'Unknown checkpoint format')
        checkpoint_config = state['config']
        recorded_threshold = state.get('output_threshold')
        recorded_steps = state.get('steps_completed')
        recorded_manifest = state.get('manifest_sha256')
        recorded_train_ids = state.get('train_ids_sha256')
        recorded_pca_hash = state.get('pca_sha256')
        recorded_scale = state.get('dino_feature_scale')
    cfg = ExperimentConfig(**checkpoint_config)
    delivery_config = exported.get('config', {})
    # B's reload entry can relocate paths/device, but cannot alter model factors.
    relocatable = {'objects', 'manifest', 'output', 'device'}
    _require({k: v for k, v in delivery_config.items() if k not in relocatable}
             == {k: v for k, v in checkpoint_config.items() if k not in relocatable},
             'Export configuration differs from checkpoint model/training configuration')
    _require(cfg.protocol == protocol, 'Checkpoint protocol mismatch')
    _require(recorded_steps == cfg.steps, 'Run/checkpoint does not record the configured final step')
    if not predictions_only:
        # Strict key/shape checking catches an unrelated checkpoint of the same format.
        model = build_model(cfg)
        model.load_state_dict(state['model'], strict=True)
        _require(all(torch.isfinite(v).all().item() for v in state['model'].values()),
                 'Checkpoint has nonfinite parameters')
        del model

    threshold = exported.get('output_threshold')
    _require(type(threshold) in (int, float) and math.isfinite(threshold) and 0 < threshold < 1,
             'Invalid frozen output_threshold')
    _require(threshold == recorded_threshold and threshold in cfg.output_thresholds,
             'Export threshold differs from frozen checkpoint threshold')
    if predictions_only:
        table = results.get('threshold_selection', [])
        _require(len(table) == len(set(cfg.output_thresholds))
                 and {r['threshold'] for r in table} == set(cfg.output_thresholds),
                 'Reported threshold selection grid mismatch')
        _require(all(type(r.get('seen_val_category_macro_iou')) in (int, float)
                     and math.isfinite(r['seen_val_category_macro_iou'])
                     and 0 <= r['seen_val_category_macro_iou'] <= 1 for r in table),
                 'Invalid reported threshold selection scores')
        selected = max(table, key=lambda r: (r['seen_val_category_macro_iou'],
                                            -abs(r['threshold']-.5), -r['threshold']))
        _require(selected['threshold'] == threshold, 'Reported threshold does not follow B selection rule')
    if cfg.dino != 'none':
        pca_file = checkpoint.parent / 'pca.npz'
        pca_meta = _json(checkpoint.parent / 'pca.json')
        _require(recorded_pca_hash == pca_meta.get('pca_sha256')
                 and isinstance(recorded_pca_hash, str) and re.fullmatch('[0-9a-f]{64}', recorded_pca_hash),
                 'PCA reported hash mismatch')
        if pca_file.exists() or not predictions_only:
            _require(file_sha256(pca_file) == recorded_pca_hash, 'Checkpoint PCA artifact mismatch')
            pca_artifact_verified = True
        else:
            missing_artifacts.append('pca.npz')
        _require(pca_meta.get('train_ids_sha256') == recorded_train_ids,
                 'Checkpoint PCA training subset mismatch')
        scale = recorded_scale
        _require(type(scale) in (int, float) and math.isfinite(scale) and scale > 0
                 and scale == pca_meta.get('feature_scale'), 'Checkpoint DINO scale mismatch')
    target_key = 'set_targets' if protocol == 'text' else 'instance_targets'
    _require(exported.get('row_order') == f'meta.json/{target_key}'
             and exported.get('point_order') == 'points.npy', 'Unsupported point/target order contract')
    manifest_hash = file_sha256(manifest)
    _require(manifest_hash == recorded_manifest, 'Manifest differs from checkpoint/run audit')
    rows = _json(manifest)['objects']
    _require(all(_safe_id(r.get('object_id')) for r in rows), 'Unsafe object ID in manifest')
    _require(len({r['object_id'] for r in rows}) == len(rows), 'Duplicate manifest object IDs')
    admitted = {r['object_id']: r for r in rows if r.get('split') == split and r.get('seen') is True}
    if 'val_files_sha256' in provenance or 'train_files_sha256' in provenance:
        _require(provenance.get('test_arrays_read') is False, 'Training audit does not certify development-only access')
        _require(provenance.get('manifest_sha256') == manifest_hash, 'Audit manifest hash mismatch')
        _require(provenance.get('train_ids_sha256') == recorded_train_ids, 'Audit training subset mismatch')
        _require(provenance.get('updates') == cfg.steps, 'Audit update count differs from checkpoint')
        train_ids = provenance.get('train_ids', [])
        _require(train_ids and train_ids_sha256(train_ids) == recorded_train_ids,
                 'Audit train ID checksum mismatch')
        train_rows = {r['object_id'] for r in rows if r.get('split') == 'train' and r.get('seen') is True}
        _require(set(train_ids) <= train_rows, 'Audit contains nontrain training IDs')
        if split == 'train':
            admitted = {oid: admitted[oid] for oid in train_ids}
        ids = provenance.get(f'{split}_ids', [])
        _require(set(ids) == set(admitted) and len(ids) == len(admitted), 'Audit prediction object set mismatch')
        input_hashes = provenance.get(f'{split}_files_sha256', {})
        run_config = source.parents[1] / 'config.json'
        _require(run_config.exists() and _json(run_config) == checkpoint_config,
                 'Training run config differs from checkpoint')
    else:
        _require(provenance.get('split') == split and provenance.get('test_log_entry') is None,
                 'Replay audit split/test-log mismatch')
        _require(provenance.get('threshold_refitted') is False and provenance.get('pca_refitted') is False,
                 'Replay must preserve frozen threshold and PCA')
        _require(provenance.get('checkpoint_sha256') == checkpoint_hash, 'Replay audit checkpoint mismatch')
        input_hashes = provenance.get('files_sha256', {})
    predictions = exported.get('objects', {})
    _require(admitted and set(predictions) == set(admitted), 'Prediction object set is incomplete or wrong-split')
    _require({p.stem for p in source.glob('*.npy')} == set(admitted), 'Unlisted or missing prediction files')
    _require(isinstance(input_hashes, dict) and input_hashes, 'Missing audited input hashes')
    required = ['meta.json', 'points.npy', 'feat_vis.npy', f'raw_prompt_{protocol}_logit.npy',
                'gt_mask_set.npy' if protocol == 'text' else 'gt_mask_instance.npy']
    if protocol == 'click':
        required.append('prompt_vis_click.npy')
    if cfg.dino != 'none':
        required.append('dino_feat.npy')
    for oid in admitted:
        for name in required:
            _require(f'{oid}/{name}' in input_hashes, f'Missing input provenance: {oid}/{name}')
    # Check source hashes, including points.npy (point order), without loading GT.
    for name, expected in input_hashes.items():
        if name == '../status.json':
            path = objects.parent / 'status.json'
        else:
            parts = Path(name).parts
            _require(len(parts) == 2 and parts[0] in admitted and parts[1] not in ('.', '..'),
                     f'Unexpected audited input path: {name}')
            path = objects / name
        _require(file_sha256(path) == expected, f'Audited input hash mismatch: {name}')

    validated = {}
    for oid, row in admitted.items():
        folder, item = objects / oid, predictions[oid]
        meta = _json(folder / 'meta.json')
        _require(all(meta.get(k) == row.get(k) for k in ('object_id', 'category', 'split', 'seen')),
                 f'Manifest/meta mismatch: {oid}')
        _require(meta.get('split') == split and meta.get('seen') is True, 'Nondevelopment object rejected')
        _require(meta.get('prompt_version') == cfg.prompt_version, f'Prompt version mismatch: {oid}')
        _require(meta.get(target_key) == item.get('targets'), f'Target order mismatch: {oid}')
        _require(item.get('category') == row['category'] and item.get('seen') is True,
                 f'Prediction object metadata mismatch: {oid}')
        shape = (len(meta[target_key]), cfg.points)
        _require(item.get('shape') == list(shape), f'Prediction shape metadata mismatch: {oid}')
        pred_file = source / f'{oid}.npy'
        _require(file_sha256(pred_file) == item.get('sha256'), f'Prediction hash mismatch: {oid}')
        scores = np.load(pred_file, allow_pickle=False)
        _require(scores.dtype == np.float32 and scores.shape == shape
                 and np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1)),
                 f'Invalid float32 probability array: {oid}')
        validated[oid] = scores

    metadata = {'format_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'protocol': protocol, 'split': split, 'transform': 'identity',
                'output_threshold': threshold, 'threshold_rule': '>=',
                'threshold_selection': exported.get('threshold_selection'),
                'threshold_retuned': False, 'probabilities_modified': False,
                'source': str(source.resolve()), 'source_config_sha256': file_sha256(source_config),
                'audit_sha256': file_sha256(audit), 'checkpoint_sha256': checkpoint_hash,
                'reported_checkpoint_sha256': reported_checkpoint_hash,
                'pca_sha256': recorded_pca_hash,
                'verification_mode': 'predictions_only' if predictions_only else 'checkpoint_bound',
                'checkpoint_artifact_verified': not predictions_only,
                'pca_artifact_verified': pca_artifact_verified,
                'missing_artifacts': missing_artifacts,
                'training_provenance_verified': not predictions_only,
                'training_execution_independently_reproduced': False,
                'available_audit_and_prediction_inputs_verified': True,
                'claim_scope': ('Saved probabilities and reported metadata only; missing weights/PCA '
                                'prevent independent inference or training provenance verification'
                                if predictions_only else 'Checkpoint-bound artifact consistency; no retraining'),
                'manifest_sha256': manifest_hash, 'object_ids': sorted(admitted),
                'seed': cfg.seed, 'backbone': cfg.backbone, 'steps_completed': cfg.steps,
                'test_evaluated': False, 'gt_arrays_loaded': False}
    output.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{protocol}-import-', dir=output))
    try:
        for oid, scores in validated.items():
            write_prediction(staging, objects / oid, protocol, scores)
            sidecar = staging / f'{oid}.json'
            identity = _json(sidecar)
            identity.update(frozen_output_threshold=threshold, b_checkpoint_sha256=checkpoint_hash,
                            reported_b_checkpoint_sha256=reported_checkpoint_hash,
                            training_provenance_verified=not predictions_only,
                            source_prediction_sha256=predictions[oid]['sha256'])
            sidecar.write_text(json.dumps(identity, indent=2) + '\n')
        (staging / 'import_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        if destination.exists():
            raise FileExistsError(destination)
        staging.rename(destination)
    except Exception:
        shutil.rmtree(staging)
        raise
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'objects', 'manifest', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--predictions-only', action='store_true',
                        help='Explicitly admit missing checkpoint/PCA artifacts; audit and data hashes remain mandatory')
    result = import_predictions(**vars(parser.parse_args()))
    print(json.dumps({'protocol': result['protocol'], 'objects': len(result['object_ids']),
                      'output_threshold': result['output_threshold'], 'test_evaluated': False}))


if __name__ == '__main__':
    main()
