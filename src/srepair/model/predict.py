"""Reload a frozen checkpoint and export protocol-shaped probabilities.

No refitting, threshold tuning or training is performed here. A test reason is
required and the shared run log is appended before opening test object files.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from srepair.preprocess.e7_subsets import file_sha256
from .configuration import ExperimentConfig
from .data import ObjectStore, read_manifest
from .experiment import build_model, export_predictions, infer, score_predictions, write_json


def predict(checkpoint, output, split='val', objects=None, manifest=None,
            device='cpu', test_reason=None):
    checkpoint, output = Path(checkpoint), Path(output)
    if split not in ('val', 'test'):
        raise ValueError('Prediction split must be val or test')
    if split == 'test' and not (test_reason and test_reason.strip()):
        raise ValueError('Test requires a frozen configuration and a descriptive --test-reason')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state.get('format_version') != 1:
        raise ValueError('Use a checkpoint from the unified B training entry')
    config = ExperimentConfig(**state['config'])
    cfg = replace(config, objects=str(objects or config.objects),
                  manifest=str(manifest or config.manifest), output=str(output), device=device).resolved()
    if file_sha256(cfg.manifest) != state['manifest_sha256']:
        raise ValueError('Prediction manifest differs from training')
    rows = [r for r in read_manifest(cfg.manifest) if r['split'] == split]
    if not rows:
        raise ValueError('Empty prediction split')
    pca = None
    if cfg.dino != 'none':
        pca_file = checkpoint.parent / 'pca.npz'
        if file_sha256(pca_file) != state['pca_sha256']:
            raise ValueError('Checkpoint PCA hash mismatch')
        audit = json.loads(pca_file.with_suffix('.json').read_text())
        if audit['train_ids_sha256'] != state['train_ids_sha256']:
            raise ValueError('Checkpoint PCA training subset mismatch')
        scale = state.get('dino_feature_scale')
        if (not isinstance(scale, (int, float)) or isinstance(scale, bool)
                or not np.isfinite(scale) or scale <= 0
                or scale != audit.get('feature_scale')):
            raise ValueError('Checkpoint DINO feature scale is missing, invalid or differs from PCA audit')
        with np.load(pca_file, allow_pickle=False) as values:
            pca = values['mean'].copy(), values['components'].copy(), scale
    model = build_model(cfg).to(device)
    model.load_state_dict(state['model'], strict=True)
    torch.set_num_threads(cfg.threads)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint_hash = file_sha256(checkpoint)
    log_entry = None
    if split == 'test':
        from srepair.eval.run_log import log_test_run
        log_entry = log_test_run(test_reason, cfg.to_dict(), extra={
            'checkpoint_sha256': checkpoint_hash, 'output_threshold': state['output_threshold'],
            'manifest_sha256': state['manifest_sha256'], 'no_retuning': True})
    store = ObjectStore(cfg, rows, split, pca=pca, allow_test=split == 'test')
    result = {}
    try:
        for change in cfg.transforms:
            probabilities, diagnostics = infer(model, store, change)
            report = score_predictions(store, probabilities, state['output_threshold'])
            report['input_diagnostics'] = diagnostics
            folder = export_predictions(output, store, probabilities, cfg,
                                        state['output_threshold'], change, checkpoint_hash)
            write_json(folder / 'metrics.json', report)
            result[change] = {k: v for k, v in report.items() if k not in ('targets', 'input_diagnostics')}
        write_json(output / 'audit.json', {'split': split, 'files_sha256': store.hashes,
                   'checkpoint_sha256': checkpoint_hash, 'test_log_entry': log_entry,
                   'simulator': store.simulator, 'dino_feature_scale': pca[2] if pca is not None else None,
                   'threshold_refitted': False, 'pca_refitted': False})
        write_json(output / 'results.json', result)
        return result
    finally:
        store._cache.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--objects', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--test-reason')
    args = parser.parse_args()
    predict(**vars(args))


if __name__ == '__main__':
    main()
