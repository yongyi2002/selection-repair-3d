"""Cross-fitted B02 repair probabilities on train objects (revision 4, training data, 50% source).

Train objects are split into five category-stratified folds by SHA-256 of the
object ID. For each fold, the frozen B02 configuration (seed 0) is retrained
with the unchanged trainer on the other four folds; the trainer refits DINO PCA
and feature scale on exactly those objects. The fold model then predicts the
held-out fold. Fold PCA and scale are used only to produce these probabilities.

Usage (repository root, PYTHONPATH=src):
  python -m srepair.edit.crossfit split   --base-run RUN --out OUT
  python -m srepair.edit.crossfit train   --base-run RUN --out OUT --fold K
  python -m srepair.edit.crossfit predict --out OUT --fold K
  python -m srepair.edit.crossfit collect --out OUT
  python -m srepair.edit.crossfit all     --base-run RUN --out OUT

Existing outputs are never overwritten. No val/test array is used for fitting;
seen val is read only by the unchanged trainer (its own threshold report) and by
an exactness check of this module's inference path.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from srepair.model.configuration import ExperimentConfig
from srepair.model.data import ObjectStore, read_manifest
from srepair.model.experiment import build_model, infer, model_code_hashes, run, write_json
from srepair.preprocess.e7_subsets import file_sha256, train_ids_sha256

FOLDS = 5
# Keys of the frozen B02 config that a fold run may change.
FOLD_MUTABLE_KEYS = ('output', 'train_ids', 'pca')
FOLD_RULE = ('Seen train objects grouped by category (categories in ascending name order); '
             'within a category, IDs sorted by SHA-256 hex of the UTF-8 object ID; a single '
             'counter runs across categories in that order and fold = counter mod 5.')


def id_hash(oid):
    return hashlib.sha256(oid.encode('utf-8')).hexdigest()


def assign_folds(rows, folds=FOLDS):
    """Map each seen train object ID to a fold; stratified within +-1 per category."""
    pools = {}
    for r in rows:
        if r['split'] == 'train':
            if not r['seen']:
                raise ValueError('Unseen training category')
            pools.setdefault(r['category'], []).append(r['object_id'])
    if not pools:
        raise ValueError('No train objects')
    assignment, counter = {}, 0
    for category in sorted(pools):
        for oid in sorted(pools[category], key=id_hash):
            if oid in assignment:
                raise ValueError('Duplicate train ID')
            assignment[oid] = counter % folds
            counter += 1
    return assignment


def build_split(manifest, folds=FOLDS):
    rows = read_manifest(manifest)
    assignment = assign_folds(rows, folds)
    category = {r['object_id']: r['category'] for r in rows}
    heldout = {k: sorted(o for o, f in assignment.items() if f == k) for k in range(folds)}
    subsets = {}
    for k in range(folds):
        subsets[f'fold{k}_fit'] = sorted(o for o, f in assignment.items() if f != k)
        subsets[f'fold{k}_heldout'] = heldout[k]
    counts = {c: [sum(1 for o in heldout[k] if category[o] == c) for k in range(folds)]
              for c in sorted(set(category[o] for o in assignment))}
    return {'schema': 'srepair_edit_crossfit_folds_v1', 'folds': folds, 'rule': FOLD_RULE,
            'manifest_sha256': file_sha256(manifest), 'n_train_objects': len(assignment),
            'subsets': subsets,
            'train_ids_sha256': {k: train_ids_sha256(v) for k, v in subsets.items()},
            'id_hash_encoding': 'SHA256(UTF-8 json.dumps(sorted(ids), ensure_ascii=False, separators=(",", ":")))',
            'heldout_counts_by_category': counts}


def base_config(base_run):
    """Frozen B02 seed-0 config, checked against its checkpoint."""
    base_run = Path(base_run)
    cfg = json.loads((base_run / 'config.json').read_text())
    state = torch.load(base_run / 'checkpoint.pt', map_location='cpu', weights_only=True)
    if state['config'] != cfg:
        raise ValueError('Base run config differs from its checkpoint')
    expected = dict(protocol='click', source='real', representation='raw', dino='pca64',
                    backbone='pointnet2', head='direct', seed=0, steps=8000, batch_size=4,
                    lr=0.001, optimizer='adam', train_ids=None)
    wrong = {k: cfg[k] for k, v in expected.items() if cfg[k] != v}
    if wrong:
        raise ValueError(f'Base run is not the B02 seed-0 configuration: {wrong}')
    return cfg


def fold_config(base, folds_file, fold, output):
    cfg = dict(base, output=str(output), pca=None,
               train_ids={'file': str(folds_file), 'key': f'fold{fold}_fit'})
    changed = sorted(k for k in cfg if cfg[k] != base[k])
    if not set(changed) <= set(FOLD_MUTABLE_KEYS):
        raise ValueError(f'Fold config changes frozen keys: {changed}')
    return ExperimentConfig(**cfg)


def load_fold_model(run_dir):
    """Reload a fold checkpoint with the same PCA checks as srepair.model.predict."""
    run_dir = Path(run_dir)
    state = torch.load(run_dir / 'checkpoint.pt', map_location='cpu', weights_only=True)
    cfg = ExperimentConfig(**state['config'])
    pca_file = run_dir / 'pca.npz'
    if file_sha256(pca_file) != state['pca_sha256']:
        raise ValueError('Checkpoint PCA hash mismatch')
    audit = json.loads(pca_file.with_suffix('.json').read_text())
    if audit['train_ids_sha256'] != state['train_ids_sha256']:
        raise ValueError('Checkpoint PCA training subset mismatch')
    scale = state['dino_feature_scale']
    if not (isinstance(scale, float) and np.isfinite(scale) and scale > 0 and scale == audit['feature_scale']):
        raise ValueError('Checkpoint DINO feature scale mismatch')
    with np.load(pca_file, allow_pickle=False) as values:
        pca = values['mean'].copy(), values['components'].copy(), scale
    model = build_model(cfg)
    model.load_state_dict(state['model'], strict=True)
    torch.set_num_threads(cfg.threads)
    return cfg, state, pca, model


def predict_fold(out, fold):
    out = Path(out)
    split = json.loads((out / 'folds.json').read_text())
    run_dir = out / 'runs' / f'fold{fold}'
    dest = out / 'oof' / f'fold{fold}'
    if dest.exists():
        raise ValueError(f'Refusing to overwrite {dest}')
    cfg, state, pca, model = load_fold_model(run_dir)
    fit_ids = split['subsets'][f'fold{fold}_fit']
    heldout = split['subsets'][f'fold{fold}_heldout']
    if state['train_ids_sha256'] != train_ids_sha256(fit_ids) or set(fit_ids) & set(heldout):
        raise ValueError('Fold model was not fitted on the registered fit subset')
    rows = read_manifest(cfg.manifest)
    lookup = {r['object_id']: r for r in rows}
    # Exactness check: this inference path must reproduce the trainer's own val export.
    val_rows = [r for r in rows if r['split'] == 'val' and r['seen']]
    val = ObjectStore(cfg, val_rows, 'val', pca=pca)
    val_probs, _ = infer(model, val)
    saved = run_dir / 'val' / 'identity'
    val_max = max(float(np.abs(np.load(saved / f'{oid}.npy') - p).max()) for oid, p in val_probs.items())
    if val_max != 0.0:
        raise ValueError(f'Inference path differs from trainer export on val: {val_max}')
    val._cache.clear()
    store = ObjectStore(cfg, [lookup[o] for o in heldout], 'train', pca=pca)
    probs, _ = infer(model, store)
    dest.mkdir(parents=True)
    objects = {}
    for oid in heldout:
        np.save(dest / f'{oid}.npy', probs[oid], allow_pickle=False)
        objects[oid] = {'category': lookup[oid]['category'], 'shape': list(probs[oid].shape),
                        'targets': store.metadata[oid]['instance_targets'],
                        'sha256': file_sha256(dest / f'{oid}.npy')}
    store._cache.clear()
    write_json(dest / 'config.json', {
        'format_version': 1, 'dtype': 'float32', 'values': 'probabilities in [0,1], not thresholded',
        'row_order': 'meta.json/instance_targets', 'point_order': 'points.npy',
        'prompt_source': 'real (raw_prompt_click_logit.npy)', 'fold': fold, 'split': 'train',
        'use': 'cross-fitted editing-network training inputs only',
        'checkpoint_sha256': file_sha256(run_dir / 'checkpoint.pt'),
        'fit_train_ids_sha256': state['train_ids_sha256'], 'pca_sha256': state['pca_sha256'],
        'dino_feature_scale': state['dino_feature_scale'],
        'fold_output_threshold_not_used': state['output_threshold'],
        'val_exactness_max_abs_diff': val_max, 'objects': objects})
    return len(heldout)


def collect(out):
    out = Path(out)
    split = json.loads((out / 'folds.json').read_text())
    folds, objects, runs = split['folds'], {}, {}
    for k in range(folds):
        meta = json.loads((out / 'oof' / f'fold{k}' / 'config.json').read_text())
        for oid, info in meta['objects'].items():
            if oid in objects:
                raise ValueError(f'{oid} predicted by two folds')
            if file_sha256(out / 'oof' / f'fold{k}' / f'{oid}.npy') != info['sha256']:
                raise ValueError(f'OOF hash mismatch: {oid}')
            objects[oid] = {'fold': k, 'path': f'oof/fold{k}/{oid}.npy', **info}
        run_dir = out / 'runs' / f'fold{k}'
        audit = json.loads((run_dir / 'audit.json').read_text())
        result = json.loads((run_dir / 'results.json').read_text())
        pca = json.loads((run_dir / 'pca.json').read_text())
        runs[f'fold{k}'] = {
            'checkpoint_sha256': meta['checkpoint_sha256'], 'fit_train_ids_sha256': meta['fit_train_ids_sha256'],
            'n_fit_objects': len(audit['train_ids']), 'n_heldout_objects': len(meta['objects']),
            'pca_sha256': meta['pca_sha256'], 'dino_feature_scale': meta['dino_feature_scale'],
            'explained_variance_ratio_64': pca['explained_variance_ratio_64'],
            'sample_schedule_sha256': audit['sample_schedule_sha256'], 'commit': audit['commit'],
            'working_tree_dirty': audit['working_tree_dirty'], 'model_code_sha256': audit['model_code_sha256'],
            'fold_seen_val_category_macro_iou': result['evaluation']['identity']['all']['category_macro']['iou'],
            'fold_output_threshold': result['output_threshold'],
            'train_seconds': result['elapsed_seconds'], 'val_exactness_max_abs_diff': meta['val_exactness_max_abs_diff']}
    if set(objects) != set(o for k in range(folds) for o in split['subsets'][f'fold{k}_heldout']):
        raise ValueError('OOF coverage does not equal the train split')
    index = {'schema': 'srepair_edit_crossfit_oof_v1', 'folds_sha256': file_sha256(out / 'folds.json'),
             'manifest_sha256': split['manifest_sha256'], 'n_objects': len(objects),
             'n_targets': sum(v['shape'][0] for v in objects.values()),
             'crossfit_code_sha256': file_sha256(__file__), 'runs': runs, 'objects': dict(sorted(objects.items()))}
    write_json(out / 'oof_index.json', index)
    return index


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['split', 'train', 'predict', 'collect', 'all'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--base-run', type=Path)
    p.add_argument('--fold', type=int, choices=range(FOLDS))
    p.add_argument('--steps', type=int, help='smoke runs only; full runs keep the frozen 8000')
    a = p.parse_args()
    out = a.out.resolve()

    def do_split():
        base = base_config(a.base_run)
        out.mkdir(parents=True, exist_ok=True)
        if (out / 'folds.json').exists():
            raise ValueError('folds.json exists')
        split = build_split(base['manifest'])
        with (out / 'folds.json').open('x') as f:
            json.dump(split, f, indent=2)
            f.write('\n')
        print(json.dumps(split['heldout_counts_by_category']), flush=True)

    def do_train(k):
        base = base_config(a.base_run)
        cfg = fold_config(base, out / 'folds.json', k, out / 'runs' / f'fold{k}')
        if a.steps:
            cfg = replace(cfg, steps=a.steps)
        (out / 'runs').mkdir(parents=True, exist_ok=True)
        print(f'[fold {k}] training {cfg.steps} updates', flush=True)
        t = time.monotonic()
        run(cfg)
        print(f'[fold {k}] trained in {time.monotonic() - t:.0f}s', flush=True)

    if a.command == 'split':
        do_split()
    elif a.command == 'train':
        do_train(a.fold)
    elif a.command == 'predict':
        print(f'[fold {a.fold}] predicted {predict_fold(out, a.fold)} held-out objects', flush=True)
    elif a.command == 'collect':
        index = collect(out)
        print(json.dumps({k: index[k] for k in ('n_objects', 'n_targets')}), flush=True)
    else:
        if not (out / 'folds.json').exists():
            do_split()
        for k in range(FOLDS):
            do_train(k)
            print(f'[fold {k}] predicted {predict_fold(out, k)} held-out objects', flush=True)
        index = collect(out)
        print(json.dumps({k: index[k] for k in ('n_objects', 'n_targets')}), flush=True)


if __name__ == '__main__':
    main()
