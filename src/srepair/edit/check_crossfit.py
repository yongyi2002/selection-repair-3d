"""Check cross-fitted OOF probabilities and compare them with in-sample frozen B02 predictions.

Usage: PYTHONPATH=src python -m srepair.edit.check_crossfit --out OUT --base-run RUN
Reads train objects only. Writes OUT/crossfit_check.json; never overwrites it.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from srepair.edit.crossfit import load_fold_model
from srepair.model.data import ObjectStore, read_manifest
from srepair.model.experiment import infer, score_predictions, write_json
from srepair.preprocess.e7_subsets import file_sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--base-run', type=Path, required=True)
    a = p.parse_args()
    dest = a.out / 'crossfit_check.json'
    if dest.exists():
        raise ValueError(f'Refusing to overwrite {dest}')
    index = json.loads((a.out / 'oof_index.json').read_text())
    cfg, state, pca, model = load_fold_model(a.base_run)
    rows = [r for r in read_manifest(cfg.manifest) if r['split'] == 'train']
    if {r['object_id'] for r in rows} != set(index['objects']):
        raise ValueError('OOF objects differ from the train split')
    store = ObjectStore(cfg, rows, 'train', pca=pca)
    oof = {}
    for oid, info in index['objects'].items():
        path = a.out / info['path']
        if file_sha256(path) != info['sha256']:
            raise ValueError(f'hash mismatch {oid}')
        x = np.load(path, allow_pickle=False)
        n_targets = len(store.targets[oid])
        if x.dtype != np.float32 or x.shape != (n_targets, cfg.points) or not np.isfinite(x).all() \
                or x.min() < 0 or x.max() > 1:
            raise ValueError(f'bad OOF array {oid}: {x.dtype} {x.shape}')
        oof[oid] = x
    # In-sample: the frozen full-train B02 seed-0 model on its own training objects.
    insample, _ = infer(model, store)
    thr = state['output_threshold']
    report = {'output_threshold_frozen_b02_seed0': thr,
              'note': 'Train objects only. In-sample uses the frozen B02 seed-0 model, which saw these '
                      'objects in training; OOF uses fold models that did not. The threshold is the '
                      'frozen B02 seed-0 threshold for both; editing inputs use soft probabilities.'}
    for name, probs in (('oof', oof), ('insample_frozen_b02', insample)):
        s = score_predictions(store, probs, thr)['all']
        report[name] = {'category_macro': s['category_macro'], 'n_objects': s['n_objects'],
                        'n_targets': s['n_targets'],
                        'categories': {c: v['iou'] for c, v in s['categories'].items()},
                        'mean_probability': float(np.mean([v.mean() for v in probs.values()]))}
    per_fold = {}
    for k in range(len(index['runs'])):
        ids = [o for o, v in index['objects'].items() if v['fold'] == k]
        sub = ObjectStore(cfg, [r for r in rows if r['object_id'] in ids], 'train', pca=pca)
        per_fold[f'fold{k}'] = score_predictions(sub, {o: oof[o] for o in ids}, thr)['all']['category_macro']['iou']
        sub._cache.clear()
    report['oof_iou_by_heldout_fold'] = per_fold
    report['oof_index_sha256'] = file_sha256(a.out / 'oof_index.json')
    store._cache.clear()
    write_json(dest, report)
    print(json.dumps({k: report[k] for k in ('oof_iou_by_heldout_fold',)} |
                     {n: report[n]['category_macro'] for n in ('oof', 'insample_frozen_b02')}, indent=2))


if __name__ == '__main__':
    main()
