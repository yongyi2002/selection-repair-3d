"""Post-freeze exploratory check on seen val: blend raw prompt and repaired probabilities.

final = alpha * raw + (1 - alpha) * repaired, thresholded. Alpha and the threshold
are selected on one half of seen val and reported on the other half (two folds).
Uses saved val predictions of the frozen main models (three seeds); no training,
no test data.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(sys.argv[1])
OBJECTS = Path(sys.argv[2])
OUT = Path(sys.argv[3])
ALPHAS = np.round(np.arange(0, 1.01, 0.1), 2)
THRESHOLDS = np.round(np.arange(0.1, 0.71, 0.1), 2)
GT = {'text': 'gt_mask_set.npy', 'click': 'gt_mask_instance.npy'}
ARM = {'text': 'B01', 'click': 'B02'}

registry = json.loads((REPO / 'docs/seed_registry_b_models.json').read_text())


def load(protocol):
    runs = sorted((r for r in registry if r['arm'] == ARM[protocol]), key=lambda r: r['seed'])
    run_dirs = [REPO / r['run'] for r in runs]
    frozen = [json.loads((d / 'results.json').read_text())['output_threshold'] for d in run_dirs]
    oids = sorted(json.loads((run_dirs[0] / 'val/identity/config.json').read_text())['objects'])
    data = {}
    for oid in oids:
        folder = OBJECTS / oid
        meta = json.loads((folder / 'meta.json').read_text())
        assert meta['split'] == 'val' and meta['seen']
        gt = np.load(folder / GT[protocol]).astype(bool)
        raw = np.load(folder / f'raw_prompt_{protocol}_logit.npy')
        reps = [np.load(d / 'val/identity' / f'{oid}.npy') for d in run_dirs]
        assert gt.shape == raw.shape == reps[0].shape, (oid, gt.shape, raw.shape, reps[0].shape)
        data[oid] = dict(category=meta['category'], gt=gt, raw=raw, reps=reps)
    return data, frozen, [r['seed'] for r in runs]


def iou_rows(mask, gt):
    inter = (mask & gt).sum(1)
    union = (mask | gt).sum(1)
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)


def object_iou(d, alpha, thresholds):
    """Seed-averaged mean target IoU for one object. thresholds: one per seed."""
    vals = [iou_rows((alpha * d['raw'] + (1 - alpha) * rep) >= thr, d['gt']).mean()
            for rep, thr in zip(d['reps'], thresholds)]
    return float(np.mean(vals))


def macro(per_object, data):
    cats = {}
    for oid, v in per_object.items():
        cats.setdefault(data[oid]['category'], []).append(v)
    return float(np.mean([np.mean(v) for v in cats.values()]))


def folds(data):
    by_cat = {}
    for oid, d in data.items():
        by_cat.setdefault(d['category'], []).append(oid)
    fold = {}
    for cat, ids in by_cat.items():
        ids = sorted(ids, key=lambda o: hashlib.sha256(o.encode()).hexdigest())
        for k, oid in enumerate(ids):
            fold[oid] = k % 2
    return fold


def bootstrap(diff, data, draws=5000, seed=0):
    rng = np.random.default_rng(seed)
    cats = {}
    for oid, v in diff.items():
        cats.setdefault(data[oid]['category'], []).append(v)
    cats = {c: np.asarray(v) for c, v in cats.items()}
    stats = [np.mean([rng.choice(v, len(v)).mean() for v in cats.values()]) for _ in range(draws)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


report = {}
for protocol in ('text', 'click'):
    data, frozen, seeds = load(protocol)
    # Check the metric against the saved seed-0 selection.
    saved = json.loads((REPO / [r for r in registry if r['arm'] == ARM[protocol] and r['seed'] == 0][0]['run'] / 'results.json').read_text())
    seed0 = {oid: float(iou_rows(d['reps'][0] >= frozen[0], d['gt']).mean()) for oid, d in data.items()}
    saved_val = [x['seen_val_category_macro_iou'] for x in saved['threshold_selection'] if x['threshold'] == frozen[0]][0]
    print(f'[{protocol}] metric check seed0 @ {frozen[0]}: mine {macro(seed0, data):.6f} saved {saved_val:.6f}')

    fold = folds(data)
    grid = {(a, t): {oid: object_iou(d, a, [t] * 3) for oid, d in data.items()} for a in ALPHAS for t in THRESHOLDS}
    frozen_rep = {oid: object_iou(d, 0.0, frozen) for oid, d in data.items()}
    rows, held = [], {'blend': {}, 'repair_frozen': {}, 'repair_reselected': {}, 'raw_reselected': {}}
    for k in (0, 1):
        sel = [o for o in data if fold[o] == k]
        rep = [o for o in data if fold[o] != k]
        score = lambda key, ids: macro({o: grid[key][o] for o in ids}, data)
        best = max(grid, key=lambda key: score(key, sel))
        best_rep = max((key for key in grid if key[0] == 0.0), key=lambda key: score(key, sel))
        best_raw = max((key for key in grid if key[0] == 1.0), key=lambda key: score(key, sel))
        for o in rep:
            held['blend'][o] = grid[best][o]
            held['repair_frozen'][o] = frozen_rep[o]
            held['repair_reselected'][o] = grid[best_rep][o]
            held['raw_reselected'][o] = grid[best_raw][o]
        rows.append(dict(select_fold=k, report_objects=len(rep), alpha=float(best[0]), threshold=float(best[1]),
                         blend=score(best, rep), repair_frozen=macro({o: frozen_rep[o] for o in rep}, data),
                         repair_reselected=score(best_rep, rep), raw_reselected=score(best_raw, rep)))
    pooled = {name: macro(v, data) for name, v in held.items()}
    diff = {o: held['blend'][o] - held['repair_frozen'][o] for o in data}
    ci = bootstrap(diff, data)
    curve = {float(a): max(macro(grid[(a, t)], data) for t in THRESHOLDS) for a in ALPHAS}
    report[protocol] = dict(seeds=seeds, frozen_thresholds=frozen, folds=rows, pooled_held_out=pooled,
                            blend_minus_repair_frozen=dict(mean=pooled['blend'] - pooled['repair_frozen'], ci95=ci),
                            in_sample_best_iou_by_alpha=curve)
    print(json.dumps(report[protocol], indent=1))
OUT.write_text(json.dumps(report, indent=1) + '\n')
