"""Synthetic revision-5 run artifacts in the native b_train layout (no real data, no training)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

spec = importlib.util.spec_from_file_location('stage', Path(__file__).resolve().parents[1] / 'scripts' / 'b_edit' / 'stage.py')
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)

NEW = '0123456789abcdef0123456789abcdef01234567'
CODE4 = {'b_train.py': 'revision-4 hash'}
CODE5 = {'b_train.py': 'revision-5 hash'}
PLAN = {'data_seed': 0, 'pairs': 39728, 'plan_sha256': 'p' * 64}
POINTS = 4  # tests patch stage.R5_POINTS to keep coordinate files small
METRICS = dict(balanced_error=0.19, target_error=0.12, far_background_displacement=0.16, completion_deviation=0.08,
               local_distortion=0.03, completion=0.92, background_error=0.26, control_error=0.0, raw_control_error=0.05)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def population(editing_seed=0, metrics=None):
    """55 objects in six categories, 459 targets, 3 repair seeds, 16 drags: 22,032 conditions."""
    cats = ['Bookcase', 'Chair', 'Lamp', 'Mug', 'Sofa', 'Table']
    targets = [(f'obj{i:02d}', t) for i in range(55) for t in range(27 if i == 0 else 8)]
    return [{'object_id': o, 'category': cats[int(o[3:]) % 6], 'target_id': t, 'repair_seed': s,
             'editing_seed': editing_seed, 'drag_index': d, 'metrics': dict(metrics or METRICS)}
            for o, t in targets for s in range(3) for d in range(16)]


def write_run(folder, cfg, rows, updates, commit, code, weight=None, coordinates=False, plan=None,
              ckpt_updates=None, ckpt_config=None, trace_end=None, hash_override=None, mean=None):
    """One completed run as b_train writes it: config, results, checkpoint, rows, optional coordinates."""
    from srepair.edit.c_metrics import aggregate_records
    folder = Path(folder)
    up = folder / f'updates_{updates}'
    up.mkdir(parents=True, exist_ok=True)
    (folder / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    model = {'w': torch.tensor([0.5, -1.25], dtype=torch.float32) if weight is None else weight}
    torch.save({'format_version': 1, 'model': model, 'config': ckpt_config or cfg, 'updates': ckpt_updates or updates,
                'gates': {}, 'plan_sha256': (plan or PLAN)['plan_sha256']}, up / 'checkpoint.pt')
    (up / 'val_rows.json').write_text(json.dumps(rows) + '\n')
    if coordinates:
        coords = up / 'coordinates'
        coords.mkdir(exist_ok=True)
        pairs = {}
        for r in rows:
            pairs.setdefault(r['object_id'], set()).add((r['target_id'], r['repair_seed']))
        for oid, ps in pairs.items():
            ps = sorted(ps)
            arr = np.zeros((len(ps), 16, POINTS, 3))
            np.savez(coords / f'{oid}.npz', raw_positions=arr, clamped_positions=arr,
                     target_ids=np.array([p[0] for p in ps]), repair_seeds=np.array([p[1] for p in ps]),
                     editing_seed=np.int64(cfg['seed']), drag_indices=np.arange(16))
    targets = {}
    for r in rows:
        targets.setdefault(r['object_id'], set()).add(r['target_id'])
    try:
        agg = aggregate_records(rows, expected_editing_seeds=(cfg['seed'],),
                                expected_targets={o: sorted(t) for o, t in targets.items()})['mean']
    except ValueError:
        agg = dict(METRICS)
    entry = {'checkpoint_sha256': sha(up / 'checkpoint.pt'), 'val_rows_sha256': sha(up / 'val_rows.json'),
             'val': {'aggregate': {'mean': mean or agg}}}
    if hash_override:
        entry.update(hash_override)
    end = trace_end or updates
    res = {'smoke': False, 'gates': {}, 'updates': {str(updates): entry},
           'trace': [{'step': end // 2, 'loss': 0.2, 'elapsed_seconds': 1.0}, {'step': end, 'loss': 0.1, 'elapsed_seconds': 2.0}],
           'plan': plan or PLAN,
           'audit': {'commit': commit, 'working_tree_dirty': False, 'code_sha256': code, 'test_or_heldout_read': False}}
    (folder / 'results.json').write_text(json.dumps(res, indent=2) + '\n')
    return res


def rev4_runs(root, rows):
    """Revision-4 runs directory: base.json, FREEZE.json and network B seed 0 at 20,000 updates."""
    root = Path(root)
    freeze = root / 'FREEZE.json'
    root.mkdir(parents=True, exist_ok=True)
    freeze.write_text(json.dumps({'selected': {'score': stage.R5_GATE['balanced_error'][1]}}))
    (root / 'base.json').write_text(json.dumps({'lambda_freeze': str(freeze), 'manifest': 'm', 'data_seed': 0}))
    mean = dict(METRICS, **{m: v for m, (_, v) in stage.R5_GATE.items() if m != 'balanced_error'})
    cfg = dict(base_config(), network='B', seed=0, steps=20000, lr=3e-4)
    write_run(root / stage.R5_REV4_B_SEED0, cfg, rows, 20000, stage.R5_REV4_COMMIT, CODE4, mean=mean)
    return root


def base_config():
    return dict(manifest='m', objects='o', train_references='t', val_references='v', crossfit_index='c',
                base_run='b', repair_runs={'0': 'r0', '1': 'r1', '2': 'r2'}, data_seed=0, batch_size=4, threads=4,
                log_every=500, lambda_freeze='f', heldout_freeze='h')


def full_config(network, seed, steps, output, revision5=True, **over):
    """config.json as EditConfig.to_dict() writes it."""
    c = dict(base_config(), network=network, output=output, seed=seed, lr=3e-4, steps=steps, soft_train=None,
             soft_val=None, train_limit=0, val_limit=0, evaluate=True, snapshots=[])
    if network == 'B':
        c.update(soft_train='st', soft_val='sv')
    if revision5:
        c.update(alpha=0.0, beta=0.0, save_coordinates=False)
    c.update(over)
    return c
