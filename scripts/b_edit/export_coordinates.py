"""Re-export seen-val coordinates from the six fixed, selected editing checkpoints.

Revision 4, stage 5 support. The training-time evaluation (`b_train.evaluate`)
saved per-drag metrics only, not coordinates. This script reloads the six
selected checkpoints (networks A and B, editing seeds 0 to 2, as named by
`selection.json`), repeats the seen-val loop of `b_train.evaluate` unchanged,
and writes the raw (before control clamping) and clamped positions. Everything
it writes is labeled COORDINATES RE-EXPORTED FROM FIXED CHECKPOINTS; none of
it is the output saved at training time.

Every re-computed metric is compared with the archived `val_rows.json`, keyed
by (object, target, repair seed, drag), and reported as bitwise equal or with
its maximum and RMS difference. No training, no held-out or test object.

Usage (repository root, PYTHONPATH=src, the training environment):
  python scripts/b_edit/export_coordinates.py --runs RUNS --out NEW_DIR [--workers 6]
Local smoke only (never for the delivered export):
  ... --remap /home/ubuntu/data=/local/data --keys A_seed0 --val-limit 2

Outputs under NEW_DIR (never overwritten):
  coordinates/<key>/<object>.npz   raw_positions, clamped_positions [rows, 16, 2048, 3]
                                   float64 (the precision b_train.evaluate scores),
                                   target_ids, repair_seeds, editing_seed, drag_indices
  constraints.json                 per object: points.npy SHA-256, point count, valid
                                   targets; per target: control indices, drag vectors
  metrics/<key>.json               re-computed metric rows
  metric_comparison.json           per checkpoint and metric: bitwise flag, max, RMS
  export_receipt.json              label, commit, code, checkpoint, config, input and
                                   comparator-4 cache hashes, host, environment
  packing/part_NN.txt              object-grouped file lists for archives below 1.8 GB
  FILES_SHA256.json                every file above
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

LABEL = ('COORDINATES RE-EXPORTED FROM FIXED CHECKPOINTS on seen val. These are not the outputs '
         'saved at training time: b_train.evaluate saved metrics only.')
PART_BYTES = 1_800_000_000


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def remap_value(v, pairs):
    if isinstance(v, str):
        for old, new in pairs:
            if v == old or v.startswith(old + '/'):
                return new + v[len(old):]
        return v
    if isinstance(v, dict):
        return {k: remap_value(x, pairs) for k, x in v.items()}
    return v


def selected_runs(runs):
    """The six selected (key, run folder, updates) from selection.json."""
    sel = load(runs / 'selection.json')
    if sel['decision'] != 'continue':
        sys.exit('FAILED: selection.json does not continue')
    out = []
    for net in 'AB':
        c = sel['selected'][net]
        tag = 'lr1e-3' if c['lr'] == 1e-3 else 'lr3e-4'
        k = c['updates']
        out.append((f'{net}_seed0', runs / 'stage1' / f'{net}_{tag}_seed0', k))
        for s in (1, 2):
            out.append((f'{net}_seed{s}', runs / 'stage2' / f'{net}_{tag}_{k}_seed{s}', k))
    return out


def export_one(job):
    """Worker: reload one checkpoint, repeat b_train.evaluate, write coordinates, compare metrics."""
    key, run_dir, updates, remap, out, val_limit = job
    import numpy as np
    import torch
    from srepair.edit.b_data import BASE_DIM, DRAGS, RESIDUAL_EXTRA
    from srepair.edit.b_networks import EditNet
    from srepair.edit.b_train import REPAIR_SEEDS, EditConfig, _soft, open_split
    from srepair.edit.c_comparators import prepare_graph
    from srepair.edit.c_metrics import evaluate_drag

    run_dir, out = Path(run_dir), Path(out)
    raw_cfg = load(run_dir / 'config.json')
    cfg = EditConfig(**dict(remap_value(raw_cfg, remap), val_limit=val_limit))
    # Same seeding and thread count as b_train.run.
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.set_num_threads(cfg.threads)
    ckpt = run_dir / f'updates_{updates}' / 'checkpoint.pt'
    state = torch.load(ckpt, map_location='cpu', weights_only=True)
    if state['config'] != raw_cfg or state['updates'] != updates:
        raise ValueError(f'{key}: checkpoint config or update count differs from config.json')
    model = EditNet(BASE_DIM + (RESIDUAL_EXTRA if cfg.network == 'B' else 0), residual=cfg.network == 'B')
    model.load_state_dict(state['model'])
    model.eval()

    saved = {(r['object_id'], r['target_id'], r['repair_seed'], r['drag_index']): r
             for r in load(run_dir / f'updates_{updates}' / 'val_rows.json')}
    objs = open_split(cfg, 'val')
    rows, start = [], time.monotonic()
    folder = out / 'coordinates' / key
    folder.mkdir(parents=True)
    # Loop body copied from b_train.evaluate; only the coordinate capture is added.
    with torch.no_grad():
        for oid in objs.ids:
            a = objs.object(oid)
            graph = prepare_graph(a['xyz'])
            category = a['meta']['category']
            raws, clamped, t_ids, r_ids = [], [], [], []
            for target in objs.valid[oid]:
                ref, drags, controls = objs.reference(oid, target)
                for seed in REPAIR_SEEDS:
                    p = a[f'repair{seed}'][target]
                    soft = _soft(cfg.soft_val, oid, f'seed{seed}/target_{target:04d}.npz') if cfg.network == 'B' else None
                    lengths = np.linalg.norm(drags, axis=1)
                    xs = [objs.features(oid, p, drags[d], controls,
                                        None if soft is None else (soft[d] - a['xyz']) / lengths[d])
                          for d in range(DRAGS)]
                    u_raw = model(torch.from_numpy(np.stack(xs))).double().numpy()
                    raw = a['xyz'][None] + u_raw * lengths[:, None, None]
                    preds = []
                    for d in range(DRAGS):
                        pred = raw[d].copy()
                        pred[controls] = a['xyz'][controls] + drags[d]
                        scored = evaluate_drag(a['xyz'], pred, ref[d], a['gt'][target], drags[d], edges=graph.e,
                                               control_indices=controls, raw_predicted_positions=raw[d],
                                               object_height=a['height'])
                        rows.append({'object_id': oid, 'category': category, 'target_id': target,
                                     'repair_seed': seed, 'editing_seed': cfg.seed, 'drag_index': d,
                                     'metrics': scored['metrics']})
                        preds.append(pred)
                    raws.append(raw)
                    clamped.append(np.stack(preds))
                    t_ids.append(target)
                    r_ids.append(seed)
            np.savez(folder / f'{oid}.npz', raw_positions=np.stack(raws), clamped_positions=np.stack(clamped),
                     target_ids=np.asarray(t_ids, np.int64), repair_seeds=np.asarray(r_ids, np.int64),
                     editing_seed=np.int64(cfg.seed), drag_indices=np.arange(DRAGS, dtype=np.int64))
            print(json.dumps({'key': key, 'object': oid, 'rows': len(rows),
                              'elapsed_seconds': round(time.monotonic() - start, 1)}), flush=True)
    (out / 'metrics').mkdir(exist_ok=True)
    (out / 'metrics' / f'{key}.json').write_text(json.dumps(rows) + '\n')

    # Keyed comparison with the archived rows.
    stats, missing = {}, 0
    for r in rows:
        old = saved.get((r['object_id'], r['target_id'], r['repair_seed'], r['drag_index']))
        if old is None or old['category'] != r['category'] or old['editing_seed'] != r['editing_seed']:
            missing += 1
            continue
        if set(old['metrics']) != set(r['metrics']):
            raise ValueError(f'{key}: metric names differ from the archived rows')
        for name, value in r['metrics'].items():
            s = stats.setdefault(name, {'max_abs_difference': 0.0, 'sum_sq': 0.0, 'count': 0, 'not_bitwise': 0})
            diff = abs(value - old['metrics'][name])
            s['max_abs_difference'] = max(s['max_abs_difference'], diff)
            s['sum_sq'] += diff * diff
            s['count'] += 1
            s['not_bitwise'] += value != old['metrics'][name]
    for s in stats.values():
        s['rms_difference'] = (s.pop('sum_sq') / s['count']) ** 0.5
        s['bitwise_identical'] = s['not_bitwise'] == 0
    full = not val_limit
    return {'key': key, 'run': str(run_dir), 'updates': updates, 'network': cfg.network, 'editing_seed': cfg.seed,
            'checkpoint_sha256': sha(ckpt), 'config_sha256': sha(run_dir / 'config.json'),
            'val_rows_sha256': sha(run_dir / f'updates_{updates}' / 'val_rows.json'),
            'rows': len(rows), 'archived_rows': len(saved), 'unmatched_rows': missing,
            'covers_all_archived_rows': full and missing == 0 and len(rows) == len(saved),
            'all_metrics_bitwise_identical': missing == 0 and all(s['bitwise_identical'] for s in stats.values()),
            'metrics': stats, 'torch_threads': torch.get_num_threads(),
            'seconds': round(time.monotonic() - start, 1)}


def constraints(cfg_path, remap, val_limit):
    """Point order and edit constraints for every exported object and target."""
    from srepair.edit.b_train import EditConfig, open_split
    cfg = EditConfig(**dict(remap_value(load(cfg_path), remap), val_limit=val_limit))
    objs = open_split(cfg, 'val')
    result = {}
    for oid in objs.ids:
        a = objs.object(oid)
        targets = {}
        for t in objs.valid[oid]:
            _, drags, controls = objs.reference(oid, t)
            targets[str(t)] = {'control_indices': [int(i) for i in controls],
                               'drags': [[float(x) for x in d] for d in drags]}
        result[oid] = {'category': a['meta']['category'], 'points_npy_sha256': sha(Path(cfg.objects) / oid / 'points.npy'),
                       'points': int(a['xyz'].shape[0]), 'object_height': float(a['height']),
                       'valid_targets': [int(t) for t in objs.valid[oid]], 'targets': targets}
    return cfg, result


def check_soft_val(cfg, runs, ids):
    """The comparator-4 val cache on disk must be the one the training run used."""
    root = Path(cfg.soft_val)
    archived = runs / 'soft_val_meta.json'
    meta = load(root / 'soft_meta.json')
    report = {'soft_val': str(root), 'soft_meta_sha256': sha(root / 'soft_meta.json')}
    if archived.exists():
        report['equals_archived_soft_val_meta'] = sha(archived) == report['soft_meta_sha256']
    checked = bad = 0
    for oid in ids:
        for name, h in meta['files'][oid].items():
            checked += 1
            bad += sha(root / oid / name) != h
    report.update(files_checked=checked, files_mismatched=bad, lambda_h=meta['lambda_h'], lambda_a=meta['lambda_a'],
                  freeze_sha256=meta['freeze_sha256'], data_seed=meta['data_seed'])
    return report


def environment():
    try:
        freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines()
    except (OSError, subprocess.SubprocessError):
        freeze = ['unavailable']
    try:
        cpu = [l.split(':', 1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
               if l.startswith('model name')][:1]
    except OSError:
        cpu = [platform.processor()]
    return {'platform': platform.platform(), 'machine': platform.machine(), 'python': platform.python_version(),
            'cpu': cpu[0] if cpu else 'unknown', 'cpu_count': os.cpu_count(), 'pip_freeze': freeze,
            'thread_env': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--remap', nargs='*', default=[], help='smoke only: OLD=NEW path prefixes')
    p.add_argument('--keys', nargs='*', default=None, help='smoke only: subset of A_seed0 ... B_seed2')
    p.add_argument('--val-limit', type=int, default=0, help='smoke only: first N val objects')
    a = p.parse_args()
    import numpy
    import torch
    from srepair.edit.b_train import code_hashes

    smoke = bool(a.remap or a.keys or a.val_limit)
    runs = a.runs.resolve()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    remap = [tuple(x.split('=', 1)) for x in a.remap]
    jobs = selected_runs(runs)
    if a.keys:
        jobs = [j for j in jobs if j[0] in a.keys]
    results = {k: load(d / 'results.json') for k, d, _ in jobs}
    started = datetime.now(timezone.utc).isoformat()

    # Code identity: the model, feature and metric files must be the ones that trained the checkpoints.
    code_now = code_hashes()
    code_same = {k: r['audit']['code_sha256'] == code_now for k, r in results.items()}
    if not all(code_same.values()):
        sys.exit(f'FAILED: code differs from the training audit: {code_same}')
    for k, d, u in jobs:
        if sha(d / f'updates_{u}' / 'checkpoint.pt') != results[k]['updates'][str(u)]['checkpoint_sha256']:
            sys.exit(f'FAILED: {k} checkpoint hash differs from results.json')

    first_cfg = jobs[0][1] / 'config.json'
    cfg, cons = constraints(first_cfg, remap, a.val_limit)
    (out / 'constraints.json').write_text(json.dumps({'label': LABEL, 'objects': cons}) + '\n')
    soft = None
    if any(k.startswith('B') for k, _, _ in jobs):
        b_cfg_path = next(d for k, d, _ in jobs if k.startswith('B')) / 'config.json'
        from srepair.edit.b_train import EditConfig
        b_cfg = EditConfig(**remap_value(load(b_cfg_path), remap))
        soft = check_soft_val(b_cfg, runs, list(cons))
        print(json.dumps({'soft_val_check': soft}), flush=True)
        if not smoke and (soft['files_mismatched'] or not soft.get('equals_archived_soft_val_meta')):
            sys.exit('FAILED: comparator-4 val cache differs from the one used in training')

    ctx = multiprocessing.get_context('spawn')
    job_args = [(k, str(d), u, remap, str(out), a.val_limit) for k, d, u in jobs]
    with ProcessPoolExecutor(max_workers=min(a.workers, len(jobs)), mp_context=ctx) as pool:
        summaries = list(pool.map(export_one, job_args))
    comparison = {'label': LABEL, 'tolerance_note': 'bitwise equality expected on the training instance type; '
                                                    'differences are reported, never replaced', 'checkpoints': summaries}
    (out / 'metric_comparison.json').write_text(json.dumps(comparison, indent=1) + '\n')

    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = 'unknown', True
    train_host = {k: r['audit']['host'] for k, r in results.items()}
    env = environment()
    receipt = {
        'label': LABEL, 'smoke': smoke, 'started_utc': started, 'finished_utc': datetime.now(timezone.utc).isoformat(),
        'commit': commit, 'working_tree_dirty': dirty, 'script_sha256': sha(Path(__file__)),
        'code_sha256': code_now, 'code_equals_training_audit': code_same,
        'training_commit': sorted({r['audit']['commit'] for r in results.values()}),
        'selection_sha256': sha(runs / 'selection.json'),
        'inputs': {'val_reference_files_sha256': sha(Path(cfg.val_references) / 'FILES_SHA256.json'),
                   'pca_sha256': sha(Path(cfg.base_run) / 'pca.npz'),
                   'repair_val_identity_dirs': cfg.repair_runs, 'manifest_sha256': sha(cfg.manifest),
                   'heldout_or_test_read': False},
        'soft_val_check': soft,
        'host': env, 'training_host': train_host,
        'same_host_signature_as_training': all(h['platform'] == env['platform'] and h['machine'] == env['machine']
                                               and h['python'] == env['python'] for h in train_host.values()),
        'versions': {'torch': torch.__version__, 'numpy': numpy.__version__},
        'checkpoints': {s['key']: {k: s[k] for k in ('run', 'updates', 'checkpoint_sha256', 'config_sha256',
                                                     'val_rows_sha256', 'rows', 'covers_all_archived_rows',
                                                     'all_metrics_bitwise_identical', 'seconds')} for s in summaries},
        'remap': remap, 'val_limit': a.val_limit}
    (out / 'export_receipt.json').write_text(json.dumps(receipt, indent=1) + '\n')

    # Object-grouped packing lists (each part below PART_BYTES), then the file index.
    (out / 'packing').mkdir()
    parts, current, size = [], [], 0
    for oid in sorted(cons):
        files = sorted((out / 'coordinates').glob(f'*/{oid}.npz'))
        n = sum(f.stat().st_size for f in files)
        if current and size + n > PART_BYTES:
            parts.append(current)
            current, size = [], 0
        current += [str(f.relative_to(out)) for f in files]
        size += n
    if current:
        parts.append(current)
    for i, part in enumerate(parts):
        (out / 'packing' / f'part_{i:02d}.txt').write_text('\n'.join(part) + '\n')
    hashes = {str(f.relative_to(out)): sha(f) for f in sorted(out.rglob('*')) if f.is_file()}
    (out / 'FILES_SHA256.json').write_text(json.dumps(hashes, indent=1) + '\n')
    print(json.dumps({'done': True, 'smoke': smoke, 'parts': len(parts),
                      'bitwise': {s['key']: s['all_metrics_bitwise_identical'] for s in summaries},
                      'max_abs_difference': {s['key']: max(m['max_abs_difference'] for m in s['metrics'].values())
                                             for s in summaries}}, indent=1))


if __name__ == '__main__':
    main()
