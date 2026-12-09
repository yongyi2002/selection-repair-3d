"""Precompute comparator 4 (soft ARAP, frozen lambda) as network B's residual base.

Train: one output per valid pair, using that pair's drawn input mask, so each
target file holds 16 drags that may use different masks. Val: one output per
frozen B02 repair seed and valid target, with that seed's probabilities.

The lambda pair is read from C's completed FREEZE.json and recorded with its
hash; this module never chooses lambda. Outputs are float64 absolute positions
(16, N, 3) per target, written atomically; existing files are verified, not
recomputed.

Usage (repository root, PYTHONPATH=src):
  python -m srepair.edit.b_soft train --config CONFIG.json --freeze FREEZE.json --out DIR
  python -m srepair.edit.b_soft val   --config CONFIG.json --freeze FREEZE.json --out DIR
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import time

import numpy as np

from srepair.preprocess.e7_subsets import file_sha256


def read_freeze(path):
    """Lambda pair from C's FREEZE.json; accepts top-level or nested 'selected' keys."""
    data = json.loads(Path(path).read_text())
    chosen = data.get('selected', data)
    pair = (chosen['lambda_h'], chosen['lambda_a'])
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0 for v in pair):
        raise ValueError(f'Invalid frozen lambda in {path}')
    return float(pair[0]), float(pair[1]), file_sha256(path)


def _solve_object(job):
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    from srepair.edit.b_train import EditConfig, open_split
    from srepair.edit.b_data import build_source_plan
    from srepair.edit.c_comparators import prepare_graph, prepare_soft_arap
    cfg = EditConfig(**job['config'])
    split, oid, out, lam_h, lam_a = job['split'], job['oid'], Path(job['out']), job['lambda_h'], job['lambda_a']
    objs = open_split(cfg, split, ids=[oid])
    a = objs.object(oid)
    graph = prepare_graph(a['xyz'])
    plan = build_source_plan(objs, cfg.data_seed)[0] if split == 'train' else None
    written = {}
    for target in objs.valid[oid]:
        _, drags, controls = objs.reference(oid, target)
        variants = [None] if split == 'train' else sorted(objs.repair_probabilities)
        for seed in variants:
            name = f'target_{target:04d}.npz' if seed is None else f'seed{seed}/target_{target:04d}.npz'
            dest = out / oid / name
            if dest.exists():
                written[name] = file_sha256(dest)
                continue
            positions = np.empty((len(drags), len(a["xyz"]), 3), np.float64)
            contexts = {}
            for d, drag in enumerate(drags):
                if seed is None:
                    source, change = plan[(oid, target, d)]
                    key = (source, change, d if source == 'gt_perturbed' else None)
                    if key not in contexts:
                        mask = objs.mask(oid, target, source, change, cfg.data_seed, d)
                        contexts[key] = prepare_soft_arap(graph, mask, controls, lam_h, lam_a)
                    context = contexts[key]
                else:
                    if seed not in contexts:
                        contexts[seed] = prepare_soft_arap(graph, a[f'repair{seed}'][target], controls, lam_h, lam_a)
                    context = contexts[seed]
                positions[d] = context.solve(drag).positions
            if not np.isfinite(positions).all():
                raise ArithmeticError(f'Nonfinite comparator-4 output {oid}/{name}')
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + '.tmp')
            with tmp.open('wb') as f:
                np.savez(f, positions=positions)
            tmp.replace(dest)
            written[name] = file_sha256(dest)
    return oid, written


def main():
    from srepair.edit.b_train import EditConfig, open_split
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('split', choices=['train', 'val'])
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--freeze', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--limit', type=int, default=0, help='smoke only: first N objects')
    a = p.parse_args()
    cfg = EditConfig(**json.loads(a.config.read_text()))
    lam_h, lam_a, freeze_sha = read_freeze(a.freeze)
    objs = open_split(cfg, a.split)
    ids = objs.ids[:a.limit] if a.limit else objs.ids
    a.out.mkdir(parents=True, exist_ok=True)
    meta_path = a.out / 'soft_meta.json'
    meta = {'schema': 'srepair_b_soft_arap_v1', 'split': a.split, 'lambda_h': lam_h, 'lambda_a': lam_a,
            'freeze_sha256': freeze_sha, 'data_seed': cfg.data_seed, 'objects': ids,
            'code_sha256': {n: file_sha256(Path(__file__).with_name(n))
                            for n in ('b_soft.py', 'b_data.py', 'c_comparators.py', '_frozen_drag_solver.py')}}
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if {k: v for k, v in old.items() if k != 'files'} != meta:
            raise ValueError('Existing soft outputs were made with different settings')
    jobs = [{'config': cfg.to_dict(), 'split': a.split, 'oid': oid, 'out': str(a.out),
             'lambda_h': lam_h, 'lambda_a': lam_a} for oid in ids]
    files, start = {}, time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, (oid, written) in enumerate(pool.map(_solve_object, jobs), 1):
            files[oid] = written
            print(f'[{a.split} {i}/{len(ids)}] {oid[:8]} files={len(written)} '
                  f'elapsed {time.monotonic() - start:.0f}s', flush=True)
    meta['files'] = files
    tmp = meta_path.with_name(meta_path.name + '.tmp')
    tmp.write_text(json.dumps(meta, indent=2) + '\n')
    tmp.replace(meta_path)
    print(f'DONE {sum(map(len, files.values()))} files in {time.monotonic() - start:.0f}s', flush=True)


if __name__ == '__main__':
    main()
