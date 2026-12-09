"""Train editing network A or B on train references; score on seen val with C's metrics.

Usage (repository root, PYTHONPATH=src):
  python -m srepair.edit.b_train --config RUN.json

Revision 4 gates: a real run (no smoke limits) refuses to start unless
`heldout_freeze` names A's frozen held-out record, and network B additionally
requires C's lambda FREEZE.json and matching precomputed comparator-4 outputs.
Smoke runs set `train_limit`/`val_limit` and are labeled as such.
Existing outputs are never overwritten.
"""
import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import subprocess
import time

import numpy as np
import torch

from srepair.edit.b_data import BASE_DIM, DRAGS, RESIDUAL_EXTRA, EditObjects, build_source_plan
from srepair.edit.b_networks import EditNet, balanced_loss, clamp_controls, guard_terms
from srepair.preprocess.e7_subsets import file_sha256

REPAIR_SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class EditConfig:
    network: str                 # 'A' (direct) or 'B' (residual over comparator 4)
    manifest: str
    objects: str
    train_references: str
    val_references: str
    crossfit_index: str          # B's oof_index.json
    base_run: str                # frozen B02 seed-0 run: full-train PCA and feature scale
    repair_runs: dict            # {"0": run, "1": run, "2": run}: frozen B02 val inputs
    output: str
    seed: int = 0
    data_seed: int = 0
    lr: float = 1e-3
    steps: int = 10000
    batch_size: int = 4
    threads: int = 4
    log_every: int = 500
    lambda_freeze: str | None = None   # C's FREEZE.json (network B)
    soft_train: str | None = None      # b_soft train output (network B)
    soft_val: str | None = None        # b_soft val output (network B)
    heldout_freeze: str | None = None  # A's frozen held-out record; required for real runs
    train_limit: int = 0               # smoke only
    val_limit: int = 0                 # smoke only
    evaluate: bool = True
    # Earlier update counts saved and scored from the same run. With a fixed seed,
    # sampling schedule and constant learning rate, the state after k updates of a
    # longer run equals a k-update run, so the 10,000/20,000 grid needs one run per lr.
    snapshots: list = field(default_factory=list)
    # Revision 5: weights of the local-distortion (alpha) and completion (beta)
    # loss terms. Zero leaves the revision-4 training path unchanged: the terms
    # are not computed at all.
    alpha: float = 0.0
    beta: float = 0.0
    # Revision 5: save raw and clamped seen-val coordinates next to val_rows.json.
    save_coordinates: bool = False

    def __post_init__(self):
        if self.network not in ('A', 'B'):
            raise ValueError('network must be A or B')
        for k in ('steps', 'batch_size', 'threads', 'log_every'):
            if type(getattr(self, k)) is not int or getattr(self, k) < 1:
                raise ValueError(f'{k} must be a positive integer')
        if not self.lr > 0:
            raise ValueError('lr must be positive')
        for k in ('alpha', 'beta'):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v < 0:
                raise ValueError(f'{k} must be a finite non-negative number')
        if any(type(k) is not int or not 0 < k < self.steps for k in self.snapshots):
            raise ValueError('snapshots must be update counts below steps')
        if set(map(str, self.repair_runs)) != {'0', '1', '2'}:
            raise ValueError('repair_runs must name frozen B02 seeds 0, 1 and 2')

    @property
    def smoke(self):
        return bool(self.train_limit or self.val_limit)

    def to_dict(self):
        return asdict(self)


def _manifest_ids(cfg, split):
    rows = json.loads(Path(cfg.manifest).read_text())['objects']
    return sorted(r['object_id'] for r in rows if r['split'] == split and r['seen'])


def open_split(cfg, split, ids=None):
    base = Path(cfg.base_run)
    pca = json.loads((base / 'pca.json').read_text())
    state = torch.load(base / 'checkpoint.pt', map_location='cpu', weights_only=True)
    if file_sha256(base / 'pca.npz') != state['pca_sha256'] or pca['feature_scale'] != state['dino_feature_scale']:
        raise ValueError('Frozen PCA/scale do not match the base checkpoint')
    if split == 'train':
        index = json.loads(Path(cfg.crossfit_index).read_text())
        root = Path(cfg.crossfit_index).parent
        crossfit = {oid: root / v['path'] for oid, v in index['objects'].items()}
        all_ids = _manifest_ids(cfg, 'train')
        if set(crossfit) != set(all_ids):
            raise ValueError('Cross-fit coverage differs from the train split')
        ids = ids or (all_ids[:cfg.train_limit] if cfg.train_limit else all_ids)
        return EditObjects(cfg.objects, cfg.train_references, base / 'pca.npz', state['dino_feature_scale'],
                           ids, crossfit_paths=crossfit)
    if split == 'val':
        all_ids = _manifest_ids(cfg, 'val')
        ids = ids or (all_ids[:cfg.val_limit] if cfg.val_limit else all_ids)
        runs = {int(s): Path(r) / 'val' / 'identity' for s, r in cfg.repair_runs.items()}
        return EditObjects(cfg.objects, cfg.val_references, base / 'pca.npz', state['dino_feature_scale'],
                           ids, repair_probabilities=runs)
    raise ValueError('Editing networks use train and seen val only')


def _soft(root, oid, name):
    with np.load(Path(root) / oid / name, allow_pickle=False) as z:
        return z['positions'].astype(np.float64)


def check_gates(cfg):
    """Revision-4 stage-2 gates for real (non-smoke) runs."""
    gates = {}
    if cfg.network == 'B':
        from srepair.edit.b_soft import read_freeze
        if not (cfg.lambda_freeze and cfg.soft_train and cfg.soft_val):
            raise ValueError('Network B needs lambda_freeze, soft_train and soft_val')
        lam_h, lam_a, sha = read_freeze(cfg.lambda_freeze)
        for root in (cfg.soft_train, cfg.soft_val):
            meta = json.loads((Path(root) / 'soft_meta.json').read_text())
            if (meta['lambda_h'], meta['lambda_a'], meta['freeze_sha256'], meta['data_seed']) != (lam_h, lam_a, sha, cfg.data_seed):
                raise ValueError(f'{root} was not built with the frozen lambda and this data seed')
        gates.update(lambda_h=lam_h, lambda_a=lam_a, lambda_freeze_sha256=sha)
    if not cfg.smoke:
        if not cfg.heldout_freeze or not Path(cfg.heldout_freeze).is_file():
            raise ValueError('Stage 2: the held-out list must be frozen before editing-network training')
        gates['heldout_freeze_sha256'] = file_sha256(cfg.heldout_freeze)
    return gates


def example(objs, oid, target, drag, mask, residual_positions=None):
    a = objs.object(oid)
    ref, drags, controls = objs.reference(oid, target)
    d = drags[drag]
    length = float(np.linalg.norm(d))
    residual = None if residual_positions is None else (residual_positions - a['xyz']) / length
    x = objs.features(oid, mask, d, controls, residual)
    u_ref = (ref[drag] - a['xyz']) / length
    return x, u_ref.astype(np.float32), a['gt'][target], controls, (d / length).astype(np.float32), length


def train(cfg, model, out, on_snapshot=None, shared=None):
    objs = open_split(cfg, 'train')
    plan, plan_info = build_source_plan(objs, cfg.data_seed)
    if shared is not None:
        shared['plan'] = plan_info
    ids = [oid for oid in objs.ids if objs.valid[oid]]
    schedule_rng = random.Random(cfg.seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=0.0)
    trace, used, start = [], {s: 0 for s in plan_info['source_counts']}, time.monotonic()
    guards = bool(cfg.alpha or cfg.beta)
    graphs = {}
    model.train()
    for step in range(cfg.steps):
        batch, batch_ids = [], []
        for _ in range(cfg.batch_size):
            oid = schedule_rng.choice(ids)
            target = schedule_rng.choice(objs.valid[oid])
            drag = schedule_rng.randrange(DRAGS)
            source, change = plan[(oid, target, drag)]
            used[source] += 1
            mask = objs.mask(oid, target, source, change, cfg.data_seed, drag)
            soft = _soft(cfg.soft_train, oid, f'target_{target:04d}.npz')[drag] if cfg.network == 'B' else None
            batch.append(example(objs, oid, target, drag, mask, soft))
            batch_ids.append((oid, target))
        x = torch.from_numpy(np.stack([b[0] for b in batch]))
        u_ref = torch.from_numpy(np.stack([b[1] for b in batch]))
        gt = torch.from_numpy(np.stack([b[2] for b in batch]))
        u = clamp_controls(model(x), [torch.from_numpy(b[3]) for b in batch],
                           [torch.from_numpy(b[4]) for b in batch])
        loss = balanced_loss(u, u_ref, gt)
        if guards:
            from srepair.edit.c_comparators import prepare_graph
            rest, edges, floors = [], [], []
            for oid, _ in batch_ids:
                a = objs.object(oid)
                if oid not in graphs:
                    graphs[oid] = torch.from_numpy(np.ascontiguousarray(prepare_graph(a['xyz']).e, dtype=np.int64))
                rest.append(torch.from_numpy(a['xyz'].astype(np.float32)))
                edges.append(graphs[oid])
                floors.append(1e-8 * a['height'])
            e_term, k_term = guard_terms(u, u_ref, gt, torch.stack(rest),
                                         torch.tensor([b[5] for b in batch], dtype=torch.float32),
                                         edges, torch.tensor(floors, dtype=torch.float32))
            loss = loss + cfg.alpha * e_term.mean() + cfg.beta * k_term.mean()
        optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss')
        loss.backward()
        optimizer.step()
        if (step + 1) % cfg.log_every == 0 or step + 1 == cfg.steps:
            row = {'step': step + 1, 'loss': float(loss), 'elapsed_seconds': time.monotonic() - start}
            trace.append(row)
            print(json.dumps(row), flush=True)
        if step + 1 in cfg.snapshots and on_snapshot is not None:
            on_snapshot(step + 1)
            model.train()
    return {'trace': trace, 'plan': plan_info, 'sampled_sources': used,
            'train_objects': len(ids), 'train_seconds': time.monotonic() - start}


@torch.no_grad()
def evaluate(cfg, model, out, folder=None):
    from srepair.edit.c_comparators import prepare_graph
    from srepair.edit.c_metrics import aggregate_records, evaluate_drag
    objs = open_split(cfg, 'val')
    model.eval()
    rows, timing, start = [], [], time.monotonic()
    expected = {oid: objs.valid[oid] for oid in objs.ids}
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
                t0 = time.perf_counter()
                u_raw = model(torch.from_numpy(np.stack(xs))).double().numpy()
                timing.append((time.perf_counter() - t0) / DRAGS)
                raw = a['xyz'][None] + u_raw * lengths[:, None, None]
                preds = []
                for d in range(DRAGS):
                    pred = raw[d].copy()
                    pred[controls] = a['xyz'][controls] + drags[d]
                    preds.append(pred)
                    scored = evaluate_drag(a['xyz'], pred, ref[d], a['gt'][target], drags[d], edges=graph.e,
                                           control_indices=controls, raw_predicted_positions=raw[d],
                                           object_height=a['height'])
                    rows.append({'object_id': oid, 'category': category, 'target_id': target,
                                 'repair_seed': seed, 'editing_seed': cfg.seed, 'drag_index': d,
                                 'metrics': scored['metrics']})
                if cfg.save_coordinates:
                    raws.append(raw)
                    clamped.append(np.stack(preds))
                    t_ids.append(target)
                    r_ids.append(seed)
        if cfg.save_coordinates and raws:
            coords = Path(folder) / 'coordinates'
            coords.mkdir(exist_ok=True)
            np.savez(coords / f'{oid}.npz', raw_positions=np.stack(raws), clamped_positions=np.stack(clamped),
                     target_ids=np.asarray(t_ids, np.int64), repair_seeds=np.asarray(r_ids, np.int64),
                     editing_seed=np.int64(cfg.seed), drag_indices=np.arange(DRAGS, dtype=np.int64))
        print(f'[val] {oid[:8]} rows={len(rows)} elapsed {time.monotonic() - start:.0f}s', flush=True)
    summary = aggregate_records(rows, expected_repair_seeds=REPAIR_SEEDS, expected_editing_seeds=(cfg.seed,),
                                expected_targets=expected)
    return rows, {'aggregate': summary, 'forward_seconds_per_drag_median': float(np.median(timing)),
                  'forward_note': 'network forward only, batch of 16 drags, CPU; network B excludes its soft-ARAP stage',
                  'val_objects': len(objs.ids), 'eval_seconds': time.monotonic() - start}


def code_hashes():
    here = Path(__file__).parent
    names = ['b_data.py', 'b_networks.py', 'b_train.py', 'b_soft.py', 'c_metrics.py', 'c_comparators.py']
    files = {n: file_sha256(here / n) for n in names}
    files['model/pointnet2.py'] = file_sha256(here.parent / 'model' / 'pointnet2.py')
    return files


def run(cfg):
    out = Path(cfg.output)
    gates = check_gates(cfg)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    torch.set_num_threads(cfg.threads)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(cfg.to_dict(), indent=2) + '\n')
    model = EditNet(BASE_DIM + (RESIDUAL_EXTRA if cfg.network == 'B' else 0), residual=cfg.network == 'B')
    result = {'smoke': cfg.smoke, 'gates': gates, 'parameters': sum(p.numel() for p in model.parameters()),
              'updates': {}}

    def save_and_score(updates):
        folder = out / f'updates_{updates}'
        folder.mkdir()
        torch.save({'format_version': 1, 'model': model.state_dict(), 'config': cfg.to_dict(),
                    'updates': updates, 'gates': gates,
                    'plan_sha256': shared['plan']['plan_sha256']}, folder / 'checkpoint.pt')
        entry = {'checkpoint_sha256': file_sha256(folder / 'checkpoint.pt')}
        if cfg.evaluate:
            rows, summary = evaluate(cfg, model, out, folder)
            (folder / 'val_rows.json').write_text(json.dumps(rows) + '\n')
            entry.update(val_rows_sha256=file_sha256(folder / 'val_rows.json'), val=summary)
            print(json.dumps({'updates': updates,
                              'balanced_error': summary['aggregate']['mean']['balanced_error']}), flush=True)
        result['updates'][str(updates)] = entry

    shared = {}
    result.update(train(cfg, model, out, save_and_score, shared))
    save_and_score(cfg.steps)
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = 'unknown', True
    result['audit'] = {'created_utc': datetime.now(timezone.utc).isoformat(), 'commit': commit,
                       'working_tree_dirty': dirty, 'code_sha256': code_hashes(),
                       'crossfit_index_sha256': file_sha256(cfg.crossfit_index),
                       'train_reference_files_sha256': file_sha256(Path(cfg.train_references) / 'FILES_SHA256.json'),
                       'val_reference_files_sha256': file_sha256(Path(cfg.val_references) / 'FILES_SHA256.json'),
                       'pca_sha256': file_sha256(Path(cfg.base_run) / 'pca.npz'),
                       'torch_version': torch.__version__, 'numpy_version': np.__version__,
                       'host': {'platform': platform.platform(), 'machine': platform.machine(),
                                'python': platform.python_version(), 'torch_threads': torch.get_num_threads()},
                       'test_or_heldout_read': False}
    (out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', type=Path, required=True)
    a = p.parse_args()
    run(EditConfig(**json.loads(a.config.read_text())))


if __name__ == '__main__':
    main()
