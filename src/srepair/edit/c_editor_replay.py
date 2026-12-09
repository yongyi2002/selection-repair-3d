"""C's seen-val-only checkpoint replay. Never trains or opens held-out inputs.

Original AWS coordinate arrays were not exported by b_train. This program
compares every saved metric and retains new C raw/clamped arrays; it cannot
claim a coordinate comparison with absent original AWS arrays.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from .b_train import EditConfig, open_split
from .b_networks import EditNet
from .c_comparators import prepare_graph
from .c_metrics import evaluate_drag, aggregate_records

METRIC_TOLERANCE = 1e-5  # Registered before any checkpoint forward.
FROZEN_SOURCE = '1a6454542c22208984288db32b73d6579edff4f5'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def metric_context(points, target, edges):
    """Cache geometry only; target is used for scoring, never network inputs."""
    x, t = np.asarray(points, np.float64), np.asarray(target, bool)
    if not t.any() or t.all():
        raise ValueError('Both scoring regions must be nonempty')
    e = np.unique(np.sort(np.asarray(edges, np.int64), axis=1), axis=0)
    e = e[~t[e[:, 0]] & ~t[e[:, 1]]]
    h = float(np.ptp(x[:, 1]))
    far = (~t) & (cKDTree(x[t]).query(x)[0] > .15 * h)
    old = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)
    return t, far, e, old, np.maximum(old, 1e-8 * h)


def batch_metrics(points, raw, pred, reference, drags, controls, context):
    """Independent batched regional arithmetic; checked against frozen C scorer."""
    t, far, e, old, den = context
    lengths = np.linalg.norm(drags, axis=1)
    rms = lambda a: np.sqrt(np.mean(np.sum(a * a, axis=-1), axis=1))
    err, delta, ref = pred - reference, pred - points, reference - points
    te, be = rms(err[:, t]) / lengths, rms(err[:, ~t]) / lengths
    completion = np.sum(delta[:, t] * ref[:, t], axis=(1, 2)) / np.sum(ref[:, t] ** 2, axis=(1, 2))
    wanted = points[controls][None] + drags[:, None]
    ce, rc = pred[:, controls] - wanted, raw[:, controls] - wanted
    values = {
        'balanced_error': .5 * (te + be), 'target_error': te, 'background_error': be,
        'completion': completion, 'completion_deviation': np.abs(completion - 1),
        'far_background_displacement': rms(delta[:, far]) / lengths if far.any() else np.zeros(len(drags)),
        'local_distortion': np.mean(np.abs(np.linalg.norm(pred[:, e[:, 0]] - pred[:, e[:, 1]], axis=-1) - old) / den, axis=1) if len(e) else np.zeros(len(drags)),
        'control_error': rms(ce) / lengths,
        'control_error_max': np.max(np.linalg.norm(ce, axis=-1), axis=1) / lengths,
        'raw_control_error': rms(rc) / lengths,
        'raw_control_error_max': np.max(np.linalg.norm(rc, axis=-1), axis=1) / lengths,
    }
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError('Nonfinite replay metric')
    return [{k: float(v[i]) for k, v in values.items()} for i in range(len(drags))]


def features(a, mask, drags, controls, soft=None):
    """Separate assembly in the registered 75/78-column order."""
    n = len(a['xyz'])
    lengths = np.linalg.norm(drags, axis=1)
    indicator = np.zeros(n); indicator[controls] = 1
    near = mask[a['neighbors']].mean(1)
    matrices = []
    for i, drag in enumerate(drags):
        parts = [a['xyz'], mask[:, None], near[:, None], np.tile(drag / lengths[i], (n, 1)),
                 np.full((n, 1), lengths[i] / a['height']), indicator[:, None],
                 a['feat_vis'][:, None], a['dino']]
        if soft is not None:
            parts.append((soft[i] - a['xyz']) / lengths[i])
        matrices.append(np.concatenate(parts, axis=1).astype(np.float32))
    return np.stack(matrices)


def selected_runs(root, networks):
    out = []
    for network in networks:
        for seed in (0, 1, 2):
            folder = root / ('stage1' if seed == 0 else 'stage2') / (
                f'{network}_lr3e-4_seed0' if seed == 0 else f'{network}_lr3e-4_20000_seed{seed}')
            out.append((network, seed, folder))
    return out


def run(config, archive_root, output, networks, bound_plan, package_audit, threads=2):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    cfg = EditConfig(**json.loads(Path(config).read_text()))
    plan = json.loads(Path(bound_plan).read_text())
    if plan['plan_sha256'] != '230ab9e9f7d15aa391b26a026533faeb830254a802c19785a59bef3ce02d7caf':
        raise ValueError('Use the unchanged accepted original seen-val input plan')
    for name in ('manifest', 'objects_root', 'reference_root'):
        field = {'objects_root': 'objects', 'reference_root': 'val_references'}.get(name, name)
        if Path(getattr(cfg, field)).resolve() != Path(plan[name]).resolve():
            raise ValueError('Changed replay input path: ' + name)
    if cfg.repair_runs != plan['run_paths']:
        raise ValueError('Changed upstream repair input identities')
    for path, digest in plan['file_bindings'].items():
        if sha(path) != digest:
            raise ValueError('Changed registered input: ' + path)
    objects = open_split(cfg, 'val')
    expected_targets = {o['object_id']: o['valid_targets'] for o in plan['objects']}
    if objects.ids != sorted(expected_targets) or objects.valid != expected_targets:
        raise ValueError('Seen-val IDs/targets differ from accepted source plan')
    if len(objects.ids) != 55 or sum(map(len, objects.valid.values())) != 459:
        raise ValueError('Require exactly original 55 seen-val objects / 459 common-valid targets')
    torch.set_num_threads(threads)
    models, saved, states, rows = {}, {}, {}, {}
    for network, seed, folder in selected_runs(Path(archive_root), networks):
        cp = folder / 'updates_20000/checkpoint.pt'
        state = torch.load(cp, map_location='cpu', weights_only=True)
        assert state['updates'] == 20000 and state['config']['lr'] == .0003
        assert state['config']['network'] == network and state['config']['seed'] == seed
        model = EditNet(78 if network == 'B' else 75, residual=network == 'B')
        model.load_state_dict(state['model'], strict=True); model.eval()
        key = f'{network}_seed{seed}'; models[key] = model; rows[key] = []
        original = json.loads((folder / 'updates_20000/val_rows.json').read_text())
        saved[key] = {(r['object_id'], r['target_id'], r['repair_seed'], r['drag_index']): r['metrics'] for r in original}
        if len(saved[key]) != 22032 or len(original) != 22032:
            raise ValueError('Incomplete/duplicated archived metric conditions')
        states[key] = {'checkpoint_path': str(cp.resolve()), 'checkpoint_sha256': sha(cp), 'network': network,
                       'seed': seed, 'source_commit': FROZEN_SOURCE}
    source = {str(p): sha(p) for p in [Path(__file__), *(Path(__file__).with_name(n) for n in ('b_data.py', 'b_networks.py', 'b_train.py', 'c_metrics.py', 'c_comparators.py'))]}
    registration = {'schema': 'srepair_c_editor_replay_registration_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
                    'checkpoints': states, 'sources': source, 'config_sha256': sha(config), 'objects': objects.ids,
                    'bound_input_plan_sha256': sha(bound_plan), 'input_bindings_verified': len(plan['file_bindings']),
                    'independent_package_audit_sha256': sha(package_audit),
                    'valid_targets': objects.valid, 'metric_absolute_tolerance': METRIC_TOLERANCE,
                    'batched_vs_frozen_metric_tolerance': 1e-12, 'native_sample_tolerance': 0,
                    'coordinate_export': 'Complete new C raw/clamped float64 positions per object and checkpoint',
                    'original_AWS_coordinate_reference_available': False,
                    'original_AWS_coordinate_max_and_RMS': None,
                    'scope': 'Only original seen val; no model training, original test, or new held-out arrays/forward.'}
    write(output / 'REGISTRATION.json', registration)
    errors = {key: {} for key in models}; coordinate_files = {}; checked = 0; native = {}; start = time.perf_counter()
    with torch.inference_mode():
        for i, oid in enumerate(objects.ids):
            a = objects.object(oid); graph = prepare_graph(a['xyz']); targets = objects.valid[oid]
            exports = {k: {'raw': [], 'clamped': []} for k in models}
            for target in targets:
                reference, drags, controls = objects.reference(oid, target)
                lengths = np.linalg.norm(drags, axis=1)
                context = metric_context(a['xyz'], a['gt'][target], graph.e)
                for repair in (0, 1, 2):
                    p = a[f'repair{repair}'][target]
                    soft = None
                    if 'B' in networks:
                        cache = Path(cfg.soft_val) / oid / f'seed{repair}/target_{target:04d}.npz'
                        with np.load(cache, allow_pickle=False) as z:
                            soft = z['positions'].astype(np.float64)
                    inputs = {}
                    for network in networks:
                        s = soft if network == 'B' else None
                        x = features(a, p, drags, controls, s)
                        official = np.stack([objects.features(oid, p, drags[d], controls,
                            None if s is None else (s[d] - a['xyz']) / lengths[d]) for d in range(16)])
                        if not np.array_equal(x, official):
                            raise ValueError('Independent/native input assembly differs')
                        inputs[network] = x
                    for key, model in models.items():
                        x = inputs[states[key]['network']]
                        u = model(torch.from_numpy(x)).double().numpy()
                        if key not in native:
                            again = model(torch.from_numpy(x.copy())).double().numpy()
                            native[key] = {'scope': 'First predeclared val target / repair0, all 16 drags; same-host repeat, not original AWS output',
                                           'maximum_normalized_error': float(np.max(np.abs(u - again))),
                                           'RMS_normalized_error': float(np.sqrt(np.mean((u - again) ** 2)))}
                            assert np.array_equal(u, again)
                        raw = a['xyz'][None] + u * lengths[:, None, None]
                        pred = raw.copy(); pred[:, controls] = a['xyz'][controls][None] + drags[:, None]
                        metrics = batch_metrics(a['xyz'], raw, pred, reference, drags, controls, context)
                        # Every target/repair/model has one check against the frozen scorer.
                        direct = evaluate_drag(a['xyz'], pred[0], reference[0], a['gt'][target], drags[0],
                            edges=graph.e, control_indices=controls, raw_predicted_positions=raw[0])['metrics']
                        assert max(abs(direct[k] - metrics[0][k]) for k in direct) <= 1e-12
                        checked += 1
                        for d, m in enumerate(metrics):
                            old = saved[key][(oid, target, repair, d)]
                            assert set(m) == set(old)
                            for name, value in m.items():
                                err = abs(value - old[name]); stat = errors[key].setdefault(name, [0., 0., 0])
                                stat[0] = max(stat[0], err); stat[1] += err * err; stat[2] += 1
                            rows[key].append({'object_id': oid, 'category': a['meta']['category'], 'target_id': target,
                                'repair_seed': repair, 'editing_seed': states[key]['seed'], 'drag_index': d, 'metrics': m})
                        exports[key]['raw'].append(raw); exports[key]['clamped'].append(pred)
            for key, data in exports.items():
                file = output / 'coordinates' / key / f'{oid}.npz'; file.parent.mkdir(parents=True, exist_ok=True)
                np.savez(file, raw_positions=np.asarray(data['raw']), clamped_positions=np.asarray(data['clamped']),
                    target_ids=np.repeat(np.asarray(targets), 3), repair_seeds=np.tile([0, 1, 2], len(targets)))
                coordinate_files[str(file.relative_to(output))] = sha(file)
            print(json.dumps({'completed_objects': i + 1, 'objects': 55, 'networks': networks,
                              'elapsed_seconds': time.perf_counter() - start}), flush=True)
    summaries = {}
    for key, records in rows.items():
        assert len(records) == 22032
        summary = aggregate_records(records, expected_targets=objects.valid, expected_repair_seeds=(0, 1, 2),
                                    expected_editing_seeds=(states[key]['seed'],))
        comparisons = {k: {'maximum_absolute_error': v[0], 'RMS_error': float(np.sqrt(v[1] / v[2])), 'rows': v[2]}
                       for k, v in errors[key].items()}
        write(output / key / 'val_rows.json', records)
        summaries[key] = {'aggregate': summary, 'metric_comparison_with_archived_AWS': comparisons,
                         'metric_tolerance_passed': all(v['maximum_absolute_error'] <= METRIC_TOLERANCE for v in comparisons.values()),
                         'same_host_repeat': native[key], **states[key]}
    for path, expected in source.items():
        assert sha(path) == expected, 'Replay source changed during execution'
    receipt = {'schema': 'srepair_c_editor_checkpoint_replay_v1', 'complete': True,
               'created_utc': datetime.now(timezone.utc).isoformat(), 'scope': registration['scope'],
               'original_AWS_coordinates_comparison_available': False,
               'strict_original_coordinate_replay_admission': False,
               'original_coordinate_maximum_error': None, 'original_coordinate_RMS_error': None,
               'reason': 'Original AWS raw/clamped coordinate arrays were not saved/provided; metric comparisons do not recover them.',
               'summaries': summaries, 'independent_metric_checks': checked,
               'coordinate_output_files_sha256': coordinate_files,
               'environment': {'torch': torch.__version__, 'numpy': np.__version__, 'python': platform.python_version(),
                               'platform': platform.platform(), 'torch_threads': threads},
               'elapsed_seconds': time.perf_counter() - start}
    write(output / 'RESULT.json', receipt)
    print(json.dumps({'complete': True, 'networks': networks,
        'metric_pass': {k: v['metric_tolerance_passed'] for k, v in summaries.items()},
        'original_coordinate_comparison': 'unavailable'}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True); p.add_argument('--archive-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--networks', choices=('A', 'B'), nargs='+', required=True)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--bound-plan', type=Path, required=True); p.add_argument('--package-audit', type=Path, required=True)
    a = p.parse_args(); run(a.config, a.archive_root, a.output, a.networks, a.bound_plan, a.package_audit, a.threads)


if __name__ == '__main__':
    main()
