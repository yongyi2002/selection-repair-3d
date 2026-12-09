"""Fixed-budget B training entry, validation-only threshold selection and exports.

Usage: PYTHONPATH=src python -m srepair.model.train --config run.json
Resume: PYTHONPATH=src python -m srepair.model.train --config longer.json --resume-from PRIOR_RUN
Legacy train.py helpers and its original smoke CLI remain available.
"""
import argparse
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch

from srepair.preprocess.e7_subsets import file_sha256, train_ids_sha256
from .configuration import ExperimentConfig
from .data import ObjectStore, prepare_pca, read_manifest, training_rows
from .networks import RepairNet, ResidualRepairNet
from .pointnet2 import PointNet2RepairNet


METRICS = ('iou', 'precision', 'recall')
TRAIN_STATE_FILE = 'train_state.pt'
# A resumed run may change only these keys; everything else must match the prior run.
RESUME_MUTABLE_KEYS = ('steps', 'output', 'log_every')
# Files whose behavior defines the optimization trajectory; they must be unchanged.
RESUME_CODE_FILES = ('configuration.py', 'data.py', 'experiment.py', 'networks.py', 'pointnet2.py')


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def build_model(config):
    input_dim = 9 if config.dino == 'none' else 73
    if config.backbone == 'pointnet2':
        return PointNet2RepairNet(input_dim, config.pn_centroids, config.pn_radii,
                                  config.pn_neighbors, config.head == 'residual')
    width, hidden = 48, 64
    if config.parameter_matched:
        # Match the DINO network by widening the first hidden layer, retaining
        # the same context width and architecture. Difference is below 0.3%.
        reference = parameter_count(RepairNet(73, width, hidden))
        fixed = 2 * hidden ** 2 + 3 * hidden + 1
        width = round((reference - fixed) / (input_dim + 1 + hidden))
    cls = RepairNet if config.head == 'direct' else ResidualRepairNet
    return cls(input_dim=input_dim, width=width, hidden=hidden)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def objective(logits, target, config):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    p = logits.sigmoid()
    dice = 1 - ((2 * (p * target).sum(1) + 1) / (p.sum(1) + target.sum(1) + 1)).mean()
    return config.bce_weight * bce + config.dice_weight * dice


def binary_metrics(mask, target):
    target, mask = np.asarray(target, bool), np.asarray(mask, bool)
    tp = np.count_nonzero(mask & target)
    union, predicted, positive = np.count_nonzero(mask | target), mask.sum(), target.sum()
    # Empty/empty is perfect; empty predictions on a nonempty GT get zero.
    return dict(zip(METRICS, (float(tp / union) if union else 1.,
                             float(tp / predicted) if predicted else float(positive == 0),
                             float(tp / positive) if positive else float(predicted == 0))))


def summarize(records):
    """Targets -> objects -> categories. C owns confidence intervals/statistics."""
    if not records:
        return {'objects': {}, 'categories': {}, 'category_macro': None,
                'n_objects': 0, 'n_targets': 0}
    groups = {}
    for row in records:
        groups.setdefault(row['object_id'], []).append(row)
    objects = {oid: {'category': values[0]['category'], 'seen': values[0]['seen'],
                     'n_targets': len(values),
                     **{k: float(np.mean([v[k] for v in values])) for k in METRICS}}
               for oid, values in groups.items()}
    categories = {}
    for category in sorted({v['category'] for v in objects.values()}):
        values = [v for v in objects.values() if v['category'] == category]
        categories[category] = {'n_objects': len(values),
                                **{k: float(np.mean([v[k] for v in values])) for k in METRICS}}
    return {'objects': objects, 'categories': categories,
            'category_macro': {k: float(np.mean([v[k] for v in categories.values()])) for k in METRICS},
            'n_objects': len(objects), 'n_targets': len(records)}


def score_predictions(store, probabilities, threshold):
    records = []
    cfg = store.config
    for oid in store.ids:
        a = store.object(oid)
        prompts = a['prompts']['real']
        for i, target in enumerate(a['targets']):
            selected = (prompts[i] >= 0.5) & a['vis'][i]
            coverage = float((selected & target.astype(bool)).sum() / target.sum()) if target.sum() else 1.
            mask = probabilities[oid][i] >= threshold
            records.append({'object_id': oid, 'category': store.rows[oid]['category'],
                            'seen': store.rows[oid]['seen'], 'target_index': i,
                            'raw_prompt_target_coverage_at_0.5': coverage,
                            **binary_metrics(mask, target)})
    return {'all': summarize(records),
            'seen': summarize([r for r in records if r['seen']]),
            'unseen': summarize([r for r in records if not r['seen']]),
            'low_coverage': summarize([r for r in records if r['raw_prompt_target_coverage_at_0.5'] <= cfg.coverage_threshold]),
            'targets': records}


def infer(model, store, change='identity'):
    model.eval()
    probabilities, diagnostics = {}, []
    device = next(model.parameters()).device
    with torch.no_grad():
        for oid in store.ids:
            a = store.object(oid)
            values = []
            for start in range(0, len(store.targets[oid]), store.config.batch_size):
                indices = store.targets[oid][start:start + store.config.batch_size]
                features = []
                for i in indices:
                    x, changed = store.features(oid, i, change=change)
                    original, original_prompt = store.features(oid, i)
                    threshold = store.config.binary_threshold
                    vis = a['vis'][i]
                    crossing = (((changed >= threshold) != (original_prompt >= threshold)) & vis)
                    diagnostics.append({'object_id': oid, 'target_index': i,
                                        'binary_threshold_crossing_visible': float(crossing[vis].mean()) if vis.any() else 0.,
                                        'max_input_change': float(np.max(np.abs(x - original)))})
                    features.append(x)
                batch = torch.from_numpy(np.stack(features)).to(device)
                result = model(batch).sigmoid().cpu().numpy().astype('float32')
                if not np.isfinite(result).all():
                    raise RuntimeError('Nonfinite predictions')
                values.extend(result)
            probabilities[oid] = np.stack(values)
    return probabilities, diagnostics


def select_output_threshold(store, probabilities, candidates):
    if store.split != 'val' or any(not r['seen'] for r in store.rows.values()):
        raise ValueError('Threshold selection requires seen val only')
    table = []
    for threshold in sorted(set(candidates)):
        score = score_predictions(store, probabilities, threshold)['all']['category_macro']['iou']
        table.append({'threshold': threshold, 'seen_val_category_macro_iou': score})
    # Prefer 0.5, then the lower threshold on exact ties; no test-dependent choices.
    chosen = max(table, key=lambda r: (r['seen_val_category_macro_iou'],
                                      -abs(r['threshold'] - 0.5), -r['threshold']))
    return chosen['threshold'], table


def export_predictions(output, store, probabilities, config, threshold, change,
                       checkpoint_hash=None):
    folder = Path(output) / store.split / change
    folder.mkdir(parents=True, exist_ok=False)
    objects = {}
    target_key = 'set_targets' if store.protocol == 'text' else 'instance_targets'
    for oid in store.ids:
        np.save(folder / (oid + '.npy'), probabilities[oid], allow_pickle=False)
        objects[oid] = {'category': store.rows[oid]['category'], 'seen': store.rows[oid]['seen'],
                        'shape': list(probabilities[oid].shape),
                        'targets': store.metadata[oid][target_key],
                        'sha256': file_sha256(folder / (oid + '.npy'))}
    write_json(folder / 'config.json', {'format_version': 1, 'dtype': 'float32',
               'values': 'probabilities in [0,1], not thresholded',
               'row_order': f'meta.json/{target_key}', 'point_order': 'points.npy',
               'evaluation_source': 'real', 'protocol': store.protocol,
               'split': store.split, 'transform': change, 'output_threshold': threshold,
               'threshold_selection': 'identity seen val only; frozen for all transforms/splits',
               'checkpoint_sha256': checkpoint_hash, 'config': config.to_dict(), 'objects': objects})
    return folder


def model_code_hashes():
    return {p.name: file_sha256(p) for p in Path(__file__).parent.glob('*.py')}


def load_resume_state(prior, cfg):
    """Validate a completed prior run and return its end-of-training state.

    Resuming is exact: with the same code, host and thread count, a run trained
    for N updates and resumed to M updates matches an uninterrupted M-update run.
    """
    prior = Path(prior).resolve()
    state_file = prior / TRAIN_STATE_FILE
    if not state_file.is_file():
        raise ValueError(f'{state_file} is missing; only runs that saved training state can be resumed')
    if (prior / 'failure.json').exists() or not (prior / 'results.json').is_file():
        raise ValueError('Only a completed prior run can be resumed')
    if Path(cfg.output).resolve() == prior:
        raise ValueError('A resumed run must write to a new output directory')
    old = ExperimentConfig(**json.loads((prior / 'config.json').read_text())).to_dict()
    new = cfg.to_dict()
    changed = sorted(k for k in new if k not in RESUME_MUTABLE_KEYS and new[k] != old[k])
    if changed:
        raise ValueError(f'Resumed config may change only {RESUME_MUTABLE_KEYS}; it differs in {changed}')
    prior_code = json.loads((prior / 'audit.json').read_text())['model_code_sha256']
    current_code = model_code_hashes()
    edited = [name for name in RESUME_CODE_FILES if prior_code.get(name) != current_code.get(name)]
    if edited:
        raise ValueError(f'Model code changed since the prior run: {edited}')
    state = torch.load(state_file, map_location='cpu', weights_only=False)
    if state.get('format_version') != 1:
        raise ValueError('Unsupported training-state format')
    if cfg.steps <= state['steps_completed']:
        raise ValueError(f"steps must exceed the prior run's {state['steps_completed']} updates")
    state['provenance'] = {'run': str(prior), 'steps_completed': state['steps_completed'],
                           'train_state_sha256': file_sha256(state_file),
                           'checkpoint_sha256': file_sha256(prior / 'checkpoint.pt')}
    return state


def run(config, resume_from=None):
    cfg = config.resolved()
    # Validate the prior run before reading data or creating any output.
    resume = load_resume_state(resume_from, cfg) if resume_from is not None else None
    random.seed(cfg.seed)
    np.random.seed(cfg.seed % (2 ** 32))
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.threads)
    if cfg.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    rows = read_manifest(cfg.manifest)
    train_rows = training_rows(cfg, rows)
    val_rows = [r for r in rows if r['split'] == 'val' and r['seen']]
    # Gate all split metadata and simulator flags before creating any artifacts.
    train = ObjectStore(cfg, train_rows, 'train')
    val = ObjectStore(cfg, val_rows, 'val')
    if train.simulator != val.simulator:
        raise ValueError('Train/val simulator provenance mismatch')
    out = Path(cfg.output)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'config.json', cfg.to_dict())
    try:
        pca, pca_audit = prepare_pca(cfg, train_rows, out)
        train.pca = val.pca = pca
        identity = {'manifest_sha256': file_sha256(cfg.manifest),
                    'train_ids_sha256': train_ids_sha256(train.ids),
                    'pca_sha256': file_sha256(out / 'pca.npz') if pca is not None else None,
                    'dino_feature_scale': pca[2] if pca is not None else None}
        if resume is not None and resume['identity'] != identity:
            raise ValueError('Manifest, train subset or PCA differ from the prior run')
        model = build_model(cfg).to(cfg.device)
        optim_cls = torch.optim.Adam if cfg.optimizer == 'adam' else torch.optim.AdamW
        optimizer = optim_cls(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        # Independent RNGs keep object/target schedules identical across E1/E2/E3
        # arms. Mixed source decisions cannot consume the schedule RNG.
        schedule_rng = random.Random(cfg.seed)
        source_rng = random.Random(cfg.seed + 1)
        augmentation_rng = np.random.default_rng(cfg.seed + 2)
        schedule_hash = hashlib.sha256()
        source_counts = {'real': 0, 'sim': 0, 'legacy': 0}
        schedule, trace, start_step, elapsed_before = [], [], 0, 0.
        if resume is not None:
            model.load_state_dict(resume['model'], strict=True)
            optimizer.load_state_dict(resume['optimizer'])
            rng = resume['rng']
            schedule_rng.setstate(rng['schedule'])
            source_rng.setstate(rng['source'])
            augmentation_rng.bit_generator.state = rng['augmentation']
            random.setstate(rng['python'])
            np.random.set_state(rng['numpy'])
            torch.set_rng_state(rng['torch'])
            schedule = [list(keys) for keys in resume['schedule']]
            # Replaying the stored batches reproduces the uninterrupted schedule hash.
            for batch_keys in schedule:
                schedule_hash.update(json.dumps(batch_keys, separators=(',', ':')).encode())
            source_counts = dict(resume['source_counts'])
            trace = list(resume['trace'])
            start_step, elapsed_before = resume['steps_completed'], resume['elapsed_seconds']
        started = time.monotonic() - elapsed_before
        model.train()
        for step in range(start_step, cfg.steps):
            sources = [cfg.source] * cfg.batch_size
            if cfg.source == 'mixed':
                sources = ['real', 'sim'] * (cfg.batch_size // 2)
                source_rng.shuffle(sources)
            xs, ys, batch_keys = [], [], []
            for source in sources:
                oid = schedule_rng.choice(train.ids)
                target = schedule_rng.choice(train.targets[oid])
                x, _ = train.features(oid, target, source, augmentation_rng=augmentation_rng)
                xs.append(x)
                ys.append(train.object(oid)['targets'][target])
                batch_keys.append([oid, target])
                source_counts[source] += 1
            schedule_hash.update(json.dumps(batch_keys, separators=(',', ':')).encode())
            schedule.append(batch_keys)
            x = torch.from_numpy(np.stack(xs)).to(cfg.device)
            y = torch.from_numpy(np.stack(ys)).to(cfg.device)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(x), y, cfg)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError('Nonfinite training gradient')
            optimizer.step()
            if (step + 1) % cfg.log_every == 0 or step + 1 == cfg.steps:
                row = {'step': step + 1, 'loss': float(loss.detach()),
                       'elapsed_seconds': time.monotonic() - started}
                trace.append(row)
                print(json.dumps(row), flush=True)
        # Saved before evaluation so a later run can continue this exact trajectory.
        torch.save({'format_version': 1, 'steps_completed': cfg.steps,
                    'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'rng': {'schedule': schedule_rng.getstate(), 'source': source_rng.getstate(),
                            'augmentation': augmentation_rng.bit_generator.state,
                            'python': random.getstate(), 'numpy': np.random.get_state(),
                            'torch': torch.get_rng_state()},
                    'schedule': schedule, 'source_counts': source_counts, 'trace': trace,
                    'elapsed_seconds': time.monotonic() - started, 'identity': identity},
                   out / TRAIN_STATE_FILE)
        probabilities, diagnostics = infer(model, val)
        threshold, threshold_table = select_output_threshold(val, probabilities, cfg.output_thresholds)
        checkpoint = {'format_version': 1, 'model': model.state_dict(), 'config': cfg.to_dict(),
                      'output_threshold': threshold, 'steps_completed': cfg.steps,
                      **identity}
        torch.save(checkpoint, out / 'checkpoint.pt')
        checkpoint_hash = file_sha256(out / 'checkpoint.pt')
        evaluations = {}
        for change in cfg.transforms:
            if change != 'identity':
                probabilities, diagnostics = infer(model, val, change)
            report = score_predictions(val, probabilities, threshold)
            report['input_diagnostics'] = diagnostics
            folder = export_predictions(out, val, probabilities, cfg, threshold, change, checkpoint_hash)
            write_json(folder / 'metrics.json', report)
            evaluations[change] = {k: v for k, v in report.items() if k not in ('targets', 'input_diagnostics')}
        try:
            commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
            dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True))
        except (OSError, subprocess.SubprocessError):
            commit, dirty = 'unknown', True
        code_hashes = model_code_hashes()
        audit = {'created_utc': datetime.now(timezone.utc).isoformat(), 'commit': commit,
                 'working_tree_dirty': dirty, 'model_code_sha256': code_hashes,
                 'manifest_sha256': file_sha256(cfg.manifest), 'train_ids': train.ids,
                 'val_ids': val.ids, 'train_ids_sha256': train_ids_sha256(train.ids),
                 'subset_file_sha256': file_sha256(cfg.train_ids['file']) if cfg.train_ids else None,
                 'sample_schedule_sha256': schedule_hash.hexdigest(),
                 'source_counts': source_counts, 'updates': cfg.steps,
                 'parameters': parameter_count(model), 'train_files_sha256': train.hashes,
                 'val_files_sha256': val.hashes, 'test_arrays_read': False,
                 'simulator': train.simulator, 'val_simulator': val.simulator,
                 'pca': pca_audit, 'torch_version': torch.__version__, 'numpy_version': np.__version__}
        if resume is not None:
            audit['resumed_from'] = resume['provenance']
        write_json(out / 'audit.json', audit)
        result = {'status': 'complete', 'trace': trace, 'output_threshold': threshold,
                  'threshold_selection': threshold_table, 'evaluation': evaluations,
                  'parameters': audit['parameters'], 'elapsed_seconds': time.monotonic() - started}
        if resume is not None:
            result['resumed_from'] = resume['provenance']
        write_json(out / 'results.json', result)
        return result
    except Exception as error:
        write_json(out / 'failure.json', {'type': type(error).__name__, 'message': str(error)})
        raise
    finally:
        train._cache.clear()
        val._cache.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume-from', type=Path, default=None,
                        help='completed run directory to continue; writes a new output directory')
    args = parser.parse_args()
    run(ExperimentConfig(**json.loads(args.config.read_text())), resume_from=args.resume_from)


if __name__ == '__main__':
    main()
