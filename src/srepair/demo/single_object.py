"""Single-object inference on a frozen B checkpoint, without ground truth.

This is a wrapper layer for the demo and for live validation. It does not
change any frozen code under ``srepair.model``. Feature construction and the
forward pass are the batch code itself: the object is placed in a minimal
``ObjectStore`` cache and ``srepair.model.experiment.infer`` is called, so the
representation, neighborhood statistics, DINO projection and scale, batching
and point order are identical to ``srepair.model.predict``.

What is frozen and reused from the checkpoint: model weights, configuration,
training-only PCA and feature scale (hash-checked as in ``predict.py``), and
the output threshold selected on seen val. Nothing is refit.

Inputs for one object with ``n`` points and ``t`` prompts (targets):

- ``points``: (n, 3) coordinates in the dataset's normalized frame.
- ``feat_vis``: (n,) 0/1 visibility of image features.
- ``prompts``: (t, n) prompt probabilities in [0, 1], zero outside ``vis``.
- ``vis``: (t, n) 0/1 prompt visibility. Required for click; text uses
  ``feat_vis`` for every target, as in training.
- ``dino_feat``: (n, 384) raw DINO features. Required when the checkpoint uses
  DINO; must be zero at points where ``feat_vis`` is 0.

Batch equivalence holds when all targets of an object are passed together in
their original order, because ``infer`` batches targets by the configured
batch size. Passing a single target is allowed; results may then differ from
the batch output by floating-point rounding.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from srepair.preprocess.dino_pca import project
from srepair.preprocess.e7_subsets import file_sha256
from srepair.model.configuration import ExperimentConfig
from srepair.model.data import ObjectStore, stable_seed
from srepair.model.experiment import build_model, infer

DEMO_OBJECT_ID = 'demo_object'


def _check(name, value, shape, binary=False, probability=False):
    value = np.asarray(value)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f'{name}: expected shape {shape} with finite values, got {value.shape}')
    if binary and not np.isin(value, [0, 1]).all():
        raise ValueError(f'{name}: values must be 0 or 1')
    if probability and np.any((value < 0) | (value > 1)):
        raise ValueError(f'{name}: values must lie in [0, 1]')
    return value


class FrozenRepairModel:
    """A frozen checkpoint ready for one-object-at-a-time inference."""

    def __init__(self, checkpoint, device='cpu'):
        self.checkpoint = Path(checkpoint)
        state = torch.load(self.checkpoint, map_location='cpu', weights_only=True)
        if state.get('format_version') != 1:
            raise ValueError('Use a checkpoint from the unified B training entry')
        # Paths in the saved config point at the training host; they are not used here.
        self.config = replace(ExperimentConfig(**state['config']), device=device)
        self.threshold = state['output_threshold']
        self.checkpoint_sha256 = file_sha256(self.checkpoint)
        self.pca = None
        if self.config.dino != 'none':
            # Same checks as srepair.model.predict.
            pca_file = self.checkpoint.parent / 'pca.npz'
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
                self.pca = values['mean'].copy(), values['components'].copy(), scale
        self.model = build_model(self.config).to(device)
        self.model.load_state_dict(state['model'], strict=True)
        self.model.eval()
        torch.set_num_threads(self.config.threads)

    @property
    def protocol(self):
        return self.config.protocol

    def describe(self):
        cfg = self.config
        return {'checkpoint_sha256': self.checkpoint_sha256, 'protocol': cfg.protocol,
                'backbone': cfg.backbone, 'representation': cfg.representation, 'dino': cfg.dino,
                'seed': cfg.seed, 'steps': cfg.steps, 'output_threshold': self.threshold}

    def _object_cache(self, points, feat_vis, prompts, vis, dino_feat, object_id):
        """Build the dict that ObjectStore.object would cache, without targets."""
        cfg = self.config
        n = cfg.points
        xyz = _check('points', points, (n, 3)).astype('float32')
        feat_vis = _check('feat_vis', feat_vis, (n,), binary=True).astype(bool)
        prompts = _check('prompts', prompts, (len(np.asarray(prompts)), n), probability=True)
        t = len(prompts)
        if t == 0:
            raise ValueError('prompts: at least one target is required')
        if cfg.protocol == 'text':
            if vis is not None:
                raise ValueError('vis: the text protocol uses feat_vis for every target')
            vis = np.broadcast_to(feat_vis, (t, n))
        else:
            if vis is None:
                raise ValueError('vis: required for the click protocol')
            vis = _check('vis', vis, (t, n), binary=True).astype(bool)
            if np.any(vis & ~feat_vis):
                raise ValueError('vis: click visibility must be a subset of feature visibility')
        if np.any(prompts[~vis] != 0):
            raise ValueError('prompts: values outside protocol visibility must be 0')
        neighbors = cKDTree(xyz).query(xyz, k=min(cfg.neighbors, n))[1]
        if neighbors.ndim == 1:
            neighbors = neighbors[:, None]
        dino = None
        if cfg.dino != 'none':
            if dino_feat is None:
                raise ValueError('dino_feat: required by this checkpoint')
            features = _check('dino_feat', dino_feat, (n, 384))
            if np.any(features[~feat_vis] != 0):
                raise ValueError('dino_feat: invisible DINO features must be zero')
            mean, components, scale = self.pca
            dino = project(features, feat_vis, mean, components) / scale
            if cfg.dino == 'shuffled':
                visible = np.flatnonzero(feat_vis)
                order = np.random.default_rng(stable_seed(cfg.seed, object_id, 'dino')).permutation(visible)
                dino[visible] = dino[order].copy()
        return {'xyz': xyz, 'feat_vis': feat_vis, 'vis': vis, 'targets': None,
                'prompts': {'real': prompts}, 'neighbors': neighbors, 'dino': dino}

    def predict(self, points, feat_vis, prompts, vis=None, dino_feat=None, object_id=DEMO_OBJECT_ID):
        """Return probabilities (t, n), masks at the frozen threshold, and timings in seconds.

        ``object_id`` only matters for shuffled-DINO checkpoints, whose
        permutation is seeded by the object ID exactly as in training.
        """
        start = time.perf_counter()
        cache = self._object_cache(points, feat_vis, prompts, vis, dino_feat, object_id)
        prepared = time.perf_counter()
        # Minimal store: ObjectStore.object returns the cached dict, and
        # ObjectStore.features builds inputs exactly as in batch inference.
        store = ObjectStore.__new__(ObjectStore)
        store.config, store.split, store.protocol = self.config, 'demo', self.config.protocol
        store.rows, store.ids = {object_id: {}}, [object_id]
        store.targets = {object_id: list(range(len(cache['vis'])))}
        store._cache = {object_id: cache}
        probabilities, _ = infer(self.model, store, 'identity')
        done = time.perf_counter()
        probabilities = probabilities[object_id]
        return {'probabilities': probabilities, 'masks': probabilities >= self.threshold,
                'threshold': self.threshold,
                'seconds': {'prepare': prepared - start, 'model': done - prepared}}


def load_cached_object(objects_root, object_id, protocol):
    """Read one cached val object's model inputs; ground truth is never read.

    Accepts only objects whose metadata says ``split: val``, so the demo cannot
    touch the held-out test split, train objects or objects without a split.
    """
    folder = Path(objects_root) / object_id
    meta = json.loads((folder / 'meta.json').read_text())
    if meta.get('split') != 'val':
        raise ValueError(f"Demo inputs must come from the val split, got split={meta.get('split')!r}")
    arrays = {'points': np.load(folder / 'points.npy', allow_pickle=False),
              'feat_vis': np.load(folder / 'feat_vis.npy', allow_pickle=False),
              'prompts': np.load(folder / f'raw_prompt_{protocol}_logit.npy', allow_pickle=False)}
    if protocol == 'click':
        arrays['vis'] = np.load(folder / 'prompt_vis_click.npy', allow_pickle=False)
    dino = folder / 'dino_feat.npy'
    if dino.exists():
        arrays['dino_feat'] = np.load(dino, allow_pickle=False)
    return arrays, meta


def check_against_batch(checkpoint, run_dir, objects_root, device='cpu'):
    """Compare single-object output with the saved batch identity predictions on val."""
    model = FrozenRepairModel(checkpoint, device)
    folder = Path(run_dir) / 'val' / 'identity'
    saved = json.loads((folder / 'config.json').read_text())
    if saved['checkpoint_sha256'] not in (None, model.checkpoint_sha256):
        raise ValueError('Saved predictions come from a different checkpoint')
    report = []
    for oid in sorted(saved['objects']):
        arrays, _ = load_cached_object(objects_root, oid, model.protocol)
        if model.config.dino == 'none':
            arrays.pop('dino_feat', None)
        result = model.predict(**arrays, object_id=oid)
        batch = np.load(folder / f'{oid}.npy', allow_pickle=False)
        report.append({'object_id': oid, 'targets': len(batch),
                       'bitwise_equal': bool(np.array_equal(result['probabilities'], batch)),
                       'max_abs_diff': float(np.max(np.abs(result['probabilities'] - batch))),
                       'seconds': result['seconds']})
    return {'model': model.describe(), 'objects': len(report),
            'all_bitwise_equal': all(r['bitwise_equal'] for r in report),
            'max_abs_diff': max(r['max_abs_diff'] for r in report), 'per_object': report}


def main():
    parser = argparse.ArgumentParser(description='Check single-object inference against saved batch predictions.')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, help='Run directory with val/identity; defaults to the checkpoint folder')
    parser.add_argument('--objects', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, help='Optional JSON report path')
    args = parser.parse_args()
    report = check_against_batch(args.checkpoint, args.run_dir or args.checkpoint.parent, args.objects, args.device)
    summary = {k: v for k, v in report.items() if k != 'per_object'}
    model_s = [r['seconds']['model'] for r in report['per_object']]
    prep_s = [r['seconds']['prepare'] for r in report['per_object']]
    summary['median_seconds'] = {'prepare': float(np.median(prep_s)), 'model': float(np.median(model_s))}
    print(json.dumps(summary, indent=1))
    if args.output:
        args.output.write_text(json.dumps({**report, 'median_seconds': summary['median_seconds']}, indent=1) + '\n')
    if not report['all_bitwise_equal']:
        raise SystemExit('Single-object output differs from batch predictions')


if __name__ == '__main__':
    main()
