"""B's editing-network data: input sources, per-point features and teacher references (revision 4).

Training examples are the valid (object, target, drag) pairs of A's train
references. Each pair gets one soft-mask source drawn with fixed probabilities
(cross-fitted repair 50%, raw click prompt 20%, simulator v2.1 prompt 15%,
perturbed GT 15%) from a generator keyed by (data seed, object, target, drag),
so the plan does not depend on iteration order. Perturbed GT applies one E1
change, chosen uniformly, with the frozen parameters of srepair.model.data.

Every example uses the frozen full-train DINO PCA and feature scale. Fold PCA
is never used here; it only produced the cross-fitted probabilities.

Displacements are expressed in units of the drag length: the network predicts
u with displacement = u * |d|, and references are divided the same way.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from srepair.model.data import stable_seed
from srepair.preprocess.dino_pca import project
from srepair.preprocess.e7_subsets import file_sha256

SOURCES = ('crossfit', 'raw', 'sim', 'gt_perturbed')
SOURCE_PROBS = (0.50, 0.20, 0.15, 0.15)
E1_CHANGES = ('local_noise', 'missed_patch', 'extra_patch')
E1_NOISE_SIGMA = 0.15       # srepair.model.data.ObjectStore.features
E1_PATCH_QUANTILE = 0.2     # srepair.model.data.ObjectStore.features
NEIGHBORS = 16              # same neighborhood size as B02 features
DRAGS = 16
# xyz(3), mask(1), mask 16-NN mean(1), drag direction(3), drag length / height(1),
# control indicator(1), DINO visibility(1), DINO PCA64(64)
BASE_DIM = 75
RESIDUAL_EXTRA = 3          # comparator-4 displacement / |d| for network B


def perturb_gt(gt, xyz, change, rng):
    """One E1 change on a 0/1 GT mask over all points (GT is defined on every point)."""
    p = np.asarray(gt, dtype=np.float64).copy()
    if change == 'local_noise':
        return np.clip(p + rng.normal(0, E1_NOISE_SIGMA, len(p)), 0, 1)
    center = xyz[rng.choice(len(xyz))]
    distances = np.linalg.norm(xyz - center, axis=1)
    patch = distances <= np.quantile(distances, E1_PATCH_QUANTILE)
    p[patch] = 0 if change == 'missed_patch' else 1
    return p


def draw_source(data_seed, oid, target, drag, available=SOURCES):
    """Fixed-probability draw; unavailable sources are redrawn among the available ones."""
    rng = np.random.default_rng(stable_seed(data_seed, 'source', oid, target, drag))
    probs = np.array([p if s in available else 0. for s, p in zip(SOURCES, SOURCE_PROBS)])
    if probs.sum() == 0:
        raise ValueError(f'No input source for {oid}/{target}')
    source = SOURCES[rng.choice(len(SOURCES), p=probs / probs.sum())]
    change = None
    if source == 'gt_perturbed':
        change = E1_CHANGES[np.random.default_rng(stable_seed(data_seed, 'change', oid, target, drag)).integers(3)]
    return source, change


class EditObjects:
    """Read-only access to one split's objects, references and input probabilities."""

    def __init__(self, objects_root, reference_root, pca_npz, feature_scale, ids,
                 crossfit_paths=None, repair_probabilities=None):
        self.objects_root, self.reference_root = Path(objects_root), Path(reference_root)
        with np.load(pca_npz, allow_pickle=False) as z:
            self.pca = z['mean'].copy(), z['components'].copy()
        self.pca_sha256 = file_sha256(pca_npz)
        if not (np.isfinite(feature_scale) and feature_scale > 0):
            raise ValueError('Invalid DINO feature scale')
        self.scale = float(feature_scale)
        self.ids = sorted(ids)
        # Optional {object_id: path} of cross-fitted (out-of-fold) train probabilities.
        self.crossfit_paths = {k: Path(v) for k, v in (crossfit_paths or {}).items()}
        # Optional {repair_seed: run_dir/val/identity} for frozen B02 val inputs.
        self.repair_probabilities = {int(k): Path(v) for k, v in (repair_probabilities or {}).items()}
        self._cache = {}
        self.valid = {}
        for oid in self.ids:
            audit = json.loads((self.reference_root / 'objects' / oid / 'audit.json').read_text())
            self.valid[oid] = [t['target_index'] for t in audit['targets'] if t['valid']]

    def pairs(self):
        return [(oid, t, d) for oid in self.ids for t in self.valid[oid] for d in range(DRAGS)]

    def object(self, oid):
        if oid in self._cache:
            return self._cache[oid]
        f = self.objects_root / oid
        meta = json.loads((f / 'meta.json').read_text())
        xyz = np.load(f / 'points.npy').astype(np.float64)
        feat_vis = np.load(f / 'feat_vis.npy').astype(bool)
        dino = project(np.load(f / 'dino_feat.npy'), feat_vis, *self.pca) / self.scale
        a = {'meta': meta, 'xyz': xyz, 'height': float(np.ptp(xyz[:, 1])), 'feat_vis': feat_vis,
             'dino': dino.astype(np.float32), 'neighbors': cKDTree(xyz).query(xyz, k=NEIGHBORS)[1],
             'gt': np.load(f / 'gt_mask_instance.npy').astype(bool),
             'raw': np.load(f / 'raw_prompt_click_logit.npy').astype(np.float64),
             'sim': np.load(f / 'sim_prompt_click.npy').astype(np.float64)}
        if oid in self.crossfit_paths:
            a['crossfit'] = np.load(self.crossfit_paths[oid], allow_pickle=False).astype(np.float64)
        for seed, folder in self.repair_probabilities.items():
            a[f'repair{seed}'] = np.load(folder / f'{oid}.npy', allow_pickle=False).astype(np.float64)
        for key in ('gt', 'raw', 'sim', 'crossfit', *[f'repair{s}' for s in self.repair_probabilities]):
            if key in a and a[key].shape != (len(meta['instance_targets']), len(xyz)):
                raise ValueError(f'{oid}/{key} has shape {a[key].shape}')
        self._cache[oid] = a
        return a

    def reference(self, oid, target):
        """Absolute reference positions (16, N, 3), drags (16, 3) and control indices."""
        path = self.reference_root / 'objects' / oid / f'target_{target:04d}.npz'
        with np.load(path, allow_pickle=False) as z:
            return z['positions'], z['drags'], z['control_indices']

    def mask(self, oid, target, source, change=None, data_seed=0, drag=None):
        a = self.object(oid)
        if source == 'gt_perturbed':
            rng = np.random.default_rng(stable_seed(data_seed, oid, target, change, drag))
            return perturb_gt(a['gt'][target], a['xyz'], change, rng)
        return a[source][target]

    def features(self, oid, mask, drag, controls, residual=None):
        a = self.object(oid)
        n = len(a['xyz'])
        length = float(np.linalg.norm(drag))
        indicator = np.zeros(n)
        indicator[controls] = 1
        columns = [a['xyz'], mask, mask[a['neighbors']].mean(1),
                   np.broadcast_to(drag / length, (n, 3)), np.full(n, length / a['height']),
                   indicator, a['feat_vis'], a['dino']]
        if residual is not None:
            columns.append(residual)
        x = np.column_stack(columns).astype(np.float32)
        if x.shape[1] != BASE_DIM + (RESIDUAL_EXTRA if residual is not None else 0) or not np.isfinite(x).all():
            raise ValueError('Bad feature matrix')
        return x


def build_source_plan(objects, data_seed):
    """One (source, change) per valid train pair; same plan for every network and editing seed."""
    import hashlib
    plan, counts = {}, {s: 0 for s in SOURCES}
    for oid, target, drag in objects.pairs():
        a = objects.object(oid)
        available = tuple(s for s in SOURCES if s == 'gt_perturbed' or s in a)
        source, change = draw_source(data_seed, oid, target, drag, available)
        plan[(oid, target, drag)] = (source, change)
        counts[source] += 1
    digest = hashlib.sha256(json.dumps(sorted([[*k, *v] for k, v in plan.items()], key=str),
                                       separators=(',', ':')).encode()).hexdigest()
    return plan, {'data_seed': data_seed, 'pairs': len(plan), 'source_counts': counts,
                  'source_probabilities': dict(zip(SOURCES, SOURCE_PROBS)), 'plan_sha256': digest}
