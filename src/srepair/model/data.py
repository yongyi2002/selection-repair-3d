"""Protocol-aware data access, subset/PCA provenance and shared feature construction."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial import cKDTree

from srepair.preprocess.dino_pca import pca_fit, project
from srepair.preprocess.e7_subsets import file_sha256, train_ids_sha256
from .representations import binarize, random_monotone_augment, rank_normalize, raw, transform


def stable_seed(seed, *parts):
    digest = hashlib.sha256(json.dumps([seed, *parts], ensure_ascii=False).encode()).digest()
    return int.from_bytes(digest[:8], 'big')


def read_manifest(path):
    rows = json.loads(Path(path).read_text())['objects']
    ids, category_seen = set(), {}
    for row in rows:
        oid = row['object_id']
        if not isinstance(oid, str) or not oid or Path(oid).name != oid or oid in ('.', '..'):
            raise ValueError('object_id must be a single safe path component')
        if oid in ids:
            raise ValueError('Duplicate object_id in manifest')
        ids.add(oid)
        if type(row['seen']) is not bool or row['split'] not in ('train', 'val', 'test'):
            raise ValueError('Invalid split/seen metadata')
        if not row['seen'] and row['split'] != 'test':
            raise ValueError('Unseen categories may only appear in test')
        old = category_seen.setdefault(row['category'], row['seen'])
        if old != row['seen']:
            raise ValueError('A category cannot be both seen and unseen')
    return sorted(rows, key=lambda r: r['object_id'])


def training_rows(config, rows):
    eligible = [r for r in rows if r['split'] == 'train' and r['seen']]
    if config.train_ids:
        selection = json.loads(Path(config.train_ids['file']).read_text())
        if selection['manifest_sha256'] != file_sha256(config.manifest):
            raise ValueError('Subset manifest hash mismatch')
        key = config.train_ids['key']
        if not isinstance(selection.get('train_ids_sha256'), dict) or key not in selection['train_ids_sha256']:
            raise ValueError('Subset train_ids_sha256 entry is required')
        ids = selection['subsets'][key]
        digest = train_ids_sha256(ids)
        if not ids or selection['train_ids_sha256'][key] != digest:
            raise ValueError('Subset ID hash mismatch or empty subset')
        lookup = {r['object_id']: r for r in eligible}
        if not set(ids) <= lookup.keys():
            raise ValueError('Subset contains nontrain/unseen/unknown objects')
        eligible = [lookup[oid] for oid in sorted(ids)]
    if not eligible:
        raise ValueError('Empty training set')
    return eligible


def fit_feature_scale(rows, root, mean, components):
    """Population std of projected PC1 over all visible matching train points.

    Projection follows A's float32 project() contract. Accumulation uses float64
    and a parallel-variance update, so objects are weighted by visible point
    count rather than being averaged equally. One scalar scales all 64 PCs.
    """
    count, average, m2 = 0, 0.0, 0.0
    for row in sorted(rows, key=lambda r: r['object_id']):
        if row['split'] != 'train' or not row['seen']:
            raise ValueError('Feature scale may only fit seen train objects')
        folder = Path(root) / row['object_id']
        meta = json.loads((folder / 'meta.json').read_text())
        if any(meta[k] != row[k] for k in ('object_id', 'category', 'split', 'seen')):
            raise ValueError('Feature scale manifest/meta mismatch')
        features = np.load(folder / 'dino_feat.npy', allow_pickle=False)
        visible = np.load(folder / 'feat_vis.npy', allow_pickle=False)
        pc1 = project(features, visible, mean, components)[visible.astype(bool), 0].astype('float64')
        if not len(pc1):
            continue
        n = len(pc1)
        local_mean = float(pc1.mean())
        delta = local_mean - average
        m2 += float(np.square(pc1 - local_mean).sum()) + delta ** 2 * count * n / (count + n)
        average += delta * n / (count + n)
        count += n
    scale = float(np.sqrt(m2 / count)) if count else float('nan')
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Feature scale must be finite and positive; PC1 has no visible train variance')
    return scale, count


def prepare_pca(config, rows, output):
    if config.dino == 'none':
        return None, None
    if config.pca:
        path = Path(config.pca)
        audit = json.loads(path.with_suffix('.json').read_text())
        if audit.get('centered') is not True or audit.get('whiten') is not False:
            raise ValueError('PCA must be centered and unwhitened')
        if audit.get('pca_sha256') != file_sha256(path):
            raise ValueError('PCA artifact hash mismatch')
        audit['source_pca_sha256'] = audit['pca_sha256']
        if audit.get('train_ids_sha256') != train_ids_sha256([r['object_id'] for r in rows]):
            raise ValueError('PCA was not fitted on the exact training subset')
        if audit.get('manifest_sha256') != file_sha256(config.manifest):
            raise ValueError('PCA manifest mismatch')
        for r in rows:
            for name in ('dino_feat', 'feat_vis'):
                if audit.get(name + '_sha256', {}).get(r['object_id']) != file_sha256(
                        Path(config.objects) / r['object_id'] / (name + '.npy')):
                    raise ValueError('PCA training input hash mismatch')
        with np.load(path, allow_pickle=False) as values:
            mean, components = values['mean'].copy(), values['components'].copy()
    else:
        mean, components, audit = pca_fit(rows, Path(config.objects))
        audit['manifest_sha256'] = file_sha256(config.manifest)
    if (mean.shape != (384,) or components.shape != (64, 384)
            or not np.isfinite(mean).all() or not np.isfinite(components).all()
            or not np.allclose(components @ components.T, np.eye(64), atol=1e-8)):
        raise ValueError('Invalid PCA mean/components')
    scale, count = fit_feature_scale(rows, config.objects, mean, components)
    audit.update(feature_scale=scale,
                 feature_scale_method='std of PC1 over visible train points',
                 feature_scale_ddof=0, feature_scale_visible_train_points=count)
    destination = output / 'pca.npz'
    if config.pca:
        shutil.copy2(path, destination)
    else:
        np.savez(destination, mean=mean, components=components)
    audit['pca_sha256'] = file_sha256(destination)
    (output / 'pca.json').write_text(json.dumps(audit, indent=2) + '\n')
    return (mean, components, scale), audit


class ObjectStore:
    """Reads only explicitly admitted rows; hashes every consumed data file.

    Test rows require a separate, logged inference caller. The trainer never
    constructs a test store. DINO input arrays are discarded after projection.
    """
    def __init__(self, config, rows, split, pca=None, allow_test=False):
        if split not in ('train', 'val', 'test') or (split == 'test' and not allow_test):
            raise ValueError('Test access requires a logged prediction run')
        if not rows or any(r['split'] != split or (split != 'test' and not r['seen']) for r in rows):
            raise ValueError('Empty or invalid split rows')
        self.config, self.root, self.split, self.pca = config, Path(config.objects), split, pca
        self.rows = {r['object_id']: r for r in rows}
        self.metadata, self.targets, self.hashes = {}, {}, {}
        self._cache = {}
        status_path = self.root.parent / 'status.json'
        if status_path.exists():
            status = json.loads(status_path.read_text())
            self.hashes['../status.json'] = file_sha256(status_path)
            if status.get('training_ready') is False:
                raise ValueError('Dataset status is not training_ready')
            if split == 'train' and config.source in ('sim', 'mixed') and status.get('simulator') == 'pending':
                raise ValueError('Dataset simulator status is pending')
        self.protocol = config.protocol
        simulator_versions = set()
        calibration_hashes = set()
        target_key = 'set_targets' if self.protocol == 'text' else 'instance_targets'
        for oid, row in self.rows.items():
            path = self.root / oid / 'meta.json'
            meta = json.loads(path.read_text())
            if any(meta[k] != row[k] for k in ('object_id', 'category', 'split', 'seen')):
                raise ValueError(f'Manifest/meta mismatch for {oid}')
            if meta.get('training_ready') is False:
                raise ValueError(f'Dataset is not training_ready: {oid}')
            if meta.get('prompt_version') != config.prompt_version:
                raise ValueError(f'Prompt version mismatch for {oid}; expected {config.prompt_version}')
            if not meta.get(target_key):
                raise ValueError(f'No {target_key} for {oid}')
            version = meta.get('simulator')
            simulator_versions.add(version)
            calibration_hashes.add((meta.get('simulator_provenance') or {}).get('calibration_sha256'))
            if config.source in ('sim', 'mixed') and split == 'train':
                if not isinstance(version, str) or version.lower() in ('pending', '', 'none'):
                    raise ValueError(f'Protocol-matched simulator is pending/missing for {oid}')
            self.hashes[f'{oid}/meta.json'] = file_sha256(path)
            self.metadata[oid] = meta
            self.targets[oid] = list(range(len(meta[target_key])))
        self.ids = sorted(self.rows)
        if len(simulator_versions) > 1:
            raise ValueError('Do not mix simulator versions in one training run')
        if len(calibration_hashes) > 1:
            raise ValueError('Do not mix simulator calibration hashes in one split')
        self.simulator = {'version': next(iter(simulator_versions)),
                          'calibration_sha256': next(iter(calibration_hashes))}

    def _array(self, oid, name, shape, binary=False, probability=False):
        path = self.root / oid / name
        value = np.load(path, allow_pickle=False)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f'Invalid shape/nonfinite values: {path}')
        if binary and not np.isin(value, [0, 1]).all():
            raise ValueError(f'Nonbinary values: {path}')
        if probability and np.any((value < 0) | (value > 1)):
            raise ValueError(f'Probability outside [0,1]: {path}')
        self.hashes[f'{oid}/{name}'] = file_sha256(path)
        return value

    def object(self, oid):
        if oid not in self.rows:
            raise ValueError('Object is outside admitted split')
        if oid in self._cache:
            return self._cache[oid]
        cfg = self.config
        n, t = cfg.points, len(self.targets[oid])
        xyz = self._array(oid, 'points.npy', (n, 3)).astype('float32')
        feat_vis = self._array(oid, 'feat_vis.npy', (n,), binary=True).astype(bool)
        if self.protocol == 'text':
            vis = np.broadcast_to(feat_vis, (t, n))
            target_name = 'gt_mask_set.npy'
        else:
            vis = self._array(oid, 'prompt_vis_click.npy', (t, n), binary=True).astype(bool)
            if np.any(vis & ~feat_vis):
                raise ValueError('Click visibility must be a subset of feature visibility')
            target_name = 'gt_mask_instance.npy'
        targets = self._array(oid, target_name, (t, n), binary=True).astype('float32')
        # Evaluation always consumes real prompts, including E3 and legacy training.
        sources = [cfg.source] if self.split == 'train' else ['real']
        if sources == ['mixed']:
            sources = ['real', 'sim']
        prompts = {}
        for source in sources:
            name = {'real': f'raw_prompt_{self.protocol}_logit.npy',
                    'sim': f'sim_prompt_{self.protocol}.npy',
                    'legacy': f'sim_prompt_legacy_{self.protocol}.npy'}[source]
            p = self._array(oid, name, (t, n), probability=True)
            if source != 'legacy' and np.any(p[~vis] != 0):
                raise ValueError(f'Prompt outside protocol visibility: {oid}/{name}')
            prompts[source] = p
        neighbors = cKDTree(xyz).query(xyz, k=min(cfg.neighbors, n))[1]
        if neighbors.ndim == 1:
            neighbors = neighbors[:, None]
        dino = None
        if cfg.dino != 'none':
            if self.pca is None:
                raise ValueError('DINO requires a training-only PCA')
            features = self._array(oid, 'dino_feat.npy', (n, 384))
            if np.any(features[~feat_vis] != 0):
                raise ValueError('Invisible DINO features must be zero')
            mean, components, scale = self.pca
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError('DINO feature scale must be finite and positive')
            dino = project(features, feat_vis, mean, components) / scale
            if cfg.dino == 'shuffled':
                # Keep missing flags fixed; shuffle semantic association only.
                visible = np.flatnonzero(feat_vis)
                order = np.random.default_rng(stable_seed(cfg.seed, oid, 'dino')).permutation(visible)
                dino[visible] = dino[order].copy()
        result = {'xyz': xyz, 'feat_vis': feat_vis, 'vis': vis, 'targets': targets,
                  'prompts': prompts, 'neighbors': neighbors, 'dino': dino}
        self._cache[oid] = result
        return result

    def features(self, oid, target, source='real', change='identity', augmentation_rng=None):
        a, cfg = self.object(oid), self.config
        p, vis = a['prompts'][source][target], a['vis'][target]
        original = np.asarray(p, dtype='float64')
        if change in ('local_noise', 'missed_patch', 'extra_patch'):
            rng = np.random.default_rng(stable_seed(cfg.seed, oid, target, change))
            p = original.copy()
            if change == 'local_noise':
                p = np.clip(p + rng.normal(0, 0.15, len(p)), 0, 1)
            elif vis.any():
                center = a['xyz'][rng.choice(np.flatnonzero(vis))]
                distances = np.linalg.norm(a['xyz'] - center, axis=1)
                patch = vis & (distances <= np.quantile(distances[vis], 0.2))
                p[patch] = 0 if change == 'missed_patch' else 1
        else:
            p = transform(original, change)
        transformed = raw(p, vis)
        if cfg.representation == 'rank':
            represented = rank_normalize(transformed, vis)
        elif cfg.representation == 'binary':
            represented = binarize(transformed, vis, cfg.binary_threshold)
        elif cfg.representation == 'augment' and augmentation_rng is not None:
            represented = random_monotone_augment(transformed, vis, augmentation_rng)
        else:
            represented = transformed
        nn = a['neighbors']
        # No raw prompt channel or statistic bypasses the chosen representation.
        columns = [a['xyz'], represented, vis, a['feat_vis'],
                   represented[nn].mean(1), vis[nn].mean(1), a['feat_vis'][nn].mean(1)]
        if a['dino'] is not None:
            columns.append(a['dino'])
        return np.column_stack(columns).astype('float32'), transformed
