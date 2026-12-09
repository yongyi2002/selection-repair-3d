"""Revision-4 drag-edit metrics and complete-condition aggregation.

This module computes metrics from absolute positions; it never runs a solver,
loads object files or models, selects labels, or performs training. Callers must
use the common reference-validity audit for every method. Invalid inputs raise
instead of silently deleting a method-specific row.
"""
from __future__ import annotations

from collections.abc import Mapping
import numpy as np
from scipy.spatial import cKDTree

MIN_REFERENCE_RMS_RATIO = 1e-8
DISTORTION_LENGTH_FLOOR_RATIO = 1e-8


def _array(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in 'biuf':
        raise ValueError(f'{name} must be real numeric')
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError(f'{name} must be finite')
    return a


def _positions(value, name, shape=None):
    a = _array(value, name)
    if a.ndim != 2 or a.shape[1:] != (3,) or len(a) < 2:
        raise ValueError(f'{name} must have shape (N,3), N >= 2')
    if shape is not None and a.shape != shape:
        raise ValueError(f'{name} must preserve original point order/shape')
    return a


def _target(value, n):
    a = np.asarray(value)
    if a.shape != (n,) or a.dtype.kind not in 'biuf' or not np.isfinite(a).all() or not np.isin(a, [0, 1]).all():
        raise ValueError('target_mask must be a binary vector with one entry per point')
    a = a.astype(bool)
    if not a.any() or a.all():
        raise ValueError('Balanced error needs nonempty target and background regions')
    return a


def _edges(value, n):
    a = np.asarray(value)
    if a.ndim != 2 or a.shape[1:] != (2,) or a.dtype.kind not in 'iu':
        raise ValueError('edges must be an integer array with shape (E,2)')
    if a.size and (a.min() < 0 or a.max() >= n):
        raise ValueError('edge endpoint is out of bounds')
    # Symmetric/doubled entries cannot accidentally receive twice the weight.
    return np.unique(np.sort(a.astype(np.int64, copy=False), axis=1), axis=0)


def _controls(value, n):
    if value is None:
        return None
    a = np.asarray(value)
    if a.ndim != 1 or not a.size or a.dtype.kind not in 'iu' or a.min() < 0 or a.max() >= n:
        raise ValueError('control_indices must be a nonempty in-bounds integer vector')
    return np.unique(a.astype(np.int64, copy=False))


def _rms(vectors):
    return float(np.sqrt(np.mean(np.sum(vectors * vectors, axis=1))))


def evaluate_drag(points, predicted_positions, reference_positions, target_mask, drag, *,
                  edges, control_indices=None, raw_predicted_positions=None,
                  object_height=None):
    """Return ``{'valid': True, 'metrics': {...}, 'counts': {...}}`` for one edit.

    Every positions argument is absolute, in the same original point order.
    Euclidean-vector RMS distances are normalized by ``norm(drag)``. Local
    distortion is already dimensionless. ``completion`` is signed and may
    exceed one; ``completion_deviation`` is its lower-is-better quality guard.

    Zero/empty target references are rejected using the fixed numerical floor
    ``reference_target_RMS <= 1e-8 * original_Y_extent``. This input-only
    eligibility check cannot depend on a method's prediction. The shared label
    audit must additionally enforce the registered reference/anchor/component
    rules; this function does not replace that audit.

    If controls are supplied, post-clamp control errors are diagnostics against
    ``points[controls] + drag``. Optional raw positions add the same diagnostics
    before clamping. A zero error after clamping is not evidence of learning.
    """
    x = _positions(points, 'points')
    y = _positions(predicted_positions, 'predicted_positions', x.shape)
    ref = _positions(reference_positions, 'reference_positions', x.shape)
    target = _target(target_mask, len(x))
    d = _array(drag, 'drag')
    if d.shape != (3,):
        raise ValueError('drag must have shape (3,)')
    height = float(np.ptp(x[:, 1]))
    if not np.isfinite(height) or height <= 0:
        raise ValueError('Original object Y extent must be positive')
    if object_height is not None:
        h = _array(object_height, 'object_height')
        if h.ndim != 0 or float(h) <= 0 or not np.isclose(float(h), height, rtol=1e-12, atol=0):
            raise ValueError('object_height must equal the original point-cloud Y extent')
    undirected = _edges(edges, len(x))
    controls = _controls(control_indices, len(x))
    raw = None
    if raw_predicted_positions is not None:
        if controls is None:
            raise ValueError('Raw control diagnostics require control_indices')
        raw = _positions(raw_predicted_positions, 'raw_predicted_positions', x.shape)
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            length = float(np.linalg.norm(d))
            if not np.isfinite(length) or length <= 0:
                raise ValueError('Drag length must be positive and finite')
            reference_delta = ref - x
            actual_delta = y - x
            reference_rms = _rms(reference_delta[target])
            if reference_rms <= MIN_REFERENCE_RMS_RATIO * height:
                raise ValueError('Reference target displacement is zero or too small')
            err = y - ref
            target_error = _rms(err[target]) / length
            background_error = _rms(err[~target]) / length
            denominator = float(np.sum(reference_delta[target] ** 2))
            completion = float(np.sum(actual_delta[target] * reference_delta[target]) / denominator)
            distance = cKDTree(x[target]).query(x)[0]
            far = (~target) & (distance > .15 * height)
            far_error = _rms(actual_delta[far]) / length if far.any() else 0.
            bg_edges = undirected[~target[undirected[:, 0]] & ~target[undirected[:, 1]]]
            zero_edges = floored_edges = 0
            distortion = 0.
            if len(bg_edges):
                i, j = bg_edges[:, 0], bg_edges[:, 1]
                old_lengths = np.linalg.norm(x[i] - x[j], axis=1)
                new_lengths = np.linalg.norm(y[i] - y[j], axis=1)
                floor = DISTORTION_LENGTH_FLOOR_RATIO * height
                distortion = float(np.mean(np.abs(new_lengths - old_lengths) / np.maximum(old_lengths, floor)))
                zero_edges = int(np.sum(old_lengths == 0))
                floored_edges = int(np.sum(old_lengths < floor))
            metrics = {
                'balanced_error': .5 * (target_error + background_error),
                'target_error': target_error,
                'background_error': background_error,
                'completion': completion,
                'completion_deviation': abs(completion - 1.),
                'far_background_displacement': far_error,
                'local_distortion': distortion,
            }
            if controls is not None:
                wanted = x[controls] + d
                control_error = y[controls] - wanted
                metrics['control_error'] = _rms(control_error) / length
                metrics['control_error_max'] = float(np.max(np.linalg.norm(control_error, axis=1))) / length
                if raw is not None:
                    raw_error = raw[controls] - wanted
                    metrics['raw_control_error'] = _rms(raw_error) / length
                    metrics['raw_control_error_max'] = float(np.max(np.linalg.norm(raw_error, axis=1))) / length
    except FloatingPointError as exc:
        raise ValueError('Metric computation overflowed or became nonfinite') from exc
    if not all(np.isfinite(v) for v in metrics.values()):
        raise ValueError('Every reported metric must be finite')
    return {
        'valid': True,
        'metrics': {k: float(v) for k, v in metrics.items()},
        'counts': {'points': len(x), 'target_points': int(target.sum()),
                   'background_points': int((~target).sum()), 'far_background_points': int(far.sum()),
                   'control_points': 0 if controls is None else len(controls),
                   'undirected_edges': len(undirected), 'background_edges': len(bg_edges),
                   'zero_length_background_edges': zero_edges,
                   'floored_background_edges': floored_edges},
        'normalization': {'drag_length': length, 'object_height': height,
                          'minimum_reference_rms_ratio': MIN_REFERENCE_RMS_RATIO,
                          'distortion_length_floor_ratio': DISTORTION_LENGTH_FLOOR_RATIO},
    }


def _label(value, name):
    if isinstance(value, bool) or not isinstance(value, (str, int, np.integer)) or not str(value).strip():
        raise ValueError(f'{name} must be a nonempty string or integer')
    return str(value)


def _labels(values, name):
    out = [_label(v, name) for v in values]
    if not out or len(set(out)) != len(out):
        raise ValueError(f'{name} must be nonempty and unique')
    return out


def aggregate_records(records, *, expected_repair_seeds=(0, 1, 2),
                      expected_editing_seeds=None, expected_drag_indices=range(16),
                      expected_targets=None, expected_categories=None):
    """Aggregate a single method/configuration with strict condition coverage.

    Required row keys: object_id, category, target_id, drag_index, repair_seed,
    and metrics. Editing-network rows also require editing_seed. Baselines
    have no editing axis (``expected_editing_seeds=None``); a deterministic raw
    comparator should use one explicit repair label, e.g. ``('deterministic',)``,
    rather than invent three training replicates.

    Order is drags -> targets -> repair-input seeds -> editing-network seeds
    -> objects within category -> equally weighted categories. A supplied
    ``expected_targets`` mapping binds the common valid population and detects
    targets/objects missing from every condition. Its empty target lists are
    excluded consistently and counted; a missing category can be rejected via
    ``expected_categories``. No bootstrap or model selection is performed.
    """
    rows = list(records)
    if not rows:
        raise ValueError('No edit records supplied')
    repair = _labels(expected_repair_seeds, 'repair seed')
    editing = [None] if expected_editing_seeds is None else _labels(expected_editing_seeds, 'editing seed')
    drag_indices = list(expected_drag_indices)
    if not drag_indices or len(set(drag_indices)) != len(drag_indices) or any(
            isinstance(d, bool) or not isinstance(d, (int, np.integer)) or d < 0 for d in drag_indices):
        raise ValueError('Expected drag indices must be unique nonnegative integers')
    drag_indices = [int(d) for d in drag_indices]
    expected = None
    excluded = []
    if expected_targets is not None:
        if not isinstance(expected_targets, Mapping) or not expected_targets:
            raise ValueError('expected_targets must map objects to the common valid target list')
        expected = {}
        for oid, targets in expected_targets.items():
            oid = _label(oid, 'object_id')
            labels = [_label(t, 'target_id') for t in targets]
            if len(set(labels)) != len(labels):
                raise ValueError('Duplicate target in common expected population')
            if labels:
                expected[oid] = set(labels)
            else:
                excluded.append(oid)
    objects = {}
    names = None
    for row in rows:
        oid = _label(row['object_id'], 'object_id')
        category = _label(row['category'], 'category')
        target = _label(row['target_id'], 'target_id')
        rs = _label(row['repair_seed'], 'repair seed')
        es = None if row.get('editing_seed') is None else _label(row['editing_seed'], 'editing seed')
        di = row['drag_index']
        if isinstance(di, bool) or not isinstance(di, (int, np.integer)) or di not in drag_indices:
            raise ValueError('Unexpected drag index')
        if rs not in repair or es not in editing:
            raise ValueError('Unexpected or missing repair/editing seed')
        metrics = row['metrics']
        if not isinstance(metrics, Mapping) or not metrics or not all(isinstance(k, str) and k for k in metrics):
            raise ValueError('metrics must be a nonempty name/scalar mapping')
        this_names = sorted(metrics)
        if names is None:
            names = this_names
        if names != this_names:
            raise ValueError('Every condition must report identical metric names')
        values = _array([metrics[n] for n in names], 'metrics')
        if values.ndim != 1:
            raise ValueError('Every metric must be a finite scalar')
        obj = objects.setdefault(oid, {'category': category, 'targets': set(), 'values': {}})
        if obj['category'] != category:
            raise ValueError('Object appears in multiple categories')
        key = (es, rs, target, int(di))
        if key in obj['values']:
            raise ValueError('Duplicate object/target/drag/seed condition')
        obj['values'][key] = values
        obj['targets'].add(target)
    if expected is not None:
        if set(expected) != set(objects):
            raise ValueError('Objects differ from the common expected valid population')
        for oid, obj in objects.items():
            if obj['targets'] != expected[oid]:
                raise ValueError('Targets differ from the common expected valid population')
    categories_present = {o['category'] for o in objects.values()}
    if expected_categories is not None and categories_present != set(_labels(expected_categories, 'category')):
        raise ValueError('Category coverage differs from the registered selection population')
    object_means = {}
    for oid, obj in objects.items():
        ts = sorted(obj['targets'])
        if len(obj['values']) != len(editing) * len(repair) * len(ts) * len(drag_indices):
            raise ValueError('Incomplete drag/target/repair/editing condition coverage')
        seed_means = []
        for es in editing:
            repair_means = []
            for rs in repair:
                target_means = []
                for target in ts:
                    try:
                        vals = [obj['values'][(es, rs, target, di)] for di in drag_indices]
                    except KeyError as exc:
                        raise ValueError('Incomplete condition coverage') from exc
                    target_means.append(np.mean(vals, axis=0))
                repair_means.append(np.mean(target_means, axis=0))
            seed_means.append(np.mean(repair_means, axis=0))
        object_means[oid] = np.mean(seed_means, axis=0)
    categories = {}
    for cat in sorted(categories_present):
        ids = sorted(oid for oid, obj in objects.items() if obj['category'] == cat)
        values = np.mean([object_means[oid] for oid in ids], axis=0)
        categories[cat] = {'n_objects': len(ids), 'metrics': dict(zip(names, values.tolist()))}
    macro = np.mean([[categories[c]['metrics'][n] for n in names] for c in sorted(categories)], axis=0)
    result = {
        'mean': dict(zip(names, macro.tolist())),
        'category_macro': dict(zip(names, macro.tolist())),
        'objects': {oid: {'category': objects[oid]['category'], 'n_targets': len(objects[oid]['targets']),
                          'metrics': dict(zip(names, object_means[oid].tolist()))} for oid in sorted(objects)},
        'categories': categories,
        'counts': {'records': len(rows), 'objects': len(objects),
                   'targets': sum(len(o['targets']) for o in objects.values()),
                   'drags_per_target': len(drag_indices), 'repair_input_seeds': repair,
                   'editing_network_seeds': [] if editing == [None] else editing,
                   'excluded_zero_valid_target_objects': sorted(excluded)},
        'coverage': {'common_expected_targets_supplied': expected_targets is not None,
                     'expected_categories_supplied': expected_categories is not None,
                     'complete_conditions': True},
        'aggregation': 'drags -> targets -> repair-input seeds -> editing seeds -> objects within category -> equal categories',
        'bootstrap_performed': False,
    }
    if not all(np.isfinite(v) for v in result['mean'].values()):
        raise ValueError('Aggregation must remain finite')
    return result
