"""Segment-then-vote baseline: a fixed 3D over-segmentation plus raw-prompt voting.

Each segment scores the mean raw prompt probability of its visible points; every
point then takes its segment's score. Unseen points are unknown, not negative
votes, so a segment without visible points scores zero (as in smoothing).

The geometric segmentation uses only point coordinates. The oracle segmentation
uses ground-truth instance masks and exists for analysis only.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def knn(points, k):
    """Indices of the k nearest points, self included in column 0."""
    k = min(int(k), len(points))
    neighbors = cKDTree(points).query(points, k=k)[1]
    return neighbors[:, None] if neighbors.ndim == 1 else neighbors


def estimate_normals(points, neighbors):
    """Unoriented normals (smallest-eigenvalue direction of each kNN covariance) and
    surface variation lambda_min / sum(lambda), which is near 0 on flat patches."""
    local = points[neighbors] - points[neighbors].mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", local, local)
    values, vectors = np.linalg.eigh(covariance)
    total = values.sum(axis=1)
    curvature = np.divide(values[:, 0], total, out=np.zeros(len(total)), where=total > 0)
    return vectors[:, :, 0], curvature


def _relabel(labels):
    _, consecutive = np.unique(labels, return_inverse=True)
    return consecutive.astype(np.int64)


def _merge_small(labels, neighbors, min_size):
    """Attach segments smaller than min_size to the adjacent segment they touch most."""
    labels = labels.copy()
    while True:
        sizes = np.bincount(labels)
        small = [s for s in np.argsort(sizes, kind="stable") if 0 < sizes[s] < min_size]
        if not small or len(np.unique(labels)) == 1:
            return _relabel(labels)
        changed = False
        for segment in small:
            members = np.flatnonzero(labels == segment)
            if members.size == 0 or members.size >= min_size:
                continue
            touched = labels[neighbors[members]].ravel()
            touched = touched[touched != segment]
            if touched.size == 0:
                continue
            labels[members] = np.bincount(touched).argmax()
            changed = True
        if not changed:
            return _relabel(labels)


def normal_segments(points, k=16, max_angle_deg=30.0, min_size=8, max_curvature=0.05):
    """Region growing on the kNN graph. An edge is kept only when the two normals
    differ by at most max_angle_deg and both endpoints are flat (surface variation
    at most max_curvature). Without the curvature test, normals that rotate gradually
    across a crease let two perpendicular faces leak into one segment. Points on
    creases end up isolated and, with other tiny components, join the adjacent
    segment they touch most."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("points must be a finite (N,3) array")
    if not 0 < max_angle_deg <= 90 or min_size < 1 or not 0 < max_curvature <= 1 / 3:
        raise ValueError("Invalid segmentation parameters")
    neighbors = knn(points, k)
    normals, curvature = estimate_normals(points, neighbors)
    rows = np.repeat(np.arange(len(points)), neighbors.shape[1] - 1)
    cols = neighbors[:, 1:].ravel()
    flat = curvature <= max_curvature
    keep = (np.abs((normals[rows] * normals[cols]).sum(axis=1)) >= np.cos(np.radians(max_angle_deg))) & flat[rows] & flat[cols]
    graph = coo_matrix((np.ones(keep.sum()), (rows[keep], cols[keep])), shape=(len(points),) * 2)
    _, labels = connected_components(graph, directed=False)
    return _merge_small(labels.astype(np.int64), neighbors, min_size)


def oracle_segments(instance_masks):
    """One segment per ground-truth instance, plus one for uncovered points.
    A point in several instances goes to the first one listed."""
    masks = np.asarray(instance_masks, dtype=bool)
    if masks.ndim != 2:
        raise ValueError("instance_masks must be (instances, points)")
    labels = np.full(masks.shape[1], masks.shape[0], dtype=np.int64)
    for index in range(masks.shape[0] - 1, -1, -1):
        labels[masks[index]] = index
    return _relabel(labels)


def vote(raw, visible, labels):
    """Per-point segment score: mean raw probability over the segment's visible points."""
    raw = np.asarray(raw, dtype=np.float64)
    visible = np.asarray(visible, dtype=bool)
    labels = np.asarray(labels, dtype=np.int64)
    if raw.ndim != 2 or visible.shape != raw.shape or labels.shape != (raw.shape[1],):
        raise ValueError("raw/visible must be (targets, points) and labels (points,)")
    count = labels.max() + 1
    scores = np.empty_like(raw)
    for target, (p, v) in enumerate(zip(raw, visible)):
        total = np.bincount(labels, weights=p * v, minlength=count)
        seen = np.bincount(labels, weights=v.astype(np.float64), minlength=count)
        per_segment = np.divide(total, seen, out=np.zeros(count), where=seen > 0)
        scores[target] = per_segment[labels]
    return np.clip(scores, 0.0, 1.0)
