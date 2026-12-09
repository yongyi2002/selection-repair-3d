"""Revision-4 drag comparators; no GT, model inference, or data-file access.

All graph construction and hard ARAP numerics come from the unmodified frozen
teacher. The soft energy is exactly

  .5 * sum_(i,j in symmetric oriented edges)
      ||(X_i-X_j) - R_i(P_i-P_j)||^2
  + lambda_h * sum_i p_i ||X_i-(P_i+d)||^2
  + lambda_a * sum_i (1-p_i) ||X_i-P_i||^2.

Equivalently every undirected edge contributes its two endpoint residuals,
each with coefficient .5. Thus the global system is (L+diag(gamma))X = b +
lambda_h*p*(P+d) + lambda_a*(1-p)*P, with gamma=lambda_h*p+lambda_a*(1-p)
and b assembled using .5*(R_i+R_j)*(P_i-P_j). This coefficient convention is
part of the registered lambda grid. No similarity scales or convergence-based
early stopping are used. Hard controls are eliminated exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.sparse import diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from . import _frozen_drag_solver as _frozen


ITERATIONS = 20
GRAPH_NEIGHBORS = 8
ANCHOR_RADIUS_HEIGHT_RATIO = 0.15
ENERGY_CONVENTION = (
    "0.5 * symmetric-oriented-edge ARAP squared residual sum; "
    "lambda_h*p and lambda_a*(1-p) squared position penalties; "
    "global matrix L+diag(lambda_h*p+lambda_a*(1-p))"
)


@dataclass(frozen=True)
class EditResult:
    positions: np.ndarray
    diagnostics: dict


class HardConstraints(NamedTuple):
    handle: np.ndarray
    anchors: np.ndarray
    controls: np.ndarray


def _numeric(value, name, shape):
    a = np.asarray(value)
    if a.dtype.kind not in 'biuf' or a.shape != shape:
        raise ValueError(f'{name} must be a real numeric array of shape {shape}')
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f'{name} must be finite')
    return a


def _positive(value, name):
    a = np.asarray(value)
    if a.shape != () or a.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be a positive finite scalar')
    n = float(a)
    if not np.isfinite(n) or n <= 0:
        raise ValueError(f'{name} must be a positive finite scalar')
    return n


def _probabilities(value, n):
    p = _numeric(value, 'probabilities', (n,))
    if np.any((p < 0) | (p > 1)):
        raise ValueError('probabilities must lie in [0,1], without clipping')
    return p


def _threshold(value):
    a = np.asarray(value)
    if a.shape != () or a.dtype.kind not in 'iuf':
        raise ValueError('threshold must be finite and lie in [0,1]')
    t = float(a)
    if not np.isfinite(t) or not 0 <= t <= 1:
        raise ValueError('threshold must be finite and lie in [0,1]')
    return t


def _control_ids(value, n):
    a = np.asarray(value)
    if a.ndim != 1 or a.size == 0 or a.dtype.kind not in 'iu':
        raise ValueError('controls must be a nonempty one-dimensional integer index array')
    if np.any(a < 0) or np.any(a >= n):
        raise ValueError('control index outside the original point order')
    return np.unique(a.astype(np.int64, copy=False))


def _graph(graph):
    if not isinstance(graph, _frozen.Graph):
        raise TypeError('graph must come from prepare_graph or the frozen Graph class')
    p = np.asarray(graph.p)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < GRAPH_NEIGHBORS + 1:
        raise ValueError('graph requires at least nine three-dimensional points')
    if p.dtype != np.float64 or not np.isfinite(p).all():
        raise ValueError('graph points must be finite float64 coordinates')
    if graph.L.shape != (len(p), len(p)) or not np.isfinite(graph.L.data).all():
        raise ValueError('malformed graph Laplacian')
    if not np.isfinite(graph.d0).all() or not np.isfinite(graph.len0).all():
        raise ValueError('nonfinite graph rest geometry')
    return graph


def prepare_graph(points):
    """Copy points to float64 and use the teacher's exact fixed 8-NN graph.

    The original teacher queries nine neighbors and discards the first returned
    entry, including its duplicate-coordinate tie convention. It is not replaced
    by a new neighbor implementation here.
    """
    a = np.asarray(points)
    if a.ndim != 2 or a.shape[1] != 3 or len(a) < GRAPH_NEIGHBORS + 1:
        raise ValueError('points must have shape (N,3), with N >= 9')
    p = _numeric(a, 'points', a.shape).copy(order='C')
    graph = _frozen.Graph(p, GRAPH_NEIGHBORS)
    _graph(graph)
    graph.p.setflags(write=False)
    return graph


def hard_constraints(graph, mask, controls, height):
    """Return H(M), A(M), C; anchor distances use M alone, excluding C."""
    g = _graph(graph)
    n = len(g.p)
    m = np.asarray(mask)
    if m.shape != (n,) or m.dtype.kind not in 'biuf' or not np.isin(m, [0, 1]).all():
        raise ValueError('mask must be a finite binary array in original point order')
    m = m.astype(bool, copy=False)
    ids = _control_ids(controls, n)
    h = _positive(height, 'height')
    c = np.zeros(n, dtype=bool)
    c[ids] = True
    distance = cKDTree(g.p[m]).query(g.p)[0] if m.any() else np.full(n, np.inf)
    handle = m | c
    anchors = ~handle & (distance > ANCHOR_RADIUS_HEIGHT_RATIO * h)
    return HardConstraints(handle, anchors, c)


def _finish(graph, controls, drag, positions, diagnostics):
    x = np.asarray(positions, dtype=np.float64)
    if x.shape != graph.p.shape or not np.isfinite(x).all():
        raise ArithmeticError('solver returned nonfinite or malformed positions')
    # Every method has the same exact control override, including LBS.
    x[controls] = graph.p[controls] + drag
    return EditResult(x, diagnostics)


def lbs_drag(graph, probabilities, controls, drag, threshold):
    g = _graph(graph)
    p = _probabilities(probabilities, len(g.p))
    ids = _control_ids(controls, len(g.p))
    d = _numeric(drag, 'drag', (3,))
    selected = p >= _threshold(threshold)
    x = g.p + selected[:, None] * d
    return _finish(g, ids, d, x, {
        'method': 'lbs_hard', 'selected_count': int(selected.sum()),
        'control_count': len(ids), 'iterations_performed': 0,
    })


def hard_arap_drag(graph, probabilities, controls, drag, threshold, height=None):
    """Hard raw/repaired comparator with the same thresholded-mask API.

    No-anchor whole translation takes precedence over component identity. Other
    unconstrained components are pinned at their original pose as a documented
    zero-energy gauge; their points are not reported as geometric anchors.
    """
    g = _graph(graph)
    p = _probabilities(probabilities, len(g.p))
    ids = _control_ids(controls, len(g.p))
    d = _numeric(drag, 'drag', (3,))
    h = np.ptp(g.p[:, 1]) if height is None else height
    con = hard_constraints(g, p >= _threshold(threshold), ids, h)
    count, labels = connected_components(g.L, directed=False)
    unbound = [i for i in range(count) if not np.any((labels == i) & (con.handle | con.anchors))]
    info = {
        'method': 'hard_arap', 'iterations_requested': ITERATIONS,
        'handle_count': int(con.handle.sum()), 'anchor_count': int(con.anchors.sum()),
        'control_count': len(ids), 'graph_component_count': int(count),
        'unconstrained_component_ids': unbound,
        'unconstrained_component_count': len(unbound),
        'no_anchor_whole_translation': not bool(con.anchors.any()),
        'identity_component_ids': [], 'identity_fixed_point_count': 0,
    }
    if not con.anchors.any():
        info['iterations_performed'] = 0
        return _finish(g, ids, d, g.p + d, info)
    identity = np.isin(labels, unbound)
    anchors_for_solve = con.anchors | identity
    info['identity_component_ids'] = unbound
    info['identity_fixed_point_count'] = int(identity.sum())
    info['iterations_performed'] = ITERATIONS if np.any(~(con.handle | anchors_for_solve)) else 0
    x = _frozen.solve(g, con.handle, anchors_for_solve, d, False, ITERATIONS)
    return _finish(g, ids, d, x, info)


def _rotation_rhs(g, positions):
    """Exact proper-rotation/edge RHS convention of the frozen hard solver."""
    i, j = g.e[:, 0], g.e[:, 1]
    d1 = positions[i] - positions[j]
    cov = np.zeros((len(g.p), 3, 3), dtype=np.float64)
    outer = np.einsum('ea,eb->eab', g.d0, d1)
    np.add.at(cov, i, outer)
    np.add.at(cov, j, outer)
    u, _, vt = np.linalg.svd(cov)
    v = vt.transpose(0, 2, 1)
    det = np.linalg.det(v @ u.transpose(0, 2, 1))
    v[det < 0, :, 2] *= -1
    rot = v @ u.transpose(0, 2, 1)
    rhs_e = .5 * np.einsum('eab,eb->ea', rot[i] + rot[j], g.d0)
    b = np.zeros_like(g.p)
    np.add.at(b, i, rhs_e)
    np.add.at(b, j, -rhs_e)
    return b


class PreparedSoftARAP:
    """One graph/probability/control/lambda context, reused across drag vectors.

    The context is sequential, not thread-safe. Build one context per worker.
    Every solve starts from original geometry with only hard controls clamped.
    LU and hard-constraint elimination are cached; rotations are never reused
    across drags. Caches contain no GT or reference output.
    """

    def __init__(self, graph, probabilities, controls, lambda_h, lambda_a):
        self.graph = _graph(graph)
        self.probabilities = _probabilities(probabilities, len(graph.p)).copy()
        self.controls = _control_ids(controls, len(graph.p)).copy()
        self.lambda_h = _positive(lambda_h, 'lambda_h')
        self.lambda_a = _positive(lambda_a, 'lambda_a')
        self.gamma = self.lambda_h * self.probabilities + self.lambda_a * (1 - self.probabilities)
        if not np.isfinite(self.gamma).all() or np.any(self.gamma <= 0):
            raise ValueError('soft penalty diagonal must be finite and strictly positive')
        self.free = np.setdiff1d(np.arange(len(graph.p)), self.controls, assume_unique=True)
        self._solve_count = 0
        self._lu = None
        self._matrix = (graph.L + diags(self.gamma)).tocsc()
        if len(self.free):
            self._lu = splu(self._matrix[self.free][:, self.free].tocsc())
            cross = self._matrix[self.free][:, self.controls]
            self._rest_rhs = self.gamma[self.free, None] * graph.p[self.free] - cross @ graph.p[self.controls]
            self._drag_rhs = self.lambda_h * self.probabilities[self.free] - np.asarray(cross.sum(axis=1)).ravel()
            if not np.isfinite(self._rest_rhs).all() or not np.isfinite(self._drag_rhs).all():
                raise ArithmeticError('nonfinite soft-ARAP constraint elimination')

    def solve(self, drag):
        g = self.graph
        d = _numeric(drag, 'drag', (3,))
        x = g.p.copy()
        x[self.controls] += d
        if len(self.free):
            fixed_rhs = self._rest_rhs + self._drag_rhs[:, None] * d
            for _ in range(ITERATIONS):
                b = _rotation_rhs(g, x)
                rhs = b[self.free] + fixed_rhs
                x[self.free] = np.column_stack([self._lu.solve(rhs[:, c]) for c in range(3)])
                if not np.isfinite(x[self.free]).all():
                    raise ArithmeticError('nonfinite soft-ARAP global solve')
        info = {
            'method': 'soft_arap', 'iterations_requested': ITERATIONS,
            'iterations_performed': ITERATIONS if len(self.free) else 0,
            'lambda_h': self.lambda_h, 'lambda_a': self.lambda_a,
            'control_count': len(self.controls), 'energy_convention': ENERGY_CONVENTION,
            'factorization_reused': self._solve_count > 0,
            'initialization': 'original points with hard controls translated',
        }
        self._solve_count += 1
        return _finish(g, self.controls, d, x, info)


def prepare_soft_arap(graph, probabilities, controls, lambda_h, lambda_a):
    return PreparedSoftARAP(graph, probabilities, controls, lambda_h, lambda_a)


def soft_arap_drag(graph, probabilities, controls, drag, lambda_h, lambda_a):
    return prepare_soft_arap(graph, probabilities, controls, lambda_h, lambda_a).solve(drag)
