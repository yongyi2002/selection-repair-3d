"""Controlled point-cloud editing proxies (spec sections 3.9 and 8).

Compute ``transformed_points = T(points)`` ONCE for an object/target/operation,
then pass that same array to every method. Neither operator reads a predicted
mask or a ground-truth mask. Axes, pivot, span and amplitude must be frozen by
the caller; any label-informed choice of them must be disclosed.

The repository renderer uses Y-up, so the default height/length axis is Y.
Coordinates are never silently rotated or independently normalized here.

Soft LBS is ``x' = x + w * (T(x) - x)``. On target points, completion is the
projection of actual displacement onto reference displacement, divided by
reference displacement energy. Thus an empty selection has completion 0 and
the GT selection has completion 1. With weights in [0, 1], completion cannot
exceed 1; the spec's upper bound 1.2 is retained for consistency.

These metrics measure selection omissions and non-target displacement. They
do not establish mesh connectivity, topology, collision freedom or physical
plausibility. The bend operator is a position-dependent rotation proxy, and
softly blending it may exhibit the usual LBS volume-collapse artifacts.
"""

from __future__ import annotations

import numpy as np


def _numeric_array(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain real numeric values")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _points(value, name="points"):
    array = _numeric_array(value, name)
    if array.ndim != 2 or array.shape[1] != 3 or len(array) == 0:
        raise ValueError(f"{name} must have nonempty shape (N, 3)")
    return array


def _vector(value, name):
    array = _numeric_array(value, name)
    if array.shape != (3,):
        raise ValueError(f"{name} must have shape (3,)")
    return array


def _unit_vector(value, name):
    vector = _vector(value, name)
    scale = float(np.abs(vector).max())
    if scale == 0:
        raise ValueError(f"{name} must be nonzero")
    vector = vector / scale
    return vector / np.linalg.norm(vector)


def _scalar(value, name, *, positive=False, nonnegative=False):
    array = _numeric_array(value, name)
    if array.ndim != 0:
        raise ValueError(f"{name} must be a scalar")
    number = float(array)
    if (positive and number <= 0) or (nonnegative and number < 0):
        raise ValueError(f"{name} has an invalid sign")
    return number


def _weights(value, count, name="weights", *, binary=False):
    array = _numeric_array(value, name)
    if array.shape != (count,):
        raise ValueError(f"{name} must have shape (N,)")
    if np.any((array < 0) | (array > 1)):
        raise ValueError(f"{name} must lie in [0, 1]")
    if binary and not np.isin(array, (0, 1)).all():
        raise ValueError(f"{name} must be binary")
    return array


def _transformed(points, transformed_points):
    transformed = _points(transformed_points, "transformed_points")
    if transformed.shape != points.shape:
        raise ValueError("points and transformed_points must have identical shapes")
    return transformed


def _finite_result(array):
    if not np.isfinite(array).all():
        raise ValueError("Operation produced non-finite coordinates")
    return array


def stretch(points, *, factor=1.2, axis=(0, 1, 0), pivot=(0, 0, 0)):
    """Scale only the coordinate along ``axis`` about an explicit ``pivot``.

    ``factor`` is strictly positive; 1 is identity, allowed for degeneration
    checks. Transverse coordinates are preserved. Returns a new float64 array.
    """
    xyz = _points(points)
    direction = _unit_vector(axis, "axis")
    origin = _vector(pivot, "pivot")
    amount = _scalar(factor, "factor", positive=True)
    with np.errstate(over="raise", invalid="raise"):
        try:
            result = xyz + (amount - 1) * ((xyz - origin) @ direction)[:, None] * direction
        except FloatingPointError as exc:
            raise ValueError("Stretch overflowed") from exc
    return _finite_result(result)


def bend(points, *, angle_degrees=20, axis=(0, 1, 0), bend_axis=(0, 0, 1),
         pivot=(0, 0, 0), span=1.0):
    """Rotate each point about ``bend_axis`` by its signed axial progress.

    For r=x-pivot, the rotation angle is
    ``angle_degrees * clip(dot(r, unit(axis)) / span, -1, 1)``.
    ``axis`` and ``bend_axis`` must be perpendicular; span is a positive length
    in the same units as points. Both signs and the clipping are fixed rules,
    independent of predicted/GT masks. This is a bend proxy, not an ARAP solver.
    """
    xyz = _points(points)
    direction = _unit_vector(axis, "axis")
    rotation_axis = _unit_vector(bend_axis, "bend_axis")
    if abs(float(direction @ rotation_axis)) > 1e-8:
        raise ValueError("axis and bend_axis must be perpendicular")
    origin = _vector(pivot, "pivot")
    length = _scalar(span, "span", positive=True)
    angle = _scalar(angle_degrees, "angle_degrees")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            relative = xyz - origin
            theta = np.deg2rad(angle) * np.clip((relative @ direction) / length, -1, 1)
            cosine, sine = np.cos(theta)[:, None], np.sin(theta)[:, None]
            result = (origin + relative * cosine + np.cross(rotation_axis, relative) * sine
                      + (relative @ rotation_axis)[:, None] * rotation_axis * (1 - cosine))
        except FloatingPointError as exc:
            raise ValueError("Bend overflowed") from exc
    return _finite_result(result)


def apply_lbs(points, weights, transformed_points):
    """Apply x+w(Tx-x), without clipping weights or modifying input arrays."""
    xyz = _points(points)
    transformed = _transformed(xyz, transformed_points)
    weight = _weights(weights, len(xyz))
    with np.errstate(over="raise", invalid="raise"):
        try:
            result = xyz + weight[:, None] * (transformed - xyz)
        except FloatingPointError as exc:
            raise ValueError("LBS overflowed") from exc
    return _finite_result(result)


def evaluate_edit(points, weights, target_mask, transformed_points, *,
                  height_axis=(0, 1, 0), object_height=None,
                  min_target_rms_ratio=1e-8, completion_range=(0.8, 1.2),
                  max_target_nrmse=0.5, max_non_target_rms_ratio=0.002):
    """Return JSON-safe metrics and eligibility for one controlled edit.

    Let d_i=T(x_i)-x_i, a_i=w_i*d_i and Y denote GT target points:

    * completion = sum_Y dot(a_i,d_i) / sum_Y ||d_i||^2;
    * target_nrmse = RMS_Y(a_i-d_i) / RMS_Y(d_i);
    * non_target_rms = RMS_notY(a_i), divided by object height for the ratio.

    RMS means sqrt(mean squared Euclidean vector norm), not per-coordinate
    RMS. Height is the point-cloud extent along the explicit height axis, or
    an explicitly supplied positive height. It is computed from the original
    object once, never from a predicted selection. Empty background has RMS 0.

    Empty GT, zero height, and reference target motion <= min_target_rms_ratio
    times height return valid=False, success=False and null undefined metrics.
    They must be counted as excluded/degenerate, not successful edits. Invalid
    shapes, values, weights and configuration raise ValueError. The default
    tiny-motion floor is numerical only, and callers must freeze any stronger
    eligibility rule before evaluating methods. For each valid operation, the
    GT mask produces completion=1, target_nrmse=0 and non_target_rms=0.
    """
    xyz = _points(points)
    transformed = _transformed(xyz, transformed_points)
    weight = _weights(weights, len(xyz))
    target = _weights(target_mask, len(xyz), "target_mask", binary=True).astype(bool)
    up = _unit_vector(height_axis, "height_axis")
    minimum = _scalar(min_target_rms_ratio, "min_target_rms_ratio", nonnegative=True)
    target_limit = _scalar(max_target_nrmse, "max_target_nrmse", nonnegative=True)
    background_limit = _scalar(max_non_target_rms_ratio, "max_non_target_rms_ratio", nonnegative=True)
    bounds = _numeric_array(completion_range, "completion_range")
    if bounds.shape != (2,) or bounds[0] < 0 or bounds[0] > bounds[1]:
        raise ValueError("completion_range must be two ordered nonnegative limits")
    with np.errstate(over="raise", invalid="raise"):
        try:
            height = (float(np.ptp((xyz - xyz[0]) @ up)) if object_height is None
                      else _scalar(object_height, "object_height", positive=True))
            displacement = transformed - xyz
            actual = weight[:, None] * displacement
            background_rms = (float(np.sqrt(np.mean(np.sum(actual[~target] ** 2, axis=1))))
                              if np.any(~target) else 0.0)
        except FloatingPointError as exc:
            raise ValueError("Edit metrics overflowed") from exc
    background_ratio = background_rms / height if height > 0 else None
    if background_ratio is not None and not np.isfinite(background_ratio):
        raise ValueError("Normalized background displacement overflowed")
    result = {
        "valid": False, "success": False, "invalid_reason": None,
        "completion": None, "target_nrmse": None,
        "non_target_rms": background_rms,
        "non_target_rms_over_height": background_ratio,
        "reference_target_rms": None, "object_height": height,
        "height_axis": up.tolist(), "height_source": "points" if object_height is None else "explicit",
        "n_target": int(target.sum()), "n_non_target": int((~target).sum()),
        "checks": {"completion": False, "target_nrmse": False, "non_target_rms": False},
        "thresholds": {"completion_range": bounds.tolist(), "max_target_nrmse": target_limit,
                       "max_non_target_rms_ratio": background_limit,
                       "min_target_rms_ratio": minimum},
    }
    if height <= 0:
        result["invalid_reason"] = "zero_object_height"
        return result
    if not target.any():
        result["invalid_reason"] = "empty_target"
        return result
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            reference = displacement[target]
            reference_rms = float(np.sqrt(np.mean(np.sum(reference ** 2, axis=1))))
            result["reference_target_rms"] = reference_rms
            if reference_rms <= minimum * height:
                result["invalid_reason"] = "zero_or_tiny_reference_displacement"
                return result
            actual_target = actual[target]
            completion = float(np.sum(actual_target * reference) / np.sum(reference ** 2))
            nrmse = float(np.sqrt(np.mean(np.sum((actual_target - reference) ** 2, axis=1))) / reference_rms)
        except FloatingPointError as exc:
            raise ValueError("Target metrics overflowed") from exc
    checks = {
        "completion": bool(bounds[0] <= completion <= bounds[1]),
        "target_nrmse": bool(nrmse <= target_limit),
        "non_target_rms": bool(background_rms <= background_limit * height),
    }
    result.update(valid=True, success=all(checks.values()), completion=completion,
                  target_nrmse=nrmse, checks=checks)
    return result
