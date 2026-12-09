"""Point-mask metrics with the existing ``model.e1.metric`` conventions.

Scores are selected with ``>= threshold``. Empty *selections* are valid: IoU is
1 when both masks are empty, precision is 0 for an empty prediction, and recall
is 0 for an empty target. A zero-denominator background FPR / target FNR is 0.
An array containing no points is rejected instead of counting it as success.
"""

import numpy as np


def _mask(scores, threshold, shape=None):
    values = np.asarray(scores)
    if values.size == 0:
        raise ValueError("A mask must contain at least one point")
    if shape is not None and values.shape != shape:
        raise ValueError("Prediction, target and baseline shapes must match exactly")
    if values.dtype.kind not in "buif" or not np.isfinite(values).all():
        raise ValueError("Mask scores must be finite numeric values")
    if not np.isscalar(threshold) or not np.isfinite(threshold):
        raise ValueError("threshold must be a finite scalar")
    return values >= threshold


def _target_mask(target):
    values = np.asarray(target)
    if values.size == 0 or values.dtype.kind not in "buif":
        raise ValueError("target must be a nonempty binary array")
    if not np.isfinite(values).all() or not np.isin(values, [0, 1]).all():
        raise ValueError("target must contain only binary 0/1 labels")
    return values.astype(bool)


def mask_metrics(pred, target, threshold=0.5, baseline=None, baseline_threshold=0.5):
    """Return JSON-safe counts and rates for one target on one object.

    ``baseline`` optionally supplies the original selection. ``harm_all`` and
    ``repair_all`` count newly wrong / newly correct points divided by *all*
    points; conditional versions use originally correct / wrong points.
    These denominators are distinct from background FPR and target FNR.
    """
    gt = _target_mask(target)
    selected = _mask(pred, threshold, gt.shape)
    tp = int(np.count_nonzero(selected & gt))
    fp = int(np.count_nonzero(selected & ~gt))
    fn = int(np.count_nonzero(~selected & gt))
    tn = int(np.count_nonzero(~selected & ~gt))
    n = int(gt.size)
    union = tp + fp + fn
    result = {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "num_points": n,
        "iou": float(tp / union) if union else 1.0,
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "background_fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "target_fnr": float(fn / (tp + fn)) if tp + fn else 0.0,
        "selected_fraction": float((tp + fp) / n),
        "target_fraction": float((tp + fn) / n),
    }
    if baseline is not None:
        original = _mask(baseline, baseline_threshold, gt.shape)
        was_correct = original == gt
        now_correct = selected == gt
        harmed = int(np.count_nonzero(was_correct & ~now_correct))
        repaired = int(np.count_nonzero(~was_correct & now_correct))
        correct = int(np.count_nonzero(was_correct))
        wrong = n - correct
        result.update({
            "harmed_points": harmed, "repaired_points": repaired,
            "harm_all": float(harmed / n), "repair_all": float(repaired / n),
            "net_corrected": float((repaired - harmed) / n),
            "harm_given_correct": float(harmed / correct) if correct else 0.0,
            "repair_given_wrong": float(repaired / wrong) if wrong else 0.0,
        })
    return result


def iou_precision_recall(pred, target, threshold):
    """Return ``(IoU, precision, recall)``; keep the original public signature."""
    scores = mask_metrics(pred, target, threshold)
    return tuple(scores[key] for key in ("iou", "precision", "recall"))
