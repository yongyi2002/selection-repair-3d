"""Object-level statistics for one fixed protocol / seen-unseen evaluation group.

Record API: ``{object_id, category, target_id, metrics: {name: finite_number}}``.
Runs API: ``{seed_label: [record, ...]}``. Each object's targets are averaged
first, objects within a category next, and categories receive equal weight.
Seeds are averaged per object *before* the object bootstrap; seed spread is
reported separately. CIs condition on the fixed categories and selected runs,
not the entire model-selection process. Never bootstrap individual points,
targets, prompts, or seeds as though they were independent objects.
"""

from collections.abc import Mapping
import numpy as np


def _parameters(num_resamples, alpha):
    if isinstance(num_resamples, bool) or not isinstance(num_resamples, (int, np.integer)) or num_resamples < 1:
        raise ValueError("num_resamples must be a positive integer")
    if not np.isscalar(alpha) or not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")


def _array(values):
    if isinstance(values, Mapping):
        values = [values[k] for k in sorted(values)]
    a = np.asarray(values, dtype=float)
    if a.ndim not in (1, 2) or a.shape[0] == 0 or not np.isfinite(a).all():
        raise ValueError("Expected finite values with one row per object")
    if a.ndim == 2 and a.shape[1] == 0:
        raise ValueError("At least one metric is required")
    return a


def _groups(categories, n):
    if categories is None:
        return [np.arange(n)]
    labels = list(categories)
    if len(labels) != n or not all(isinstance(c, str) and c.strip() for c in labels):
        raise ValueError("categories must contain one nonempty string per object")
    return [np.array([i for i, label in enumerate(labels) if label == c]) for c in sorted(set(labels))]


def _macro(values, groups):
    return np.mean([values[ix].mean(axis=0) for ix in groups], axis=0)


def _ci(values, groups, num_resamples, alpha, seed):
    _parameters(num_resamples, alpha)
    rng = np.random.default_rng(seed)
    # Draw order matches the saved development analyses (draw, then category).
    draws = [
        _macro(values, [rng.choice(ix, len(ix), replace=True) for ix in groups])
        for _ in range(num_resamples)
    ]
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2], axis=0)
    return low, high


def bootstrap_ci(per_object_values, num_resamples=5000, alpha=0.05, seed=0, *, categories=None):
    """Percentile CI, retaining the original positional signature.

    Input is a sequence (or object-ID mapping) of scalar / metric-vector
    object means. Optional categories use a stratified category-macro CI;
    otherwise all objects receive equal weight. Mapping categories must have
    exactly the same keys as mapping values. Returns ``(lower, upper)`` with
    JSON-safe floats (scalar case) or lists (multiple metrics).
    """
    if isinstance(per_object_values, Mapping) and categories is not None:
        if not isinstance(categories, Mapping) or set(categories) != set(per_object_values):
            raise ValueError("Mapping categories and object values must have identical IDs")
        categories = [categories[k] for k in sorted(per_object_values)]
    a = _array(per_object_values)
    low, high = _ci(a, _groups(categories, len(a)), num_resamples, alpha, seed)
    return low.tolist(), high.tolist()


def aggregate_target_records(records):
    """Aggregate target records, rejecting duplicates and ambiguous categories."""
    rows = list(records)
    if not rows:
        raise ValueError("No target records supplied")
    objects = {}
    target_keys = set()
    metric_names = None
    for row in rows:
        oid, cat, target = row["object_id"], row["category"], row["target_id"]
        if not isinstance(oid, str) or not oid.strip() or not isinstance(cat, str) or not cat.strip():
            raise ValueError("object_id and category must be nonempty strings")
        if not isinstance(target, (str, int)) or isinstance(target, bool) or (isinstance(target, str) and not target.strip()):
            raise ValueError("target_id must be a string or integer")
        key = (oid, target)
        if key in target_keys:
            raise ValueError(f"Duplicate object/target record: {key}")
        target_keys.add(key)
        metrics = row["metrics"]
        if not isinstance(metrics, Mapping) or not metrics or not all(isinstance(k, str) for k in metrics):
            raise ValueError("metrics must be a nonempty name-to-number mapping")
        names = sorted(metrics)
        if metric_names is None:
            metric_names = names
        if names != metric_names:
            raise ValueError("Every target must provide identical metric names")
        values = np.asarray([metrics[n] for n in metric_names], dtype=float)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("Every target metric must be a finite scalar")
        obj = objects.setdefault(oid, {"category": cat, "rows": [], "targets": set()})
        if obj["category"] != cat:
            raise ValueError(f"Object {oid} appears under multiple categories")
        obj["rows"].append(values)
        obj["targets"].add(target)
    object_means = {oid: np.mean(obj["rows"], axis=0) for oid, obj in objects.items()}
    ids = sorted(objects)
    groups = _groups([objects[o]["category"] for o in ids], len(ids))
    categories = {}
    for cat in sorted({obj["category"] for obj in objects.values()}):
        cat_ids = [o for o in ids if objects[o]["category"] == cat]
        categories[cat] = {"n_objects": len(cat_ids), "metrics": dict(zip(metric_names, np.mean([object_means[o] for o in cat_ids], axis=0).tolist()))}
    values = np.array([object_means[o] for o in ids])
    return {
        "metric_names": metric_names, "n_objects": len(ids), "n_targets": len(rows),
        "object_macro": dict(zip(metric_names, values.mean(axis=0).tolist())),
        "category_macro": dict(zip(metric_names, _macro(values, groups).tolist())),
        "categories": categories,
        "objects": {o: {"category": objects[o]["category"], "n_targets": len(objects[o]["rows"]),
                        "metrics": dict(zip(metric_names, object_means[o].tolist()))} for o in ids},
    }


def _runs(seed_records):
    if not isinstance(seed_records, Mapping) or not seed_records:
        raise ValueError("seed_records must be a nonempty {seed_label: records} mapping")
    prepared = []
    reference_keys = None
    seed_labels = set()
    for label, rows in seed_records.items():
        if not isinstance(label, (str, int)) or isinstance(label, bool) or not str(label).strip() or str(label) in seed_labels:
            raise ValueError("Seed labels must be unambiguous nonempty strings or integers")
        seed_labels.add(str(label))
        rows = list(rows)
        agg = aggregate_target_records(rows)
        keys = {(r["object_id"], r["category"], r["target_id"]) for r in rows}
        if reference_keys is None:
            reference_keys = keys
        if prepared and (keys != reference_keys or agg["metric_names"] != prepared[0][1]["metric_names"]):
            raise ValueError("All seeds must evaluate exactly the same object/category/target and metric sets")
        prepared.append((label, agg))
    ids = sorted(prepared[0][1]["objects"])
    names = prepared[0][1]["metric_names"]
    categories = [prepared[0][1]["objects"][o]["category"] for o in ids]
    values = np.array([[[agg["objects"][o]["metrics"][n] for n in names] for o in ids] for _, agg in prepared])
    return prepared, ids, names, categories, values, reference_keys


def summarize_runs(seed_records, num_resamples=5000, alpha=0.05, seed=0):
    """Category-macro means, object CIs and separate across-training-seed spread."""
    runs, ids, names, categories, values, _ = _runs(seed_records)
    groups = _groups(categories, len(ids))
    avg = values.mean(axis=0)
    low, high = _ci(avg, groups, num_resamples, alpha, seed)
    seed_scores = np.array([_macro(v, groups) for v in values])
    std = seed_scores.std(axis=0, ddof=1) if len(runs) > 1 else [None] * len(names)
    result = {
        "n_objects": len(ids), "n_targets": runs[0][1]["n_targets"], "n_seeds": len(runs),
        "mean": dict(zip(names, _macro(avg, groups).tolist())),
        "ci": {n: [float(low[i]), float(high[i])] for i, n in enumerate(names)},
        "seed_std": {n: float(std[i]) if std[i] is not None else None for i, n in enumerate(names)},
        "seed_scores": {str(label): dict(zip(names, score.tolist())) for (label, _), score in zip(runs, seed_scores)},
        "categories": {c: {"n_objects": sum(label == c for label in categories),
                            "metrics": dict(zip(names, avg[ix].mean(axis=0).tolist()))}
                       for c, ix in zip(sorted(set(categories)), groups)},
        "objects": {o: {"category": categories[i], "n_targets": runs[0][1]["objects"][o]["n_targets"],
                        "metrics": dict(zip(names, avg[i].tolist()))} for i, o in enumerate(ids)},
        "bootstrap": {"unit": "object", "stratified_by_category": True, "num_resamples": int(num_resamples),
                      "alpha": float(alpha), "seed": seed, "seeds_averaged_first": True,
                      "seed_uncertainty_in_ci": False},
    }
    return result


def paired_comparison(method_seed_records, baseline_seed_records, num_resamples=5000, alpha=0.05, seed=0):
    """Paired category-macro method-minus-baseline deltas on identical targets.

    Each arm may have a different seed count (e.g. one deterministic baseline).
    Their object/category/target sets and metric sets must match exactly.
    """
    a = _runs(method_seed_records)
    b = _runs(baseline_seed_records)
    if a[5] != b[5] or a[2] != b[2]:
        raise ValueError("Paired arms must have identical object/category/target and metric sets")
    groups = _groups(a[3], len(a[1]))
    delta = a[4].mean(axis=0) - b[4].mean(axis=0)
    low, high = _ci(delta, groups, num_resamples, alpha, seed)
    names = a[2]
    return {
        "mean": dict(zip(names, _macro(delta, groups).tolist())),
        "paired_ci": {n: [float(low[i]), float(high[i])] for i, n in enumerate(names)},
        "n_objects": len(a[1]), "n_targets": a[0][0][1]["n_targets"],
        "method_n_seeds": len(a[0]), "baseline_n_seeds": len(b[0]),
        "categories": {c: dict(zip(names, delta[ix].mean(axis=0).tolist())) for c, ix in zip(sorted(set(a[3])), groups)},
        "objects": {o: {"category": a[3][i], "metrics": dict(zip(names, delta[i].tolist()))} for i, o in enumerate(a[1])},
        "bootstrap": {"unit": "paired object", "stratified_by_category": True,
                      "num_resamples": int(num_resamples), "alpha": float(alpha), "seed": seed,
                      "seeds_averaged_first": True, "seed_uncertainty_in_ci": False},
    }
