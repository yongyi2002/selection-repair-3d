"""Size-conditioned donor selection; unchanged v2 corruption mechanics."""
from .simulator_v2 import (QUANTILES, seed_for, graph, concentration, summarize,
                           simulate, patch_selection, fit_records as _fit)

VERSION = 'spatial-empirical-v2.1'


def size_bin(count):
    if count < 0: raise ValueError('Negative visible target size')
    return 'small' if count < 100 else 'medium' if count < 400 else 'large'


def fit_records(records):
    result = _fit(records)
    result['version'] = VERSION
    result['size_bins'] = {'small':[0,100], 'medium':[100,400], 'large':[400,None]}
    for objects in result['protocols'].values():
        for entries in objects.values():
            for entry in entries:
                size_bin(entry['visible_target_count'])
    return result


def choose_template(calibration, protocol, recipient, rng, visible_target_count):
    bucket = size_bin(visible_target_count)
    objects = calibration['protocols'][protocol]
    eligible = {oid:[(j,t) for j,t in enumerate(entries)
                      if size_bin(t['visible_target_count']) == bucket]
                for oid,entries in objects.items() if oid != recipient}
    ids = sorted(oid for oid,entries in eligible.items() if entries)
    if not ids: raise ValueError(f'No independent {protocol}/{bucket} donor')
    oid = ids[int(rng.integers(len(ids)))]
    entries = eligible[oid]
    j,template = entries[int(rng.integers(len(entries)))]
    return template, oid, j
