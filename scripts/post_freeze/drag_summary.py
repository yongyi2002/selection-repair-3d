"""Summarize drag_eval rows: category-macro errors and paired repair-minus-raw differences."""
import json
import sys

import numpy as np

rows = json.load(open(sys.argv[1]))
rng = np.random.default_rng(0)


def per_object(rs, key):
    obj = {}
    for r in rs:
        obj.setdefault(r['object_id'], (r['category'], []))[1].append(r[key])
    return {o: (c, float(np.mean(v))) for o, (c, v) in obj.items()}


def macro(obj):
    cats = {}
    for c, v in obj.values():
        cats.setdefault(c, []).append(v)
    return float(np.mean([np.mean(v) for v in cats.values()]))


def boot(obj, draws=3000):
    cats = {}
    for c, v in obj.values():
        cats.setdefault(c, []).append(v)
    cats = [np.asarray(v) for v in cats.values()]
    s = [np.mean([rng.choice(v, len(v)).mean() for v in cats]) for _ in range(draws)]
    return np.percentile(s, [2.5, 97.5])


print('Errors are RMS distance to the GT-mask result of the same editor, in units of the drag length (lower is better).')
for protocol in ('click', 'text'):
    print(f'\n== {protocol} (both drag directions pooled)')
    print(f'{"editor":6s} {"part":10s} {"raw":>7s} {"repair":>7s} {"repair-raw":>11s} {"95% CI":>18s}')
    for editor in ('lbs', 'arap', 'asap'):
        rs = [r for r in rows if r['protocol'] == protocol and r['editor'] == editor]
        for part in ('target', 'background'):
            raw = per_object(rs, f'raw_{part}')
            rep = per_object(rs, f'repair_{part}')
            diff = {o: (raw[o][0], rep[o][1] - raw[o][1]) for o in raw}
            lo, hi = boot(diff)
            print(f'{editor:6s} {part:10s} {macro(raw):7.3f} {macro(rep):7.3f} {macro(diff):+11.3f} [{lo:+.3f}, {hi:+.3f}]')
