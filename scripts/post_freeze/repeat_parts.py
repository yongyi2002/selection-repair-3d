"""Seen-val click targets: how much of the error comes from repeated same-name parts (descriptive)."""
import json
import sys
from pathlib import Path

import numpy as np

REPO, OBJECTS = Path(sys.argv[1]), Path(sys.argv[2])
registry = json.loads((REPO / 'docs/seed_registry_b_models.json').read_text())
runs = sorted((r for r in registry if r['arm'] == 'B02'), key=lambda r: r['seed'])
dirs = [REPO / r['run'] for r in runs]
thr = [json.loads((d / 'results.json').read_text())['output_threshold'] for d in dirs]
oids = sorted(json.loads((dirs[0] / 'val/identity/config.json').read_text())['objects'])


def iou(m, g):
    u = (m | g).sum()
    return (m & g).sum() / u if u else 1.0


rows = []
for oid in oids:
    f = OBJECTS / oid
    meta = json.loads((f / 'meta.json').read_text())
    gt = np.load(f / 'gt_mask_instance.npy').astype(bool)
    names = [t['name'] for t in meta['instance_targets']]
    raw = np.load(f / 'raw_prompt_click_logit.npy')
    reps = [np.load(d / 'val/identity' / f'{oid}.npy') for d in dirs]
    for i, name in enumerate(names):
        siblings = [j for j, n in enumerate(names) if n == name and j != i]
        other = np.zeros(gt.shape[1], bool)
        for j in siblings:
            other |= gt[j] & ~gt[i]
        for rep, t in zip(reps, thr):
            pm = rep[i] >= t
            rm = raw[i] >= 0.1
            rows.append(dict(category=meta['category'], oid=oid, repeated=bool(siblings),
                             iou=iou(pm, gt[i]), raw_iou=iou(rm, gt[i]),
                             spill=(pm & other).sum() / max(pm.sum(), 1),
                             raw_spill=(rm & other).sum() / max(rm.sum(), 1)))

rows_rep = [r for r in rows if r['repeated']]
rows_uni = [r for r in rows if not r['repeated']]
print(f'click target-seed rows: {len(rows)}; on repeated same-name parts: {len(rows_rep)} ({len(rows_rep) / len(rows):.0%})')
for label, rs in (('repeated', rows_rep), ('unique', rows_uni)):
    print(f'  {label:8s} mean IoU raw {np.mean([r["raw_iou"] for r in rs]):.3f} -> repair {np.mean([r["iou"] for r in rs]):.3f}')
print(f'  repeated: share of repaired selection on a sibling part: mean {np.mean([r["spill"] for r in rows_rep]):.1%}, '
      f'raw prompt {np.mean([r["raw_spill"] for r in rows_rep]):.1%}')
print(f'  repeated with >25% of repaired selection on siblings: {np.mean([r["spill"] > 0.25 for r in rows_rep]):.0%}')
cats = sorted({r['category'] for r in rows})
for c in cats:
    rs = [r for r in rows if r['category'] == c]
    rr = [r for r in rs if r['repeated']]
    print(f'  {c:9s} repeated share {len(rr) / len(rs):4.0%}  spill {np.mean([r["spill"] for r in rr]) if rr else 0:5.1%}')
# Error composition of repaired click masks: missed target points vs extra points on siblings vs elsewhere.
fn = fp_sib = fp_other = 0
for oid in oids:
    f = OBJECTS / oid
    meta = json.loads((f / 'meta.json').read_text())
    gt = np.load(f / 'gt_mask_instance.npy').astype(bool)
    names = [t['name'] for t in meta['instance_targets']]
    reps = [np.load(d / 'val/identity' / f'{oid}.npy') for d in dirs]
    for i, name in enumerate(names):
        other = np.zeros(gt.shape[1], bool)
        for j, n in enumerate(names):
            if n == name and j != i:
                other |= gt[j] & ~gt[i]
        for rep, t in zip(reps, thr):
            pm = rep[i] >= t
            union = (pm | gt[i]).sum()
            if not union:
                continue
            fn += (gt[i] & ~pm).sum() / union
            fp_sib += (pm & ~gt[i] & other).sum() / union
            fp_other += (pm & ~gt[i] & ~other).sum() / union
total = fn + fp_sib + fp_other
print(f'error share (per-target, union-normalized): missed target {fn / total:.0%}, '
      f'extra on same-name siblings {fp_sib / total:.0%}, extra elsewhere {fp_other / total:.0%}')
