"""Headroom and gate signals for choosing raw vs repaired per target (seen val, descriptive).

Oracle: per target, keep whichever of raw (registered baseline threshold) and
repaired (frozen threshold) has higher IoU. This uses GT and is an upper bound,
not a method. Gate signals use no GT; AUC measures how well each separates
targets where raw beats repaired.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO, OBJECTS = Path(sys.argv[1]), Path(sys.argv[2])
GT = {'text': 'gt_mask_set.npy', 'click': 'gt_mask_instance.npy'}
ARM = {'text': 'B01', 'click': 'B02'}
RAW_THR = {'text': 0.5, 'click': 0.1}
registry = json.loads((REPO / 'docs/seed_registry_b_models.json').read_text())


def iou(m, g):
    u = (m | g).sum()
    return (m & g).sum() / u if u else 1.0


def auc(score, label):
    score, label = np.asarray(score), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if not len(pos) or not len(neg):
        return float('nan')
    greater = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    return float(greater)


for protocol in ('text', 'click'):
    runs = sorted((r for r in registry if r['arm'] == ARM[protocol]), key=lambda r: r['seed'])
    dirs = [REPO / r['run'] for r in runs]
    thr = [json.loads((d / 'results.json').read_text())['output_threshold'] for d in dirs]
    oids = sorted(json.loads((dirs[0] / 'val/identity/config.json').read_text())['objects'])
    per_obj = {'repair': {}, 'oracle': {}}
    cat_of = {}
    feats = {'size_ratio': [], 'agreement_iou': [], 'raw_mean_conf': [], 'repair_mean_conf': []}
    labels, gains = [], []
    for oid in oids:
        f = OBJECTS / oid
        meta = json.loads((f / 'meta.json').read_text())
        cat_of[oid] = meta['category']
        gt = np.load(f / GT[protocol]).astype(bool)
        raw = np.load(f / f'raw_prompt_{protocol}_logit.npy')
        seed_rep, seed_orc = [], []
        for d, t in zip(dirs, thr):
            rep = np.load(d / 'val/identity' / f'{oid}.npy')
            r_iou, o_iou = [], []
            for i in range(len(gt)):
                rm, pm = raw[i] >= RAW_THR[protocol], rep[i] >= t
                a, b = iou(rm, gt[i]), iou(pm, gt[i])
                r_iou.append(b)
                o_iou.append(max(a, b))
                labels.append(a > b + 0.02)
                gains.append(a - b)
                feats['size_ratio'].append(np.log((pm.sum() + 1) / (rm.sum() + 1)))
                feats['agreement_iou'].append(iou(rm, pm))
                feats['raw_mean_conf'].append(raw[i][rm].mean() if rm.any() else 0.0)
                feats['repair_mean_conf'].append(rep[i][pm].mean() if pm.any() else 0.0)
            seed_rep.append(np.mean(r_iou))
            seed_orc.append(np.mean(o_iou))
        per_obj['repair'][oid] = np.mean(seed_rep)
        per_obj['oracle'][oid] = np.mean(seed_orc)

    def macro(v):
        cats = {}
        for o, x in v.items():
            cats.setdefault(cat_of[o], []).append(x)
        return np.mean([np.mean(x) for x in cats.values()])

    labels = np.asarray(labels)
    print(f'[{protocol}] target-seed rows {len(labels)}; raw better by >0.02 in {labels.mean():.1%}')
    print(f'  repair (frozen) macro IoU {macro(per_obj["repair"]):.4f}; per-target oracle {macro(per_obj["oracle"]):.4f} '
          f'(headroom +{100 * (macro(per_obj["oracle"]) - macro(per_obj["repair"])):.2f} pp, uses GT)')
    for name, v in feats.items():
        a = auc(v, labels)
        print(f'  gate signal {name:16s} AUC for "raw better" = {a:.3f} (or {1 - a:.3f} reversed)')
