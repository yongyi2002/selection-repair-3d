"""Descriptive paired click comparison on the frozen 30 seen-train pilot objects.

This analysis cannot select a threshold or modify any acceptance gate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--rules', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rules = json.loads(args.rules.read_text())
    audit = json.loads(args.audit.read_text())
    assert sha(args.rules) == audit['rules_sha256']
    assert audit['selected_threshold'] == 0.25 and audit['confirmation_passed']
    ids = rules['pilot_ids']
    assert len(ids) == len(set(ids)) == 30
    config = json.loads((args.candidate.parent/'run_config.json').read_text())
    assert set(config['object_ids']) == set(ids)
    assert config['models']['box_threshold'] == 0.25
    # Check every object's split before reading any semantic arrays.
    for oid in ids:
        for root in (args.reference, args.candidate):
            meta = json.loads((root/oid/'meta.json').read_text())
            assert meta['split'] == 'train' and meta['seen']
    rows = []
    for oid in ids:
        old, new = args.reference/oid, args.candidate/oid
        for name in ('points.npy', 'gt_mask_instance.npy', 'clicks.json', 'prompt_vis_click.npy'):
            assert sha(old/name) == sha(new/name), (oid, name)
        meta = json.loads((old/'meta.json').read_text())
        gt = np.load(old/'gt_mask_instance.npy', allow_pickle=False).astype(bool)
        row = {'object_id': oid, 'category': meta['category'], 'targets': len(gt), 'metrics': {}}
        for definition in ('logit', 'vote'):
            values = {}
            for version, folder in [('v1', old), ('v2', new)]:
                prob = np.load(folder/f'raw_prompt_click_{definition}.npy', allow_pickle=False)
                assert prob.shape == gt.shape and np.isfinite(prob).all()
                pred = prob > 0.5
                iou = (pred & gt).sum(1) / np.maximum((pred | gt).sum(1), 1)
                values[version] = {'target_iou': iou.tolist(), 'object_mean_iou': float(iou.mean()),
                                   'empty_targets': int((~pred.any(1)).sum())}
            row['metrics'][definition] = values
        rows.append(row)
    summary = {}
    for definition in ('logit', 'vote'):
        summary[definition] = {}
        for version in ('v1', 'v2'):
            metrics = [r['metrics'][definition][version] for r in rows]
            flat = [i for m in metrics for i in m['target_iou']]
            summary[definition][version] = {
                'object_macro_iou': float(np.mean([m['object_mean_iou'] for m in metrics])),
                'target_macro_iou': float(np.mean(flat)), 'target_median_iou': float(np.median(flat)),
                'empty_targets': sum(m['empty_targets'] for m in metrics)}
        summary[definition]['paired_object_macro_delta'] = (
            summary[definition]['v2']['object_macro_iou'] - summary[definition]['v1']['object_macro_iou'])
    result = {'scope': 'Previously used development objects, all seen-train; descriptive only',
              'participates_in_decision': False, 'threshold': 0.25, 'binarization': 'probability > 0.5',
              'objects': len(rows), 'instance_targets': sum(r['targets'] for r in rows),
              'unchanged_files_verified': ['points.npy','gt_mask_instance.npy','clicks.json','prompt_vis_click.npy'],
              'rules_sha256': sha(args.rules), 'threshold_audit_sha256': sha(args.audit),
              'summary': summary, 'per_object': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'objects': result['objects'], 'instance_targets': result['instance_targets'], 'summary':summary}, indent=2))


if __name__ == '__main__':
    main()
