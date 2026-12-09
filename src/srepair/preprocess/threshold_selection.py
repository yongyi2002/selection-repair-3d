"""Auditable threshold selection on a preregistered 6/24 development split."""
import numpy as np


def collisions(prob, gt, visible):
    hard, near = set(), set()
    details=[]
    if not np.any(visible):raise ValueError('No visible points for collision audit')
    for i in range(len(prob)):
        for j in range(i):
            if np.array_equal(gt[i],gt[j]):continue
            a,b=prob[i]>.5,prob[j]>.5
            union=int((a|b).sum());iou=float((a&b).sum()/union) if union else 1.
            mae=float(np.abs(prob[i].astype(float)-prob[j])[visible].mean())
            exact=bool(np.array_equal(a,b));close=iou>=.95 and mae<=.01
            if exact:hard.update([i,j])
            if close:near.update([i,j])
            if exact or close:details.append({'targets':[j,i],'hard':exact,'near':close,'mask_iou':iou,'soft_mae':mae})
    pred=prob>.5
    ious=(pred&gt).sum(1)/np.maximum((pred|gt).sum(1),1)
    return {'targets':len(prob),'hard_targets':len(hard),'near_targets':len(near),
            'empty_targets':int((~pred.any(1)).sum()),'object_iou':float(ious.mean()),
            'target_ious':ious.tolist(),'pairs':details}


def aggregate(records, ids):
    rows = [records[x] for x in ids]
    n = sum(r['targets'] for r in rows)
    if not n:
        raise ValueError('No targets')
    counts = {key: sum(r[key] for r in rows)
              for key in ('hard_targets', 'near_targets', 'empty_targets')}
    return {'objects': len(rows), 'targets': n, **counts,
            'iou': float(np.mean([r['object_iou'] for r in rows])),
            **{key: counts[key + '_targets'] / n for key in ('hard', 'near', 'empty')}}


# Approved numerical protocol. Changing it requires a new preregistration.
APPROVED = {
    'frozen': True, 'candidate_thresholds': [.25, .30, .35],
    'ranking': 'iou_minus_weighted_hard_collision', 'collision_weight': 1.0,
    'tie_tolerance': .005, 'tie_break': 'lower_threshold',
    'max_tuning_iou_drop': .01, 'max_tuning_hard_increase_count': 0,
    'max_confirmation_iou_drop': .01,
    'max_confirmation_hard_increase_count': 2,
    'max_confirmation_near_increase_count': 2,
    'hard_collision_ceiling': .5,
    'confirmation_object_count': 24, 'confirmation_target_count': 95,
    'empty_B': {'scope': 'confirmation', 'max_count': 1, 'participates_in_decision': True},
    'empty_A': {'scope': 'confirmation', 'max_increase_count': 2, 'participates_in_decision': False},
    'failure_action': 'retain_complete_v1',
}


def validate_rules(rules):
    for key, value in APPROVED.items():
        if rules.get(key) != value:
            raise ValueError('Missing or changed approved rule: ' + key)
    for key in ('reference_label', 'reference_hashes_sha256', 'decision_record_sha256',
                'original_pilot_plan_sha256'):
        if not rules.get(key):
            raise ValueError('Missing provenance: ' + key)
    p, t, c = (rules.get(k, []) for k in ('pilot_ids', 'tuning_ids', 'confirmation_ids'))
    if (len(p) != 30 or len(set(p)) != 30 or len(t) != 6 or len(set(t)) != 6
            or len(c) != 24 or len(set(c)) != 24 or set(t) & set(c) or set(t+c) != set(p)):
        raise ValueError('Expected exact disjoint 6/24 partition of 30 pilot objects')
    obsolete = ('max_empty_fraction', 'min_tuning_iou_gain', 'min_tuning_hard_reduction',
                'min_confirmation_hard_reduction', 'min_confirmation_near_reduction')
    if any(k in rules for k in obsolete):
        raise ValueError('Obsolete improvement rules must not be mixed with this protocol')


def select(rules, reference, candidates, original_gates):
    validate_rules(rules)
    tuning, confirm = rules['tuning_ids'], rules['confirmation_ids']
    ref_t, ref_c = aggregate(reference, tuning), aggregate(reference, confirm)
    if ref_c['objects'] != 24 or ref_c['targets'] != 95:
        raise ValueError('Confirmation reference must contain exactly 24 objects and 95 targets')
    for threshold in rules['candidate_thresholds']:
        for oid in rules['pilot_ids']:
            if candidates[threshold][oid]['targets'] != reference[oid]['targets']:
                raise ValueError('Candidate target counts differ from paired reference')
    summaries, eligible = {}, []
    # Only the six tuning objects select the candidate. No empty-target gate here.
    for threshold in rules['candidate_thresholds']:
        t = aggregate(candidates[threshold], tuning)
        good = (t['iou'] >= ref_t['iou'] - rules['max_tuning_iou_drop'] and
                t['hard_targets'] <= ref_t['hard_targets'])
        score = t['iou'] - rules['collision_weight'] * t['hard']
        summaries[str(threshold)] = {'tuning': t, 'eligible': good, 'score': score}
        if good:
            eligible.append(threshold)
    chosen, passed, checks, supplementary = None, False, {}, {}
    if eligible:
        best = max(summaries[str(x)]['score'] for x in eligible)
        # Strictly less than 0.5 percentage points, not less than or equal.
        tied = [x for x in eligible if best - summaries[str(x)]['score'] < rules['tie_tolerance']]
        chosen = min(tied)
        c = aggregate(candidates[chosen], confirm)
        all_stats = aggregate(candidates[chosen], rules['pilot_ids'])
        checks = {
            'confirmation_iou': c['iou'] >= ref_c['iou'] - rules['max_confirmation_iou_drop'],
            'confirmation_hard_count': c['hard_targets'] <= ref_c['hard_targets'] + 2,
            'confirmation_near_count': c['near_targets'] <= ref_c['near_targets'] + 2,
            'hard_collision_ceiling': all_stats['hard'] <= rules['hard_collision_ceiling'],
            'empty_B_confirmation_only': c['empty_targets'] <= 1,
            'original_30_gates': original_gates[chosen]['pass'],
        }
        supplementary = {'empty_A': {
            'scope': 'confirmation', 'objects': c['objects'], 'targets': c['targets'],
            'observed_count': c['empty_targets'], 'reference_count': ref_c['empty_targets'],
            'allowed_count': ref_c['empty_targets'] + 2,
            'passed': c['empty_targets'] <= ref_c['empty_targets'] + 2,
            'participates_in_decision': False,
        }}
        passed = all(checks.values())
        summaries[str(chosen)].update(confirmation=c, all_objects=all_stats)
    return {'selected_threshold': chosen, 'confirmation_passed': passed, 'checks': checks,
            'supplementary_analysis': supplementary,
            'reference_tuning': ref_t, 'reference_confirmation': ref_c, 'candidates': summaries,
            'outcome': 'v2_pilot_passed' if passed else 'retain_complete_v1',
            'fallback_configuration': None if passed else 'tiny + ViT-B + original queries + original v1 data',
            'no_fallback_after_confirmation': True, 'bulk_authorized': False}
