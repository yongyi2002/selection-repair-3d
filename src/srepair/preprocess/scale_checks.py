"""Conservative engineering gates; these are not research success criteria."""
import itertools
import numpy as np
from scipy.spatial import cKDTree


def signature(points):
    p=np.asarray(points,float);p=p-p.mean(0);p/=max(np.sqrt((p*p).sum(1).mean()),1e-9)
    values,axes=np.linalg.eigh(p.T@p/len(p));p=p@axes
    descriptor=np.r_[values/max(values.sum(),1e-9),np.quantile(np.linalg.norm(p,axis=1),np.linspace(0,1,17))]
    return p,descriptor


def near_duplicate(points,prior):
    p,d=signature(points)
    candidates=sorted([(float(np.linalg.norm(d-x['descriptor'])),x) for x in prior],key=lambda t:t[0])[:5]
    tree=cKDTree(p)
    for distance,item in candidates:
        if distance>.12:continue
        q=item['canonical'];qt=cKDTree(q)
        # Proper axis rotations handle PCA sign/permutation choices. Degenerate
        # eigenspaces and finite sampling remain limitations; not a proof of uniqueness.
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product((-1,1),repeat=3):
                R=np.eye(3)[:,perm]*np.array(signs)
                if np.linalg.det(R)<0:continue
                moved=p@R
                a=qt.query(moved)[0];b=tree.query(q@R.T)[0]
                mean=float((a.mean()+b.mean())/2);q95=float(max(np.quantile(a,.95),np.quantile(b,.95)))
                if mean<.025 and q95<.065:return item['object_id'],{'mean':mean,'q95':q95}
    return None,{'canonical':p,'descriptor':d}


def pilot_gate(records,failures=0):
    gates={};n=len(records)
    gates['30_complete']=n==30
    gates['at_least_6_categories']=len(set(x['category'] for x in records))>=6
    gates['no_category_below_4_objects']=all(sum(x['category']==c for x in records)>=4 for c in set(x['category'] for x in records))
    gates['runtime_success_at_least_80pct']=n/max(n+failures,1)>=.8
    coverage=np.array([x['coverage'] for x in records]);seconds=np.array([x['seconds'] for x in records])
    gates['median_coverage_at_least_70pct']=bool(len(coverage) and np.median(coverage)>=.7)
    gates['p95_processing_below_10min']=bool(len(seconds) and np.quantile(seconds,.95)<=600)
    gates['projected_500_processing_below_24h']=bool(len(seconds) and seconds.mean()*500<=24*3600)
    stats={}
    for protocol in ('text','click'):
        vals=np.array([t['iou'] for x in records for t in x['metrics'][protocol]])
        stats[protocol]={'targets':len(vals),'median_iou':float(np.median(vals)) if len(vals) else 0,'fraction_iou_at_least_01':float((vals>=.1).mean()) if len(vals) else 0}
        gates[protocol+'_at_least_half_targets_iou_01']=bool(len(vals) and (vals>=.1).mean()>=.5)
        for category in sorted(set(x['category'] for x in records)):
            v=[t['iou'] for x in records if x['category']==category for t in x['metrics'][protocol]]
            gates[protocol+'_'+category+'_median_iou_at_least_005']=bool(len(v) and np.median(v)>=.05)
    collision_targets=0;total_targets=sum(x['set_targets'] for x in records)
    for x in records:
        collision_targets+=len({name for pair in x['hard_prompt_collisions'] for name in pair['targets']})
    gates['no_more_than_half_text_targets_collide']=collision_targets/max(total_targets,1)<=.5
    return {'pass':all(gates.values()),'gates':gates,'prompt_stats':stats,'collision_target_fraction':collision_targets/max(total_targets,1),'estimated_500_processing_hours':float(seconds.mean()*500/3600) if len(seconds) else None,'scope':'Predeclared engineering go/no-go. Not a significance test or proof of learning/scaling benefit. Do not discard individual poor prompts.'}
