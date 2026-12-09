"""Revision-4 GT-conditioned reference; no prediction-dependent filtering."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from frozen_solver import Graph, solve

DIRECTIONS = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1],
                       [2**-.5,0,2**-.5],[-2**-.5,0,-2**-.5]],dtype=float)
FRACTIONS = (.05, .15)

def constraints(points, mask, control_indices, height):
    mask=np.asarray(mask,dtype=bool)
    controls=np.zeros(len(points),dtype=bool)
    ids=np.asarray(control_indices,dtype=int)
    if ids.size==0 or np.any(ids<0) or np.any(ids>=len(points)):
        raise ValueError('Invalid control indices')
    controls[ids]=True
    dist=cKDTree(points[mask]).query(points)[0] if mask.any() else np.full(len(points),np.inf)
    return mask|controls, ~(mask|controls)&(dist>.15*height), controls

def generate_target(graph, mask, indices, height, solve_fn=solve):
    if not np.isfinite(height) or height<=0: raise ValueError('Invalid object height')
    handle,anchors,controls=constraints(graph.p,mask,indices,height)
    nc,labels=connected_components(graph.L,directed=False)
    unbound=[i for i in range(nc) if not np.any((labels==i)&(handle|anchors))]
    info={'distinct_controls':np.flatnonzero(controls).tolist(),
          'controls_outside_gt':int(np.sum(controls&~mask)),
          'anchor_count':int(anchors.sum()),'unconstrained_components':unbound}
    reasons=[]
    if not anchors.any(): reasons.append('empty_anchor_set')
    if unbound: reasons.append('unconstrained_component')
    if reasons: return None,{**info,'valid':False,'reasons':reasons}
    outputs=[];times=[]
    import time
    for fraction in FRACTIONS:
        for direction in DIRECTIONS:
            d=direction*fraction*height;t=time.perf_counter()
            try:
                out=solve_fn(graph,handle,anchors,d,False,20)
                if out.shape!=graph.p.shape or not np.isfinite(out).all():
                    raise ValueError('Non-finite or malformed solve')
            except Exception as exc:
                return None,{**info,'valid':False,'reasons':['failed_reference_solve'],
                             'failed_drag_index':len(outputs),'error':str(exc),
                             'completed_solves_discarded':len(outputs)}
            outputs.append(out);times.append(time.perf_counter()-t)
    out=np.stack(outputs)
    drags=np.concatenate([DIRECTIONS*f*height for f in FRACTIONS])
    info.update(valid=True,reasons=[],solve_seconds=times,
        control_max_error=float(np.max(np.linalg.norm(out[:,controls]-graph.p[controls]-drags[:,None],axis=-1))),
        anchor_max_displacement=float(np.max(np.linalg.norm(out[:,anchors]-graph.p[anchors],axis=-1))))
    return {'positions':out,'drags':drags,'control_indices':np.flatnonzero(controls)},info
