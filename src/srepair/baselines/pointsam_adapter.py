"""GT-free Point-SAM adaptation. Never call the GT-sampling model.forward.

Text mask probabilities become logits. Unknown points become negative evidence:
the official mask encoder has no visibility channel. Text mode/top-k must be
chosen on seen validation and frozen before test.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def exact_clicks(document, instance_id):
    """Original ray/depth xyz in stored order; point_index is never used."""
    records = [r for r in document['instances'] if r['instance_id'] == instance_id]
    if len(records) != 1:
        raise ValueError('Expected exactly one record for instance_id')
    record = records[0]
    if [r['view'] for r in record['per_view']] != record['views']:
        raise ValueError('Stored click views/order disagree')
    a = np.asarray([c['xyz'] for v in record['per_view'] for c in v['clicks']],np.float32)
    if a.ndim != 2 or a.shape[1] != 3 or not len(a) or not np.isfinite(a).all():
        raise ValueError('Nonempty finite exact xyz clicks required')
    return a


@dataclass(frozen=True)
class PointCloudNormalization:
    center: np.ndarray
    scale: float

    @classmethod
    def fit(cls, points):
        a = np.asarray(points,np.float32)
        if a.ndim != 2 or a.shape[1] != 3 or not len(a) or not np.isfinite(a).all():
            raise ValueError('Expected finite (N,3) cloud')
        center = a.mean(0)
        scale = float(np.linalg.norm(a-center,axis=1).max())
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Point cloud must have nonzero extent')
        return cls(center,scale)

    def apply(self, points):
        return ((np.asarray(points,np.float32)-self.center)/self.scale).astype(np.float32)


def text_prompts(probability, visible, points, mode, top_k=4, epsilon=1e-4):
    p,v = np.asarray(probability,np.float32),np.asarray(visible,bool)
    if p.shape != (len(points),) or v.shape != p.shape:
        raise ValueError('Text score/visibility shape mismatch')
    if not np.isfinite(p).all() or np.min(p)<0 or np.max(p)>1:
        raise ValueError('Expected prompt probabilities in [0,1]')
    if mode == 'mask':
        q = np.clip(np.where(v,p,0),epsilon,1-epsilon)
        return np.empty((0,3),np.float32),np.empty(0,np.int64),np.log(q/(1-q))
    if mode == 'topk':
        if top_k<1: raise ValueError('top_k must be positive')
        eligible = np.flatnonzero(v & (p>0))
        selected = eligible[np.argsort(-p[eligible],kind='stable')[:top_k]]
        return np.asarray(points,np.float32)[selected],np.ones(len(selected),np.int64),None
    raise ValueError('mode must be mask or topk')


def select_predicted_quality(masks, quality):
    """Select predicted IoU only. Accept no ground truth argument."""
    m,q = np.asarray(masks),np.asarray(quality)
    if m.ndim==3 and m.shape[0]==1: m=m[0]
    if q.ndim==2 and q.shape[0]==1: q=q[0]
    if m.ndim!=2 or q.shape!=(len(m),) or not np.isfinite(m).all() or not np.isfinite(q).all():
        raise ValueError('Expected finite (K,N) logits and (K,) quality')
    i = int(q.argmax())
    return m[i].astype(np.float32),{'selected_index':i,'quality':q.tolist()}


class PointSamAdapter:
    """Backend implements encode(xyz,rgb), predict(coords,labels,mask)."""
    def __init__(self, backend): self.backend=backend

    def set_pointcloud(self, points, rgb):
        # Text must not depend on GT-assisted click coordinates. Clicks later
        # receive this exact geometry-only transform, without clipping/snapping.
        self.normalization=PointCloudNormalization.fit(points)
        self.points=self.normalization.apply(points)
        rgb=np.asarray(rgb,np.float32)
        if rgb.shape!=self.points.shape or not np.isfinite(rgb).all() or rgb.min()<0 or rgb.max()>1:
            raise ValueError('Expected finite RGB in [0,1], one row per point')
        self.backend.encode(self.points,rgb)

    def _predict(self, coords, labels, mask):
        logits,record=select_predicted_quality(*self.backend.predict(coords,labels,mask))
        if logits.shape!=(len(self.points),):
            raise ValueError('Point-SAM changed sampled point order/length')
        return logits,record

    def click(self, document, instance_id):
        xyz=exact_clicks(document,instance_id)
        logits,record=self._predict(self.normalization.apply(xyz),np.ones(len(xyz),np.int64),None)
        return logits,{**record,'prompt_kind':'exact_xyz_clicks','prompt_count':len(xyz),'xyz':xyz.tolist()}

    def text(self, probability, visible, mode='mask', top_k=4):
        coords,labels,mask=text_prompts(probability,visible,self.points,mode,top_k)
        if mode=='topk' and not len(coords):
            return np.full(len(self.points),-20,np.float32),{'prompt_kind':mode,'prompt_count':0,'status':'no_positive_prompt'}
        logits,record=self._predict(coords,labels,mask)
        return logits,{**record,'prompt_kind':mode,'prompt_count':len(coords),'top_k':top_k if mode=='topk' else None}
