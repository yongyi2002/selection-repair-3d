"""Read-only real-click editing inputs. Inherits frozen feature arithmetic.

No simulator input, training, split relabeling, or numeric implementation changes.
Held-out construction requires an explicit future-stage caller authorization flag.
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .b_data import EditObjects, NEIGHBORS
from srepair.preprocess.dino_pca import project
from srepair.preprocess.e7_subsets import file_sha256

FILES = ('meta.json','points.npy','feat_vis.npy','dino_feat.npy',
         'gt_mask_instance.npy','raw_prompt_click_logit.npy','prompt_vis_click.npy')

class RealClickEditObjects(EditObjects):
    def __init__(self,*args,split='val',allow_heldout=False,**kwargs):
        if split not in ('val','edit_holdout') or (split=='edit_holdout' and not allow_heldout):
            raise ValueError('Explicit stage-specific held-out release required')
        self.split=split;self.files_read={}
        super().__init__(*args,**kwargs)
        if set(self.repair_probabilities)!={0,1,2} or self.crossfit_paths:
            raise ValueError('Evaluation requires exactly three frozen repair inputs, no train crossfit')
        for oid in self.ids:
            if Path(oid).name!=oid or oid in ('.','..'):raise ValueError('Unsafe ID')
            audit=self.reference_root/'objects'/oid/'audit.json';self.files_read[str(audit)]=file_sha256(audit)
    def _load(self,path):
        self.files_read[str(path)]=file_sha256(path)
        return np.load(path,allow_pickle=False)
    def object(self,oid):
        if oid not in self.ids:raise ValueError('Object outside admitted population')
        if oid in self._cache:return self._cache[oid]
        f=self.objects_root/oid;mp=f/'meta.json';self.files_read[str(mp)]=file_sha256(mp)
        meta=json.loads(mp.read_text())
        if meta['object_id']!=oid or meta['split']!=self.split or meta['seen'] is not True:raise ValueError('Metadata identity/split mismatch')
        if self.split=='edit_holdout':
            if 'prompt_version' in meta or meta.get('input_protocol_version')!='post_freeze_click_v2_cpu':raise ValueError('Held-out input protocol mismatch')
        elif meta.get('prompt_version')!='v2':raise ValueError('Seen-val prompt_version mismatch')
        t=len(meta['instance_targets']);n=2048
        def array(name,shape,binary=False,probability=False):
            v=self._load(f/name)
            if v.shape!=shape or not np.isfinite(v).all():raise ValueError('Bad shape/nonfinite '+name)
            if binary and not np.isin(v,[0,1]).all():raise ValueError('Nonbinary '+name)
            if probability and ((v<0)|(v>1)).any():raise ValueError('Probability range '+name)
            return v
        points=array('points.npy',(n,3))
        if points.dtype!=np.float32:raise ValueError('Delivered points must be float32')
        xyz=points.astype(np.float64);fv=array('feat_vis.npy',(n,),binary=True).astype(bool)
        vis=array('prompt_vis_click.npy',(t,n),binary=True).astype(bool)
        gt=array('gt_mask_instance.npy',(t,n),binary=True).astype(bool)
        raw=array('raw_prompt_click_logit.npy',(t,n),probability=True).astype(np.float64)
        feat=array('dino_feat.npy',(n,384))
        if np.any(vis & ~fv) or np.any(raw[~vis]!=0) or np.any(feat[~fv]!=0):raise ValueError('Visibility contract')
        height=float(np.ptp(xyz[:,1]))
        if height<=0:raise ValueError('Zero height')
        a={'meta':meta,'xyz':xyz,'height':height,'feat_vis':fv,
           'dino':(project(feat,fv,*self.pca)/self.scale).astype(np.float32),
           'neighbors':cKDTree(xyz).query(xyz,k=NEIGHBORS)[1],'gt':gt,'raw':raw}
        for seed,folder in self.repair_probabilities.items():
            v=self._load(folder/(oid+'.npy'))
            if v.shape!=(t,n) or v.dtype!=np.float32 or not np.isfinite(v).all() or ((v<0)|(v>1)).any():raise ValueError('Repair probability format')
            a[f'repair{seed}']=v.astype(np.float64)
        self._cache[oid]=a
        return a
    def reference(self,oid,target):
        if oid not in self.ids or target not in self.valid[oid]:raise ValueError('Invalid common target')
        path=self.reference_root/'objects'/oid/f'target_{target:04d}.npz'
        self.files_read[str(path)]=file_sha256(path)
        with np.load(path,allow_pickle=False) as z:
            x=z['positions'];d=z['drags'];c=z['control_indices']
        if x.shape!=(16,2048,3) or x.dtype!=np.float64 or d.shape!=(16,3) or not np.isfinite(x).all() or not np.isfinite(d).all() or np.any(np.linalg.norm(d,axis=1)<=0):raise ValueError('Bad reference/drags')
        if c.ndim!=1 or c.dtype.kind not in 'iu' or len(c)==0 or len(set(c.tolist()))!=len(c) or np.any((c<0)|(c>=2048)):raise ValueError('Bad controls')
        return x,d,c

def seen_val_store(cfg,split,ids=None):
    """Rehearsal caller only: no original-test or new-held-out fallback."""
    if split!='val':raise ValueError('Rehearsal accepts original seen val only')
    rows=json.loads(Path(cfg.manifest).read_text())['objects']
    accepted=sorted(r['object_id'] for r in rows if r['split']=='val' and r['seen'])
    if ids is not None and not set(ids)<=set(accepted):raise ValueError('Unadmitted val IDs')
    pca=json.loads((Path(cfg.base_run)/'pca.json').read_text())
    return RealClickEditObjects(cfg.objects,cfg.val_references,Path(cfg.base_run)/'pca.npz',pca['feature_scale'],
       accepted if ids is None else ids,repair_probabilities={int(s):Path(r)/'val/identity' for s,r in cfg.repair_runs.items()},split='val')
