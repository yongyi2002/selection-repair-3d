"""Val-only demo adapter; no GT, teacher arrays, scoring or training."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from srepair.preprocess.dino_pca import project
from frozen_edit.b_data import EditObjects
from frozen_edit.b_networks import EditNet
from frozen_edit.c_comparators import prepare_graph, hard_arap_drag, prepare_soft_arap

EXPECTED = {
    'A': '3d100e909ecc72d2b68d26e535c92e0dbc622fa34a42e019773ed29366c79e90',
    'B': '02b89b0de77398bc7665213ecb5918f4ae49f7e74367a4c51b26af427797e5f8',
}
PCA_HASH = '4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913'

def registered_drag(direction, fraction):
    direction = np.asarray(direction, dtype=np.float64)
    if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-8:
        raise ValueError('Invalid drag direction')
    unit = direction / np.linalg.norm(direction)
    allowed = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1],
                        [2**-.5,0,2**-.5],[-2**-.5,0,-2**-.5]])
    if fraction not in (.05, .15) or not np.any(np.all(np.isclose(allowed, unit, rtol=0, atol=1e-12), axis=1)):
        raise ValueError('Use one of the 16 registered drags: eight directions at 5% or 15% height')
    return unit

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class DragEditor:
    def __init__(self, config):
        torch.set_num_threads(2)
        folder = Path(__file__).parent / 'frozen_edit'
        manifest = json.loads((folder/'manifest.json').read_text())
        for name, digest in manifest['files'].items():
            if sha(folder/name) != digest:
                raise ValueError('Frozen editing source changed: '+name)
        root=Path(__file__).resolve().parents[2]
        for name,digest in manifest['dependencies'].items():
            if sha(root/name)!=digest:
                raise ValueError('Frozen editing dependency changed: '+name)
        self.models = {}
        for name in ('A','B'):
            p = Path(config['edit_checkpoint_'+name])
            if sha(p) != EXPECTED[name]:
                raise ValueError('Unregistered editing checkpoint '+name)
            state = torch.load(p, map_location='cpu', weights_only=True)
            if state['config']['seed'] != 0 or state['config']['network'] != name:
                raise ValueError('Expected editing seed 0')
            m = EditNet(75 if name=='A' else 78, residual=name=='B')
            m.load_state_dict(state['model']); self.models[name] = m.eval()
        pca = Path(config['edit_pca'])
        if sha(pca) != PCA_HASH:
            raise ValueError('Use the registered full-train PCA')
        with np.load(pca, allow_pickle=False) as z:
            self.pca = z['mean'].copy(), z['components'].copy()
        self.scale = 10.693102285014964

    @torch.inference_mode()
    def run(self, folder, target, raw, repaired, threshold, direction, fraction):
        start = time.perf_counter(); folder=Path(folder)
        meta=json.loads((folder/'meta.json').read_text())
        if meta.get('split') != 'val': raise ValueError('Drag demo accepts val only')
        if isinstance(target, bool) or not isinstance(target,int) or not 0<=target<len(meta['instance_targets']):
            raise ValueError('Invalid target')
        direction=registered_drag(direction, fraction)
        xyz=np.load(folder/'points.npy',allow_pickle=False).astype(np.float64)
        height=float(np.ptp(xyz[:,1])); drag=direction/np.linalg.norm(direction)*height*fraction
        # Replay controls come only from clicks.json, never GT masks or references.
        records=json.loads((folder/'clicks.json').read_text())['instances']
        record=records[target]
        if record['instance_id'] != meta['instance_targets'][target]['instance_id']:
            raise ValueError('Click target order mismatch')
        coords=np.asarray([c['xyz'] for v in record['per_view'] for c in v['clicks']],dtype=np.float64)
        nearest=cKDTree(xyz).query(coords)[1]
        recorded=np.asarray([c['point_index'] for v in record['per_view'] for c in v['clicks']])
        if not np.array_equal(nearest, recorded):
            raise ValueError('Nearest sampled controls differ from recorded point_index')
        controls=np.unique(nearest)
        graph=prepare_graph(xyz); timings={}
        positions={}
        for name,p,t in [('Raw + hard ARAP',raw,.1),('Repair + hard ARAP',repaired,threshold)]:
            t0=time.perf_counter();positions[name]=hard_arap_drag(graph,p,controls,drag,t,height).positions
            timings[name]=time.perf_counter()-t0
        t0=time.perf_counter()
        soft=prepare_soft_arap(graph,repaired,controls,100,1).solve(drag).positions
        timings['Repair + soft ARAP']=time.perf_counter()-t0;positions['Repair + soft ARAP']=soft
        fv=np.load(folder/'feat_vis.npy',allow_pickle=False).astype(bool)
        dino=project(np.load(folder/'dino_feat.npy',allow_pickle=False),fv,*self.pca)/self.scale
        a={'xyz':xyz,'height':height,'feat_vis':fv,'dino':dino.astype(np.float32),
           'neighbors':cKDTree(xyz).query(xyz,k=16)[1]}
        # Reuse the frozen feature function without constructing the GT-reading data loader.
        class FeatureView:
            def object(self, oid): return a
        view=FeatureView(); length=np.linalg.norm(drag)
        for name in ('A','B'):
            t0=time.perf_counter()
            x=EditObjects.features(view,'demo',np.asarray(repaired,dtype=np.float64),drag,controls,
                                   None if name=='A' else (soft-xyz)/length)
            u=self.models[name](torch.from_numpy(x[None])).double().numpy()[0]
            y=xyz+u*length; y[controls]=xyz[controls]+drag
            positions['Network '+name]=y;timings['Network '+name]=time.perf_counter()-t0
        if not all(p.shape==xyz.shape and np.isfinite(p).all() for p in positions.values()):
            raise ValueError('Nonfinite editing output')
        timings['total_server']=time.perf_counter()-start
        return {'positions':{k:v.tolist() for k,v in positions.items()},'controls':controls.tolist(),
                'drag':drag.tolist(),'timings':timings,'editing_seed':0,'repair_seed':0,
                'target_index':target,'target_name':meta['instance_targets'][target]['name'],
                'direction':direction.tolist(),'height_fraction':fraction,'torch_threads':torch.get_num_threads(),
                'checkpoint_sha256':EXPECTED,'pca_sha256':PCA_HASH,'lambda':[100,1],
                'adapter_sha256':sha(__file__),
                'frozen_source_manifest_sha256':sha(Path(__file__).parent/'frozen_edit/manifest.json'),
                'scope':'Seen-val development demo; recorded GT-assisted clicks; no GT arrays read. '
                        'Single-drag forward pass, not a bitwise reproduction of batched evaluation. '
                        'Both networks failed the registered held-out success criterion.',
                'off_protocol_drag':False,'gt_read':False,'scored':False}
