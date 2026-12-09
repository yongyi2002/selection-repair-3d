import os
os.environ['MPLCONFIGDIR']='/tmp/srepair-teacher-mpl'
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from registered_solver import Graph,solve
R=Path(__file__).resolve().parents[2];O=R/'outputs/edit_teacher_pilot';D=R/'outputs/simulator_v21/data/objects';reg=json.loads((O/'registration.json').read_text());targets=json.loads((O/'targets.json').read_text());fig=plt.figure(figsize=(15,27))
for oi,o in enumerate(reg['objects']):
 p=D/o['object_id'];xyz=np.load(p/'points.npy').astype(float);gt=np.load(p/'gt_mask_instance.npy')[0].astype(bool);t=next(t for t in targets if t['object_id']==o['object_id'] and t['target_index']==0);c=np.zeros(len(xyz),bool);c[t['control_indices']]=True;h=np.ptp(xyz[:,1]);anchor=~gt&~c&(cKDTree(xyz[gt]).query(xyz)[0]>.15*h);out=solve(Graph(xyz),gt|c,anchor,np.array([.15*h,0,0]),False,20)
 for col,(pts,label) in enumerate([(xyz,'Original'),(out,'Reference +x 0.15h')]):
  ax=fig.add_subplot(9,4,2*oi+col+1,projection='3d');v=pts[:,[0,2,1]];ax.scatter(*v.T,c=np.where(gt,'#e98138','#58849b'),s=1,alpha=.8);ax.scatter(*v[c].T,c='#c02260',s=12,marker='x');ax.set_title(o['category']+' '+o['object_id'][:6]+' / '+label,fontsize=7);ax.set_axis_off();ax.view_init(15,-60);ax.set_box_aspect((1,1,1));orig=xyz[:,[0,2,1]];center=(orig.max(0)+orig.min(0))/2;radius=max(np.ptp(orig,axis=0))*.6
  ax.set_xlim(center[0]-radius,center[0]+radius);ax.set_ylim(center[1]-radius,center[1]+radius);ax.set_zlim(center[2]-radius,center[2]+radius)
fig.tight_layout();fig.savefig(O/'first_targets.png',dpi=130)
