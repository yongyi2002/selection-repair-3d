import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/srepair-teacher-mpl')
import json,time,hashlib,platform,warnings
from pathlib import Path
import numpy as np
import scipy
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from registered_solver import Graph,solve
R=Path(__file__).resolve().parents[2];O=R/'outputs/edit_teacher_pilot';D=R/'outputs/simulator_v21/data/objects'
reg=json.loads((O/'registration.json').read_text());rows=[];targets=[];objects=[];start=time.perf_counter()
def save(n,v):(O/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
dirs={'x+':[1,0,0],'x-':[-1,0,0],'y+':[0,1,0],'y-':[0,-1,0],'z+':[0,0,1],'z-':[0,0,-1],'xz+':[2**-.5,0,2**-.5],'xz-':[-2**-.5,0,-2**-.5]}
fig=plt.figure(figsize=(15,27));input_hashes={}
for oi,obj in enumerate(reg['objects']):
 oid=obj['object_id'];p=D/oid;m=json.loads((p/'meta.json').read_text())
 if m.get('split')!='train':raise ValueError('Only train allowed')
 for n in ['meta.json','points.npy','gt_mask_instance.npy','clicks.json']:input_hashes[oid+'/'+n]=hashlib.sha256((p/n).read_bytes()).hexdigest()
 xyz=np.load(p/'points.npy').astype(float);gt=np.load(p/'gt_mask_instance.npy').astype(bool);clicks=json.loads((p/'clicks.json').read_text())['instances'];h=float(np.ptp(xyz[:,1]));t0=time.perf_counter();g=Graph(xyz,8);graph_s=time.perf_counter()-t0
 nc,labels=connected_components(g.L,directed=False);objects.append({**obj,'graph_seconds':graph_s,'graph_components':int(nc),'height':h});vis_out=None;vis_note='';mask0=gt[0]
 for ti,mask in enumerate(gt):
  records=[v for v in clicks if v['instance_id']==m['instance_targets'][ti]['instance_id']]
  if len(records)!=1:raise ValueError('Target click mapping ambiguous')
  cc=[c for v in records[0]['per_view'] for c in v['clicks']]
  if len(cc)!=2:raise ValueError('Expected exactly two registered clicks')
  inds=np.array([c['point_index'] for c in cc],int)
  if np.any(inds<0) or np.any(inds>=len(xyz)):raise ValueError('Bad control indices')
  control=np.zeros(len(xyz),bool);control[inds]=True;handle=mask|control
  dist=cKDTree(xyz[mask]).query(xyz)[0];anchors=~mask&~control&(dist>.15*h)
  unconstrained=[int(k) for k in range(nc) if not np.any((labels==k)&(handle|anchors))]
  target={**obj,'target_index':ti,'instance_id':m['instance_targets'][ti]['instance_id'],'target_name':m['instance_targets'][ti]['name'],'n_target':int(mask.sum()),'n_anchor':int(anchors.sum()),'n_free':int((~(handle|anchors)).sum()),'control_indices':inds.tolist(),'controls_outside_gt':int((~mask[inds]).sum()),'distinct_controls':len(set(inds.tolist())),'max_xyz_snap_distance_over_height':float(np.max(np.linalg.norm(xyz[inds]-np.array([c['xyz'] for c in cc]),axis=1))/h),'unconstrained_components':unconstrained,'excluded_empty_anchor':not bool(anchors.any())};targets.append(target)
  if not anchors.any():
   if ti==0:vis_note='Excluded: empty anchor'
   continue
  for fraction in reg['length_height_ratios']:
   for dn,direction in dirs.items():
    offset=np.asarray(direction)*fraction*h;t=time.perf_counter();row={'object_id':oid,'target_index':ti,'direction':dn,'length_height_ratio':fraction}
    try:
     with warnings.catch_warnings(record=True) as ws:
      warnings.simplefilter('always');out=solve(g,handle,anchors,offset,False,20)
     row['solve_seconds']=time.perf_counter()-t
     if not np.isfinite(out).all():raise ValueError('Non-finite result')
     disp=out-xyz;length=np.linalg.norm(offset);i,j=g.e.T;orig=np.linalg.norm(g.d0,axis=1);changed=np.linalg.norm(out[i]-out[j],axis=1)
     row.update(status='ok',warnings=[str(w.message) for w in ws],control_max_error=float(np.max(np.linalg.norm(disp[inds]-offset,axis=1))/length),anchor_max_displacement=float(np.max(np.linalg.norm(disp[anchors],axis=1))/length),target_max_error=float(np.max(np.linalg.norm(disp[mask]-offset,axis=1))/length),max_displacement_over_drag=float(np.max(np.linalg.norm(disp,axis=1))/length),edge_relative_change_mean=float(np.mean(np.abs(changed-orig)/np.maximum(orig,1e-12))),free_point_rms_over_drag=float(np.sqrt(np.mean(np.sum(disp[~(handle|anchors)]**2,axis=1)))/length) if np.any(~(handle|anchors)) else 0.)
     if ti==0 and fraction==.15 and dn=='x+':vis_out=out;vis_note='GT target + controls / +x 0.15h'
    except Exception as e:
     row.update(status='failed',solve_seconds=time.perf_counter()-t,error=str(e))
     if ti==0 and fraction==.15 and dn=='x+':vis_note='Solver failure: '+str(e)
    rows.append(row)
 for col,(pts,title) in enumerate([(xyz,'Original'),(vis_out if vis_out is not None else xyz,'Reference')]):
  ax=fig.add_subplot(9,4,2*oi+col+1,projection='3d');ax.scatter(*pts.T,c=np.where(mask0,'#e98138','#58849b'),s=.6,alpha=.8);ax.set_title(obj['category']+' '+oid[:6]+' '+title+'\n'+(vis_note if col else 'First registered target'),fontsize=7);ax.set_axis_off();ax.view_init(18,-55);ax.set_box_aspect((1,1,1));center=(xyz.max(0)+xyz.min(0))/2;radius=max(np.ptp(xyz,axis=0))*.7
  ax.set_xlim(center[0]-radius,center[0]+radius);ax.set_ylim(center[1]-radius,center[1]+radius);ax.set_zlim(center[2]-radius,center[2]+radius)
 save('rows.json',rows);save('targets.json',targets);save('objects.json',objects);save('status.json',{'stage':'running','objects_completed':oi+1,'total_objects':18,'solves':len(rows),'elapsed_seconds':time.perf_counter()-start})
 print(obj['category'],oid[:8],len(gt),'targets',len(rows),'solves',round(time.perf_counter()-start,1),'seconds',flush=True)
fig.tight_layout();fig.savefig(O/'first_targets.png',dpi=130);plt.close(fig)
save('input_hashes.json',input_hashes)
ok=[r for r in rows if r['status']=='ok'];times=[r['solve_seconds'] for r in ok]
summary={'scope':'Train-only teacher diagnostics, not training labels; no model trained','protocol_commit':reg['protocol_commit'],'objects':len(objects),'targets':len(targets),'excluded_empty_anchor':sum(t['excluded_empty_anchor'] for t in targets),'targets_with_unconstrained_components':sum(bool(t['unconstrained_components']) for t in targets),'targets_with_outside_controls':sum(t['controls_outside_gt']>0 for t in targets),'targets_with_duplicate_controls':sum(t['distinct_controls']<2 for t in targets),'solves':len(rows),'successful_solves':len(ok),'failed_solves':len(rows)-len(ok),'median_solve_seconds':float(np.median(times)),'p95_solve_seconds':float(np.quantile(times,.95)),'max_control_error_over_drag':max(r['control_max_error'] for r in ok),'max_anchor_displacement_over_drag':max(r['anchor_max_displacement'] for r in ok),'max_displacement_over_drag':max(r['max_displacement_over_drag'] for r in ok),'estimated_39744_serial_seconds_mean':float(np.mean(times)*39744),'elapsed_seconds':time.perf_counter()-start,'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'threads_env':{k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']}}}
save('summary.json',summary);save('status.json',{'stage':'complete','objects_completed':18,'elapsed_seconds':time.perf_counter()-start});print(json.dumps(summary,indent=2),flush=True)
