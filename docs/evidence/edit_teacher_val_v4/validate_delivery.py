from pathlib import Path
import json,hashlib,time
import numpy as np
from scipy.spatial import cKDTree
R=Path('/Users/seraaaaa/Documents/Codex/2026-11-21/ban');O=R/'outputs/edit_teacher_val_v4';D=R/'outputs/simulator_v21/data/objects'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
reg=json.loads((O/'registration.json').read_text());hashes=json.loads((O/'FILES_SHA256.json').read_text());start=time.time()
assert len(reg['inputs'])==55
assert set(hashes)=={str(p.relative_to(O)) for p in (O/'objects').rglob('*') if p.is_file()}
for n,h in hashes.items():assert sha(O/n)==h,n
for n,h in reg['source'].items():assert sha(R/'work/a-edit-teacher-evidence/scripts/a_edit_teacher'/n)==h,n
assert sha(O/'confirmed_decisions.md')==reg['approval']['confirmed_decisions_sha256']
assert sha(R/'outputs/scale_gpu/bulk500.json')==reg['manifest_sha256']
valid=invalid=0;maxctrl=maxanchor=0.;invalids=[]
for oid,inputs in reg['inputs'].items():
 p=D/oid;a=json.loads((O/'objects'/oid/'audit.json').read_text())
 assert a['inputs']==inputs
 for n,h in inputs.items():assert sha(p/n)==h,(oid,n)
 m=json.loads((p/'meta.json').read_text());assert m['split']=='val'
 x=np.load(p/'points.npy').astype(float);gt=np.load(p/'gt_mask_instance.npy').astype(bool)
 clicks=json.loads((p/'clicks.json').read_text())['instances'];assert len(a['targets'])==len(gt)
 height=np.ptp(x[:,1]);drags=np.concatenate([np.array(reg['directions'])*f*height for f in reg['fractions']])
 for t,mask in zip(a['targets'],gt):
  ti=t['target_index'];assert t['instance_id']==m['instance_targets'][ti]['instance_id']
  rec=[c for c in clicks if c['instance_id']==t['instance_id']];assert len(rec)==1
  ids=sorted({c['point_index'] for v in rec[0]['per_view'] for c in v['clicks']})
  assert ids==t['distinct_controls'];control=np.zeros(len(x),bool);control[ids]=1
  distance=cKDTree(x[mask]).query(x)[0];anchors=~(mask|control)&(distance>.15*height)
  assert int(anchors.sum())==t['anchor_count']
  f=O/'objects'/oid/f'target_{ti:04d}.npz'
  if not t['valid']:
   invalid+=1;assert not f.exists();assert t['reasons'], 'Invalid target requires recorded reason'
   if 'empty_anchor_set' in t['reasons']: assert not anchors.any()
   invalids.append({'object_id':oid,'target_index':ti,'reasons':t['reasons']});continue
  valid+=1
  with np.load(f,allow_pickle=False) as z:
   assert set(z.files)=={'positions','drags','control_indices'}
   y=z['positions'];assert y.shape==(16,len(x),3) and y.dtype==np.float64 and np.isfinite(y).all()
   np.testing.assert_array_equal(z['control_indices'],ids);np.testing.assert_array_equal(z['drags'],drags)
   ce=float(np.max(np.abs(y[:,ids]-x[ids]-drags[:,None])));ae=float(np.max(np.abs(y[:,anchors]-x[anchors])))
   assert ce<1e-12 and ae==0
   # All hard GT handles must follow the drag, in the original point order.
   assert np.max(np.abs(y[:,mask]-x[mask]-drags[:,None]))<1e-12
   maxctrl=max(maxctrl,ce);maxanchor=max(maxanchor,ae)
summary=json.loads((O/'summary.json').read_text());assert valid==summary['valid_targets'] and invalid==summary['invalid_targets']
result={'passed':True,'objects':55,'targets':valid+invalid,'valid_targets':valid,'invalid_targets':invalid,'reference_edits':16*valid,'verified_output_files':len(hashes),'input_and_source_hashes_verified':True,'point_order_constraints_verified':True,'finite_float64_positions':True,'max_control_coordinate_error':maxctrl,'max_anchor_coordinate_displacement':maxanchor,'invalid_targets_shared_by_all_methods':invalids,'validation_seconds':time.time()-start,'scope':'Seen-val reference validation only; no model training or held-out evaluation; no claim of naturalness.'}
(O/'delivery_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
