"""Compare saved final-caller outputs against accepted seen-val evidence; no forwards."""
import json,hashlib,argparse
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def key(r):return (r['target_id'],str(r['repair_seed']),r['drag_index'],r.get('editing_seed'))
def run(plan,out,require_complete=True):
 p=read(plan);root=Path(p['output']);old=R.parent/'selection-repair-c-editor-replay-20261128/outputs/c_editor_replay_20261128';geo=R/'outputs/c_read_adapter_rehearsal_20261129/geometry_attempt3'
 maxima={};counts={};coords=0;metric_values=0
 def compare(name,a,b):
  nonlocal coords
  if a.shape!=b.shape:raise ValueError('Shape mismatch '+name)
  e=float(np.max(np.abs(a-b))) if a.size else 0.;maxima[name]=max(maxima.get(name,0.),e)
  tolerance=0. if ('coordinates' in name or 'positions' in name) else 1e-12
  if not np.isfinite(e) or e>tolerance:raise ValueError('Parity tolerance exceeded '+name+': '+str(e))
 def metrics(name,a,b):
  nonlocal metric_values
  aa={key(r):r['metrics'] for r in a};bb={key(r):r['metrics'] for r in b}
  if len(aa)!=len(a) or set(aa)!=set(bb):raise ValueError('Coverage mismatch '+name)
  for k in aa:
   if set(aa[k])!=set(bb[k]):raise ValueError('Metric fields differ '+name)
   for m in aa[k]:compare(name+'/'+m,np.asarray(aa[k][m]),np.asarray(bb[k][m]));metric_values+=1
  counts[name]=counts.get(name,0)+len(a)
 ids=sorted(p['population'])
 if not require_complete:ids=[o for o in ids if (root/'object_receipts'/f'{o}.json').exists()]
 for oid in ids:
  g=read(geo/'objects'/f'{oid}.json');gr=read(geo/'coordinate_receipts'/f'{oid}.json')
  for method,native in [('C1','lbs_repaired'),('C2','hard_raw'),('C3','hard_repaired')]:
   actual=read(root/'rows'/method/f'{oid}.json');reference=g['rows'][native]
   if method=='C2':reference=[dict(r,repair_seed='deterministic') for r in reference]
   metrics(method,actual,reference)
   with np.load(root/'coordinates'/method/'deterministic'/f'{oid}.npz') as z:
    lookup={(int(t),str(s)):i for i,(t,s) in enumerate(zip(z['target_ids'],z['repair_seeds']))}
    for case,record in zip(g['cases'],gr['files']):
     if case['method']!=native:continue
     assert sha(record['path'])==record['sha256']
     with np.load(record['path']) as prior:
      i=lookup[(case['target_id'],'deterministic' if method=='C2' else str(case['repair_seed']))]
      compare(method+'/coordinates',z['clamped_positions'][i],prior['clamped_positions']);coords+=1
  for network in ('A','B'):
   allrows=read(root/'rows'/network/f'{oid}.json')
   for seed in range(3):
    rows=[r for r in allrows if r['editing_seed']==seed]
    prior=read(old/f'replay_{network}/{network}_seed{seed}/val_rows.json');prior=[r for r in prior if r['object_id']==oid]
    metrics(network+str(seed),rows,prior)
    with np.load(root/f'coordinates/{network}/seed{seed}/{oid}.npz') as a,np.load(old/f'replay_{network}/coordinates/{network}_seed{seed}/{oid}.npz') as b:
     for field in ('target_ids','repair_seeds','drag_indices'):
      if field in b:assert np.array_equal(a[field],b[field])
     for field in ('raw_positions','clamped_positions'):compare(network+str(seed)+'/'+field,a[field],b[field]);coords+=1
  c4prior=read(R.parent/'selection-repair-c-edit-v4-20261127/outputs/c_lambda_selection_20261127/run/objects'/f'{oid}.json')
  c4rows=[r for r in c4prior['rows'] if (r['lambda_h'],r['lambda_a'])==(100,1)]
  metrics('C4',read(root/'rows/C4'/f'{oid}.json'),c4rows)
  # C4 uses the admitted cache bodies directly, with no numerical solve.
  index=read(root/'coordinates/C4'/f'{oid}.json');assert index['cache_reused_without_solve']
  for case in index['cases']:assert sha(case['path'])==case['sha256']
  print(json.dumps({'audited_objects':len([x for x in ids if x<=oid]),'total':len(ids)}),flush=True)
 result={'complete':require_complete and len(ids)==55,'objects':len(ids),'metric_rows':counts,'metric_values_compared':metric_values,'coordinate_groups_compared':coords,'maximum_absolute_differences':maxima,'metric_tolerance':1e-12,'coordinate_tolerance':0.0,'new_heldout_inference':False,'geometry_coordinate_reference':'C retained full reader rehearsal, not absent original AWS geometry outputs','network_coordinate_reference':'C accepted checkpoint replay coordinates','C4_reference':'Exact accepted reconstructed cache bodies; no new solve'}
 if require_complete:assert read(root/'receipt.json')['complete'] and len(ids)==55
 Path(out).parent.mkdir(parents=True,exist_ok=True);Path(out).write_text(json.dumps(result,indent=2)+'\n');return result
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--plan',required=True);a.add_argument('--out',required=True);a.add_argument('--completed-only',action='store_true');x=a.parse_args();run(x.plan,x.out,not x.completed_only)
