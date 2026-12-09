"""Stage-7 integrity/coordinate audit of one completed batch; never forwards or solves."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def audit(plan_path,output):
 p=read(plan_path);repo=Path(__file__).resolve().parents[2]
 for name,h in p.get('postprocessing_code_sha256',{}).items():assert sha(repo/name)==h,'Postprocessing code drift: '+name
 root=Path(p['output']);r=read(root/'receipt.json');files=read(root/'FILES_SHA256.json')
 assert r['complete'] and r['plan_sha256']==sha(plan_path) and r['counts']==p['expected_rows']
 actual={f.relative_to(root).as_posix() for f in root.rglob('*') if f.is_file() and f.name!='FILES_SHA256.json'}
 assert actual==set(files),'Unindexed or missing batch file'
 for rel,h in files.items():assert sha(root/rel)==h,rel
 coordinates=0;conditions=0;raw_groups=0;clamp_error=0.
 for oid,v in p['population'].items():
  pointfile=Path(p['objects_root'])/oid/'points.npy';points=np.load(pointfile,allow_pickle=False).astype(np.float64);constraints=read(root/'constraints'/f'{oid}.json');assert constraints['point_sha256']==sha(pointfile)
  for method in ('C1','C2','C3','A','B'):
   for editing in (range(3) if method in ('A','B') else (None,)):
    folder=f'seed{editing}' if editing is not None else 'deterministic';file=root/f'coordinates/{method}/{folder}/{oid}.npz'
    expected=[(t,'deterministic' if method=='C2' else str(s)) for t in v['targets'] for s in (('deterministic',) if method=='C2' else (0,1,2))]
    with np.load(file,allow_pickle=False) as z:
     assert list(zip(z['target_ids'].tolist(),map(str,z['repair_seeds'].tolist())))==expected
     assert np.array_equal(z['drag_indices'],np.arange(16))
     keys=('raw_positions','clamped_positions') if method in ('A','B') else ('clamped_positions',)
     for field in keys:assert z[field].dtype==np.float64 and z[field].shape==(len(expected),16,2048,3) and np.isfinite(z[field]).all()
     if method in ('A','B'):assert int(z['editing_seed'])==editing;raw_groups+=len(expected)
     else:assert 'raw_positions' not in z
     for i,(target,seed) in enumerate(expected):
      c=constraints['targets'][str(target)];ids=np.asarray(c['control_indices']);wanted=points[ids][None]+np.asarray(c['drags'])[:,None]
      err=float(np.max(np.abs(z['clamped_positions'][i][:,ids]-wanted)));clamp_error=max(clamp_error,err);assert err==0
     coordinates+=len(expected);conditions+=len(expected)*16
  idx=read(root/'coordinates/C4'/f'{oid}.json');assert idx['point_sha256']==sha(pointfile) and idx['cache_reused_without_solve']
  assert [(x['target_id'],x['repair_seed']) for x in idx['cases']]==[(t,s) for t in v['targets'] for s in range(3)]
  for item in idx['cases']:
   assert sha(item['path'])==item['sha256']==p['cache_files'][f"{oid}/seed{item['repair_seed']}/target_{item['target_id']:04d}.npz"]
   with np.load(item['path'],allow_pickle=False) as z:
    a=z['positions'];assert a.dtype==np.float64 and a.shape==(16,2048,3) and np.isfinite(a).all()
   c=constraints['targets'][str(item['target_id'])];ids=np.asarray(c['control_indices']);wanted=points[ids][None]+np.asarray(c['drags'])[:,None];assert np.array_equal(a[:,ids],wanted)
   coordinates+=1;conditions+=16
 assert conditions==sum(p['expected_rows'].values())
 result={'passed':True,'rehearsal':r['rehearsal'],'objects':p['objects'],'valid_targets':p['valid_targets'],'conditions':conditions,'coordinate_groups':coordinates,'raw_network_coordinate_groups':raw_groups,'clamped_control_maximum_error':clamp_error,'all_output_file_hashes_verified':len(files),'network_or_solver_calls':0,'plan_sha256':sha(plan_path)}
 Path(output).parent.mkdir(parents=True,exist_ok=True);Path(output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--plan',required=True);a.add_argument('--out',required=True);x=a.parse_args();audit(x.plan,x.out)
