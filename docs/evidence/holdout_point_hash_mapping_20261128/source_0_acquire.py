"""New-object structural screening only; no old geometry or semantic scores."""
import sys,os,json,hashlib,time,fcntl
from pathlib import Path
R=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(R/'work/partnext/deps'),str(R/'work/a-edit-teacher-evidence/src')]
import requests,numpy as np
from srepair.preprocess.render import load_asset
W=R/'work/edit_holdout_acquisition';O=R/'outputs/edit_holdout_acquisition';W.mkdir(exist_ok=True);O.mkdir(exist_ok=True)
lock=(W/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
rows=json.loads((R/'outputs/edit_holdout_preflight/unverified_candidates.json').read_text());old=json.loads((R/'outputs/edit_holdout_preflight/original500_identity_index.json').read_text())['objects']
oldhash={x['mesh_sha256'] for x in old};plan=json.loads((R/'work/scale_cpu/plan.json').read_text());cats=sorted({x['category'] for x in rows});seed='edit-holdout-20261127-v1'
def write(p,v):
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)
config={'status':'candidate_screening_not_frozen','seed':seed,'target_per_category':10,'candidate_pool_per_category':12,'categories':cats,'order':'SHA256(seed + object_id), per category','mesh_revision':plan['mesh_revision'],'annotation_revision':plan['annotation_revision'],'rules':'Use existing opaque geometry, <=80000 faces, 2..64 source masks, at least one sampled part of size24..1945. Exclude previously attempted IDs, old exact mesh hashes. No prompt/model quality filtering. Geometric near-duplicate audit pending.'}
if (O/'plan.json').exists():assert json.loads((O/'plan.json').read_text())==config
else:write(O/'plan.json',config)
records=json.loads((O/'candidates.json').read_text()) if (O/'candidates.json').exists() else []
attempts=json.loads((O/'attempts.json').read_text()) if (O/'attempts.json').exists() else []
done={a['object_id'] for a in attempts};start=time.time()
for cat in cats:
 group=sorted([x for x in rows if x['category']==cat],key=lambda x:hashlib.sha256((seed+x['model_id']).encode()).hexdigest())
 for row in group:
  if sum(x['category']==cat for x in records)>=12:break
  oid=row['model_id']
  if oid in done:continue
  mesh=W/(oid+'.glb');ann=R/'work/scale_cpu/annotations'/f'{oid}.json';t=time.time()
  write(O/'status.json',{'stage':'screening','category':cat,'current_id':oid,'accepted_candidates':len(records),'target_pool':72})
  result={'object_id':oid,'category':cat}
  try:
   if not mesh.exists():
    url=f"https://huggingface.co/datasets/AuWang/PartNeXt_mesh/resolve/{plan['mesh_revision']}/glbs/{row['type_id']}/{oid}.glb"
    with requests.get(url,stream=True,timeout=(20,90)) as resp:
     if resp.status_code==404:
      # Missing source is recorded rather than interpreted as low quality.
      result.update(status='source_missing');attempts.append(result);done.add(oid);write(O/'attempts.json',attempts);continue
     resp.raise_for_status();size=0
     with mesh.with_suffix('.partial').open('wb') as f:
      for block in resp.iter_content(1048576):
       size+=len(block)
       if size>plan['max_mesh_bytes']:raise ValueError('mesh_exceeds_existing_size_limit')
       f.write(block)
     mesh.with_suffix('.partial').replace(mesh)
   mh=hashlib.sha256(mesh.read_bytes()).hexdigest()
   if mh in oldhash or any(x['mesh_sha256']==mh for x in records):raise ValueError('exact_mesh_duplicate')
   asset=load_asset(mesh,ann);labels,counts=np.unique(asset['point_labels'],return_counts=True)
   if not any(k>=0 and 24<=n<=.95*2048 for k,n in zip(labels,counts)):raise ValueError('no_eligible_sampled_target')
   if not np.isfinite(asset['points']).all() or np.ptp(asset['points'][:,1])<=0:raise ValueError('invalid_geometry')
   np.save(W/(oid+'_points.npy'),asset['points'])
   record={**row,'object_id':oid,'mesh_sha256':mh,'annotation_sha256':hashlib.sha256(ann.read_bytes()).hexdigest(),'points_sha256':hashlib.sha256((W/(oid+'_points.npy')).read_bytes()).hexdigest(),'faces':len(asset['faces']),'download_and_validity_seconds':time.time()-t,'geometry_near_duplicate_check':'pending'}
   records.append(record);result.update(status='structurally_valid')
  except requests.RequestException as exc:
   write(O/'status.json',{'stage':'network_blocked','object_id':oid,'error':str(exc),'accepted_candidates':len(records)});raise
  except ValueError as exc:result.update(status='structural_or_exact_identity_rejection',reason=str(exc))
  attempts.append(result);done.add(oid);write(O/'attempts.json',attempts);write(O/'candidates.json',records)
  print(cat,oid,result['status'],len(records),flush=True)
write(O/'status.json',{'stage':'candidate_pool_complete_not_frozen','accepted_candidates':len(records),'elapsed_seconds':time.time()-start,'near_duplicate_audit':'pending'})
