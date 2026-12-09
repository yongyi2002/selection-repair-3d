"""Identity plus registered geometry-only heuristic; never load semantic arrays."""
import os
for n in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[n]='1'
from pathlib import Path
import json,hashlib,itertools,time
import numpy as np
from scipy.spatial import cKDTree
R=Path(__file__).resolve().parents[2];O=R/'outputs/edit_holdout_dedup'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,v):(O/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
reg=json.loads((O/'registration.json').read_text())
assert sha(Path(__file__))==reg['code_sha256']
rows=json.loads((R/'outputs/edit_holdout_acquisition/candidates.json').read_text());old=json.loads((R/'outputs/edit_holdout_preflight/original500_identity_index.json').read_text())['objects']
assert sha(R/'outputs/edit_holdout_acquisition/candidates.json')==reg['candidate_list_sha256']
assert sha(R/'outputs/edit_holdout_preflight/original500_identity_index.json')==reg['identity_index_sha256']
def signature(x):
 p=np.asarray(x,float);p=p-p.mean(0);p/=max(np.sqrt((p*p).sum(1).mean()),1e-9)
 values,axes=np.linalg.eigh(p.T@p/len(p));p=p@axes
 d=np.r_[values/max(values.sum(),1e-9),np.quantile(np.linalg.norm(p,axis=1),np.linspace(0,1,17))]
 return p,d
rots=[]
for perm in itertools.permutations(range(3)):
 for signs in itertools.product((-1,1),repeat=3):
  m=np.eye(3)[:,perm]*np.array(signs)
  if np.linalg.det(m)>0:rots.append(m)
def compare(x,y):
 tx,ty=cKDTree(x),cKDTree(y);results=[]
 for rot in rots:
  a=ty.query(x@rot)[0];b=tx.query(y@rot.T)[0]
  results.append((float((a.mean()+b.mean())/2),float(max(np.quantile(a,.95),np.quantile(b,.95)))))
 best=min(results)
 return {'minimum_mean_alignment':best[0],'q95_at_minimum_mean':best[1],'duplicate':any(m<.025 and q<.065 for m,q in results)}
start=time.time();prior=[];hashes={};signatures={}
for item in sorted(old,key=lambda x:x['object_id']):
 oid=item['object_id'];path=R/'outputs/scale_gpu/gpu_bulk500/objects'/oid/'points.npy'
 p,d=signature(np.load(path,allow_pickle=False));hashes[oid]=sha(path);signatures[oid]=d.tolist();prior.append((oid,p,d))
save('original_geometry_hashes.json',hashes);save('original_signatures.json',signatures)
oldids={x['object_id'] for x in old};oldmesh={x['mesh_sha256'] for x in old};audits=[];candidate_signatures={}
for row in rows:
 oid=row['object_id'];path=R/'work/edit_holdout_acquisition'/f'{oid}_points.npy';assert sha(path)==row['points_sha256']
 p,d=signature(np.load(path,allow_pickle=False));candidate_signatures[oid]=d.tolist()
 dist=sorted([(float(np.linalg.norm(d-v[2])),v) for v in prior],key=lambda z:(z[0],z[1][0]))
 matches=[]
 for distance,(other,q,_) in dist[:5]:
  if distance>.12:continue
  matches.append({'original_id':other,'signature_distance':distance,**compare(p,q)})
 exact=oid in oldids or row['mesh_sha256'] in oldmesh
 audit={'object_id':oid,'category':row['category'],'exact_identity_duplicate':exact,'nearest_original_signature_id':dist[0][1][0],'nearest_original_signature_distance':dist[0][0],'geometric_shortlist_comparisons':matches,'rejected':exact or any(v['duplicate'] for v in matches)}
 audits.append(audit);save('audit.json',audits);save('status.json',{'stage':'comparing','completed':len(audits),'total':len(rows)})
 print(len(audits),oid,'reject' if audit['rejected'] else 'retain',flush=True)
save('candidate_signatures.json',candidate_signatures)
internal=json.loads((R/'outputs/edit_holdout_acquisition/candidate_internal_dedup.json').read_text());badnew={x['object_id'] for x in internal['audit'] if x['duplicate_of']}
selected=[]
for cat in sorted({r['category'] for r in rows}):
 kept=[r for r,a in zip(rows,audits) if r['category']==cat and not a['rejected'] and r['object_id'] not in badnew]
 if len(kept)<10:
  save('status.json',{'stage':'insufficient_candidates','category':cat,'remaining':len(kept)});raise RuntimeError('Do not weaken rules; additional candidate acquisition needed')
 selected+=kept[:10]
save('selected60_pending_freeze.json',{'status':'dedup_complete_pending_final_registration','objects':selected,'scope':'Seen categories only; no prompts or model results used.'})
save('status.json',{'stage':'dedup_complete','candidates':len(rows),'rejected_against_original':sum(x['rejected'] for x in audits),'selected':len(selected),'seconds':time.time()-start})
