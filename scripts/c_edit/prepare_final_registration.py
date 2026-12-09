"""Prepare proposed final registration by copying authenticated bytes, never scoring."""
import json,hashlib,tarfile,copy,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[2]
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
p=read(R/'outputs/c_final_rehearsal_20261129/full_v1/PLAN.json');gpath=R/'docs/plans/c4-cache-generation-20261129/C4_GENERATION_RELEASED.json';g=read(gpath)
ix=read(g['artifacts']['input_index']['path']);pop=read(g['artifacts']['valid_population']['path']);root=R/'outputs/c_final_preparation_20261129/objects';root.mkdir(parents=True,exist_ok=True)
names=('meta.json','points.npy','feat_vis.npy','dino_feat.npy','gt_mask_instance.npy','raw_prompt_click_logit.npy','prompt_vis_click.npy')
expected={f'objects/{oid}/{n}':root/oid/n for oid in pop for n in names};copied=set()
assert sha(g['archives']['inputs']['path'])==g['archives']['inputs']['sha256']
with tarfile.open(g['archives']['inputs']['path'],'r:gz') as archive:
 for m in archive:
  parts=Path(m.name).parts
  if 'objects' not in parts or not m.isfile():continue
  rel='/'.join(parts[parts.index('objects'):])
  if rel not in expected:continue
  data=archive.extractfile(m).read();assert hashlib.sha256(data).hexdigest()==ix[rel]
  dest=expected[rel];dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.exists():assert sha(dest)==ix[rel]
  else:dest.write_bytes(data)
  copied.add(rel)
assert copied==set(expected)
p.update(status='PROPOSED_PENDING_B_REVIEW_A_C_CONFIRMATION_AND_A_SEPARATE_RELEASE',split='edit_holdout',objects=60,valid_targets=496,objects_root=str(root),reference_root=g['reference_root'],probability_dirs={str(s):str(Path(g['probability_root'])/f'seed{s}') for s in range(3)},population={o:{'category':read(root/o/'meta.json')['category'],'targets':t} for o,t in pop.items()},cache_root=g['output'],cache_generation_plan={'path':str(gpath),'sha256':sha(gpath)},execution_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip())
p.pop('accepted_seen_val_plan',None)
p['expected_rows']={m:v//459*496 for m,v in p['expected_rows'].items()}
p['output']=str(R/'outputs/c_final_holdout60_v1');p['batch_log']=str(R/'outputs/c_final_holdout60_v1_batch.jsonl');p['preflight']=str(R/'outputs/c_final_holdout60_v1_preflight.json')
cache=Path(g['output']);cm=read(cache/'FILES_SHA256.json');p['cache_files']={k:h for k,h in cm.items() if k.endswith('.npz')};assert len(p['cache_files'])==1488
bindings={str(dest):ix[rel] for rel,dest in expected.items()}
for k,h in read(g['artifacts']['reference_index']['path']).items():bindings[str(Path(g['reference_root'])/k)]=h
for k,h in read(g['artifacts']['probability_manifest']['path']).items():bindings[str(Path(g['probability_root'])/k)]=h
for k,h in cm.items():bindings[str(cache/k)]=h
for f in [cache/'FILES_SHA256.json',gpath,*[Path(x['path']) for x in g['artifacts'].values()]]:bindings[str(f)]=sha(f)
for f in ['receipt.json','soft_meta.json']:bindings[str(cache/f)]=sha(cache/f)
for c in p['checkpoints']:bindings[c['path']]=c['sha256']
bindings[p['pca_path']]=sha(p['pca_path']);p['consumed_files_sha256']=bindings
p['provenance']={'B02_C_acceptance':'37113e2','B02_B_record':'3c3c202','C4_delivery_commit':'8cbd391','B_C4_acceptance':'6841c6f','A_C4_acceptance':'Team message accepts evidence/metadata only; A did not download/open cache bodies or perform independent pointwise verification.','reader_freeze':'699dee360d573bf4d09be66a25e0bf0d84b9dd05','training_source':'1a6454542c22208984288db32b73d6579edff4f5','original_test_access':False}
p['statistical_contract']={'aggregation_order':['drags','targets','repair_seeds','editing_seeds_if_network','objects_within_category','equal_categories'],'primary':'B_minus_C4','secondary':'A_minus_C4','descriptive':'A_minus_B_and_C1_C2_C3','success':'primary balanced-error CI upper < 0 and no guard CI lower > 0','guards':['target_error','far_background_displacement','completion_deviation','local_distortion'],'noninferiority_claim':False,'multiplicity_correction':False,'no_method_specific_exclusions':True}
p['coordinate_contract']={'A_B':'raw and clamped float64 absolute positions from each original forward; preserve target/repair/edit seed and drag order','C1_C2_C3':'clamped only; public geometry API does not expose raw coordinates','C4':'exact accepted input coordinates and per-case hash index; never recompute','point_order':'delivered points.npy; float32 promoted to float64'}
p['failure_policy']='Preflight failure: do not start. Execution failure: preserve logs and partial outputs, mark incomplete; no automatic retry, resume, method exclusion or setting changes.'
p['rehearsal_status']='Full 55-object caller rehearsal in progress; proposed registration not eligible for release until parity audit passes.'
folder=R/'docs/plans/final-edit-evaluation-20261129';folder.mkdir(exist_ok=True)
(folder/'FINAL_EVALUATION_PROPOSED.json').write_text(json.dumps(p,indent=2)+'\n')
print(json.dumps({'copied_and_hashed_files':len(copied),'array_payloads_decoded':0,'heldout_scoring':False,'conditions':sum(p['expected_rows'].values()),'registered_bindings':len(bindings)}))
