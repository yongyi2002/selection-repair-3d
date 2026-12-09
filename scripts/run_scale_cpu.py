"""Resumable local-only 30-object pilot; gated expansion to 500 objects."""
import os,sys,json,time,hashlib,shutil,subprocess,traceback,fcntl,copy
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import requests,numpy as np
ROOT=Path(os.environ.get('SREPAIR_WORKSPACE',Path.cwd())).resolve();os.chdir(ROOT)
REPO=ROOT/'work/selection-repair-git';WORK=ROOT/'work/scale_cpu';OUT=ROOT/os.environ.get('SREPAIR_SCALE_OUTPUT','outputs/scale_cpu')
sys.path[:0]=[str(ROOT/'work/partnext/deps'),str(REPO/'src'),str(REPO/'scripts')]
from srepair.preprocess.render import load_asset
from srepair.preprocess.scale_checks import near_duplicate,signature,pilot_gate
from validate_object import validate
PLAN=json.loads((WORK/'plan.json').read_text());BASE=json.loads((ROOT/'outputs/a_handoff_opaque/manifest.json').read_text())
POLICY=os.environ.get('SREPAIR_TEXT_POLICY','original__all__quality')
BASE['text_policy']=POLICY
ENV=os.environ.copy();ENV['PYTHONPATH']=':'.join(str(ROOT/p) for p in ('work/partnext/deps','work/local_a_probe/vendor/python','work/local_a_probe/vendor/segment-anything-main'));ENV['HF_HUB_OFFLINE']='1';ENV['MPLCONFIGDIR']=str(WORK/'mpl-cache')
OUT.mkdir(exist_ok=True,parents=True);(WORK/'meshes').mkdir(exist_ok=True);(WORK/'manifests').mkdir(exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
LOCK=(WORK/'run.lock').open('w');fcntl.flock(LOCK,fcntl.LOCK_EX|fcntl.LOCK_NB)
START=time.time();PRIOR=[];ITEMS=[];ATTEMPTED=set();FAILURES=[]
if (OUT/'runtime_failures.json').exists():FAILURES=json.loads((OUT/'runtime_failures.json').read_text())
STATE={'stage':'starting','pid':os.getpid(),'started_unix':START,'target':30,'completed':0,'full_target':500,'aws_used':False}

def save(p,v):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2));tmp.replace(p)
def status(**kw):
 STATE.update(kw);STATE['updated_unix']=time.time();save(OUT/'status.json',STATE)
def event(kind,**kw):
 with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps({'unix':time.time(),'kind':kind,**kw})+'\n')
def resource_check():
 free=shutil.disk_usage(ROOT).free
 if free<PLAN['min_free_bytes']:raise RuntimeError('Stopped: less than 50 GiB free disk')
 total=sum(p.stat().st_size for base in (WORK,OUT) for p in base.rglob('*') if p.is_file())
 if total>PLAN['max_workspace_growth_bytes']:raise RuntimeError('Stopped: scale workspace exceeds 50 GiB')
 return free

def add_prior(item,asset=None):
 if asset is None:asset=load_asset(ROOT/item['mesh'],ROOT/item['annotation'])
 p,d=signature(asset['points']);PRIOR.append({'object_id':item['object_id'],'canonical':p,'descriptor':d});ITEMS.append(item)

def acquire(row):
 oid=row['model_id'];ATTEMPTED.add(oid);annotation=WORK/'annotations'/f'{oid}.json';a=json.loads(annotation.read_text())
 if sum(a['mesh_face_num'].values())>PLAN['max_faces']:raise ValueError('CPU eligibility: more than 80000 faces')
 if not 2<=len(a['masks'])<=PLAN['max_masks']:raise ValueError('CPU eligibility: mask count outside 2..64')
 p=WORK/'meshes'/f'{oid}.glb';assert len(oid)==32 and all(c in '0123456789abcdef' for c in oid)
 if not p.exists():
  resource_check();url=f"https://huggingface.co/datasets/AuWang/PartNeXt_mesh/resolve/{PLAN['mesh_revision']}/glbs/{row['type_id']}/{oid}.glb"
  with requests.get(url,stream=True,timeout=(20,90)) as r:
   r.raise_for_status();size=int(r.headers.get('content-length',0))
   if size>PLAN['max_mesh_bytes']:raise ValueError('CPU eligibility: mesh larger than 40 MiB')
   temp=p.with_suffix('.partial');total=0
   try:
    with temp.open('wb') as f:
     for chunk in r.iter_content(1024*1024):
      total+=len(chunk)
      if total>PLAN['max_mesh_bytes']:raise ValueError('CPU eligibility: mesh larger than 40 MiB')
      f.write(chunk)
    temp.replace(p)
   finally:
    if temp.exists():temp.unlink()
 item={'object_id':oid,'category':row['category'],'mesh':str(p.relative_to(ROOT)),'annotation':str(annotation.relative_to(ROOT)),'development_only':True,'split':'train','seen':True}
 asset=load_asset(p,annotation)
 counts=Counter(asset['point_labels'].tolist())
 eligible=sum(24<=n<=.95*2048 and k>=0 for k,n in counts.items())
 if eligible<1:raise ValueError('No sampled part meets fixed size eligibility')
 duplicate,result=near_duplicate(asset['points'],PRIOR)
 if duplicate:raise ValueError('Near-duplicate geometry of '+duplicate+' '+json.dumps(result))
 return item,asset

def infer(item,folder,diagnostics):
 oid=item['object_id'];obj=folder/'objects'/oid;q=obj/'quality.json'
 if q.exists():
  saved_meta=json.loads((obj/'meta.json').read_text())
  if saved_meta.get('text_policy','original__all__quality') != POLICY:raise RuntimeError('Refuse mixed text policies')
  errors=validate(obj,full=True)
  if errors:raise RuntimeError('Existing output fails schema: '+str(errors))
  return json.loads(q.read_text())
 manifest=copy.deepcopy(BASE);manifest['objects']=[item];manifest['purpose']='30-object development pilot' if diagnostics else 'Frozen bulk preprocessing; do not inspect held-out semantic diagnostics';manifest['diagnostics']=diagnostics
 mp=WORK/'manifests'/f'{oid}.json';save(mp,manifest)
 source=next((Path.home()/'.cache'/'torch'/'hub').glob('facebookresearch_dinov2_*'))
 command=[sys.executable,str(REPO/'scripts/build_development_data.py'),'--manifest',str(mp),'--source-root',str(ROOT),'--output',str(folder),'--weights',str(ROOT/'work/local_a_probe/weights'),'--dino-source',str(source)]
 t=time.monotonic()
 with (OUT/'logs'/f'{oid}.log').open('a') as log:
  result=subprocess.run(command,env=ENV,stdout=log,stderr=subprocess.STDOUT,timeout=PLAN['object_timeout_seconds'])
 if result.returncode or not q.exists():raise RuntimeError('Object subprocess failed; see per-object log')
 errors=validate(obj,full=True)
 if errors:raise RuntimeError('Full schema validation failed: '+str(errors))
 result=json.loads(q.read_text());result['wall_seconds_including_model_load']=time.monotonic()-t;save(q,result);return result

def audit(item,folder):
 p=folder/'objects'/item['object_id'];asset=load_asset(ROOT/item['mesh'],ROOT/item['annotation']);tri=asset['vertices'][asset['faces']];a=tri[:,0];e1=tri[:,1]-a;e2=tri[:,2]-a
 xyz=np.load(p/'points.npy');np.testing.assert_allclose(xyz,asset['points'],atol=1e-7)
 meta=json.loads((p/'meta.json').read_text());sets=np.load(p/'gt_mask_set.npy');instances=np.load(p/'gt_mask_instance.npy')
 for i,t in enumerate(meta['set_targets']):assert np.array_equal(sets[i],np.isin(asset['point_labels'],t['instance_ids']))
 for i,t in enumerate(meta['instance_targets']):assert np.array_equal(instances[i],asset['point_labels']==t['instance_id'])
 vis=np.load(p/'visibility_by_view.npy');cams=json.loads((p/'cameras.json').read_text())['views'];indices=np.random.default_rng(77).choice(len(xyz),64,replace=False);errors=0
 for vi in (0,5):
  origin=np.array(cams[vi]['eye']);s=origin-a
  for pi in indices:
   delta=xyz[pi]-origin;length=np.linalg.norm(delta);direction=delta/length;h=np.cross(np.broadcast_to(direction,e2.shape),e2);det=(e1*h).sum(1);good=np.abs(det)>1e-12
   inv=np.divide(1,det,out=np.zeros_like(det),where=good);u=inv*(s*h).sum(1);q=np.cross(s,e1);v=inv*(q*direction).sum(1);t=inv*(e2*q).sum(1)
   hit=good&(u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)&(t>0);nearest=t[hit].min() if hit.any() else np.inf
   errors+=int((abs(nearest-length)<1e-5)!=bool(vis[vi,pi]))
 return {'object_id':item['object_id'],'rays':128,'disagreements':errors,'point_label_consistency':True}

def next_candidate(category,rows):
 network_failures=0
 for row in rows:
  if row['category']!=category or row['model_id'] in ATTEMPTED:continue
  status(current_object=row['model_id'],current_category=category)
  try:return acquire(row)
  except requests.RequestException as e:
   # Two independent 404 responses at the pinned revision establish an absent
   # source asset before split freezing; never replace a frozen inferred object.
   if e.response is not None and e.response.status_code==404:
    try: confirmed=requests.head(e.response.url,timeout=(20,30)).status_code==404
    except requests.RequestException: confirmed=False
    if confirmed:
     event('source_unavailable',object_id=row['model_id'],category=category,url=e.response.url,reason='GET and HEAD both 404 at pinned revision; pre-freeze source exclusion')
     save(WORK/'attempted.json',sorted(ATTEMPTED));continue
   network_failures+=1;event('download_error',object_id=row['model_id'],error=str(e))
   ATTEMPTED.discard(row['model_id'])
   if network_failures>=3:raise RuntimeError('Three download failures; stop rather than silently filtering unavailable objects')
  except Exception as e:event('candidate_rejected',object_id=row['model_id'],category=category,reason=str(e));save(WORK/'attempted.json',sorted(ATTEMPTED))
 raise RuntimeError('Insufficient eligible unique candidates for '+category)

def main():
 rows=json.loads((WORK/'index.json').read_text());rows.sort(key=lambda r:hashlib.sha256((str(PLAN['seed'])+r['model_id']).encode()).hexdigest())
 # All earlier probed assets remain excluded from new independent test candidates.
 ATTEMPTED.update(p.stem for p in (ROOT/'work/partnext/meshes').glob('*.glb'))
 if (WORK/'attempted.json').exists():ATTEMPTED.update(json.loads((WORK/'attempted.json').read_text()))
 pilot=OUT/'pilot30';(pilot/'objects').mkdir(parents=True,exist_ok=True);records=[]
 selected_path=WORK/'pilot_selected.json'
 if selected_path.exists():selected=json.loads(selected_path.read_text())
 else:
  selected=copy.deepcopy(BASE['objects']);save(selected_path,selected)
 for item in selected:
  oid=item['object_id'];target=pilot/'objects'/oid;old=ROOT/'outputs/a_handoff_opaque/objects'/oid
  if not target.exists() and old.exists() and POLICY=='original__all__quality':shutil.copytree(old,target)
  q=infer(item,pilot,True);records.append(q);add_prior(item);ATTEMPTED.add(oid)
 status(stage='pilot_processing',completed=len(records),target=30)
 for category,quota in PLAN['pilot_quotas'].items():
  while sum(x['category']==category for x in records)<quota:
   resource_check();item,asset=next_candidate(category,rows)
   try:q=infer(item,pilot,True)
   except Exception as e:
    FAILURES.append({'object_id':item['object_id'],'error':str(e)});event('pilot_runtime_failure',**FAILURES[-1]);save(OUT/'runtime_failures.json',FAILURES)
    if len(FAILURES)>PLAN['max_runtime_failures']:raise RuntimeError('Too many runtime failures; stop pilot')
    continue
   records.append(q);add_prior(item,asset);selected.append(item);save(selected_path,selected);save(WORK/'attempted.json',sorted(ATTEMPTED));status(completed=len(records));event('pilot_object_complete',object_id=item['object_id'],completed=len(records))
 status(stage='pilot_analysis',completed=30)
 checks=[audit(item,pilot) for item in selected];save(OUT/'pilot_ray_audit.json',checks)
 gate=pilot_gate(records,len(FAILURES));gate['gates']['independent_rays_zero_disagreements']=all(x['disagreements']==0 for x in checks);gate['gates']['full_schema_all_pass']=all(not validate(pilot/'objects'/i['object_id'],full=True) for i in selected);gate['pass']=all(gate['gates'].values());gate['objects']=records
 save(OUT/'pilot_analysis.json',gate);save(OUT/'pilot_manifest.json',selected)
 if not gate['pass']:
  status(stage='stopped_gate_failed',failed_gates=[k for k,v in gate['gates'].items() if not v],analysis='pilot_analysis.json');event('gate_failed',failed_gates=STATE['failed_gates']);return
 status(stage='bulk_acquisition',target=500,completed=30);event('gate_passed')
 # Acquire all geometry and freeze object-level splits BEFORE any bulk model inference.
 inventory_path=WORK/'bulk_inventory.json'
 if inventory_path.exists():
  for item in json.loads(inventory_path.read_text()):
   if item['object_id'] not in {x['object_id'] for x in ITEMS}:add_prior(item);ATTEMPTED.add(item['object_id'])
 for category,quota in PLAN['full_quotas'].items():
  while sum(x['category']==category for x in ITEMS)<quota:
   resource_check();item,asset=next_candidate(category,rows);add_prior(item,asset);save(inventory_path,ITEMS);save(WORK/'attempted.json',sorted(ATTEMPTED));status(acquired=len(ITEMS))
 pilot_ids={x['object_id'] for x in selected};frozen=[]
 for category in PLAN['full_quotas']:
  group=[copy.deepcopy(x) for x in ITEMS if x['category']==category];group.sort(key=lambda x:hashlib.sha256(('split'+x['object_id']).encode()).hexdigest())
  ordinary=[x for x in group if x['object_id'] not in pilot_ids];unseen=category in PLAN['unseen_categories'];n=len(ordinary);n_test=round(n*.15);n_val=round(n*.15)
  for i,item in enumerate(ordinary):
   item.update(development_only=False,seen=not unseen,split='test' if unseen or i<n_test else ('val' if i<n_test+n_val else 'train'));frozen.append(item)
  for item in group:
   if item['object_id'] in pilot_ids:item.update(development_only=True,seen=True,split='train');frozen.append(item)
 save(OUT/'frozen_500_manifest.json',{'text_policy':POLICY,'plan':PLAN,'objects':frozen,'pilot_ids':sorted(pilot_ids),'dedup':'PCA plus axis rotations with sampled bidirectional distances; heuristic, not uniqueness proof','preprocessing_frozen_before_bulk_inference':True})
 bulk=OUT/'bulk500';(bulk/'objects').mkdir(parents=True,exist_ok=True)
 for item in selected:
  target=bulk/'objects'/item['object_id']
  if not target.exists():shutil.copytree(pilot/'objects'/item['object_id'],target)
 status(stage='bulk_processing',completed=30,target=500)
 for item in frozen:
  if item['object_id'] in pilot_ids:continue
  resource_check();status(current_object=item['object_id'],current_category=item['category'])
  # Never silently change a frozen test list after seeing model outputs.
  infer(item,bulk,False)
  status(completed=STATE['completed']+1);event('bulk_object_complete',object_id=item['object_id'],completed=STATE['completed'])
 errors={i['object_id']:validate(bulk/'objects'/i['object_id'],full=True) for i in frozen};save(OUT/'bulk_validation.json',errors)
 if any(errors.values()):raise RuntimeError('Bulk validation failed')
 status(stage='complete',completed=500,target=500);event('complete')

try:main()
except Exception as exc:
 status(stage='stopped_error',error=str(exc));event('fatal',error=str(exc),traceback=traceback.format_exc());traceback.print_exc();sys.exit(1)
