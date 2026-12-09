"""Saved C4 cache intake only. Never imports a solver/model/scorer; no teacher positions."""
from pathlib import Path
from datetime import datetime
import json,hashlib,subprocess
import numpy as np
R=Path.cwd();B=Path(__file__).resolve().parent
PLAN=R/'docs/plans/c4-cache-generation-20261129/C4_GENERATION_RELEASED.json'
def load(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(1<<20),b''):h.update(c)
 return h.hexdigest()
p=load(PLAN);out=Path(p['output']);receipt=load(out/'receipt.json');manifest=load(out/'FILES_SHA256.json');pre=load(p['preflight']);log=[json.loads(l) for l in Path(p['batch_log']).read_text().splitlines()]
assert [e['event'] for e in log]==['started','finished']
assert log[0]['head']==pre['head']==p['execution_commit']=='87b90dfea2ec9f880e9b5f65cd713da72e32da76'
assert pre['git_status_porcelain']=='' and pre['shared_memory_probe_passed'] is True and pre['paths_absent_before_preflight'] is True
assert log[0]['preflight_sha256']==sha(p['preflight']) and log[0]['plan_sha256']==pre['plan_sha256']==receipt['plan_sha256']==sha(PLAN)
assert log[1]['receipt_sha256']==sha(out/'receipt.json') and log[1]['manifest_sha256']==sha(out/'FILES_SHA256.json')
assert receipt['complete'] and receipt['scope']=='C4_CACHE_ONLY_NO_SCORING' and receipt['objects']==60 and receipt['valid_targets']==496 and receipt['repair_seeds']==[0,1,2] and receipt['drags']==16 and receipt['conditions']==23808 and receipt['position_npz_files']==1488
assert receipt['lambda']==[100,1] and receipt['iterations']==20
assert receipt['teacher_position_arrays_loaded'] is receipt['scoring'] is receipt['model_inference_or_training'] is False
assert receipt['source_sha256']==p['source_sha256']==pre['source_sha256'] and receipt['environment']==pre['environment']==p['environment']
actual={f.relative_to(out).as_posix() for f in out.rglob('*') if f.is_file()};assert actual==set(manifest)|{'FILES_SHA256.json'}
for n,h in manifest.items():assert sha(out/n)==h,n
population=load(p['artifacts']['valid_population']['path']);soft=load(out/'soft_meta.json');admit=load(out/'ADMISSION.json')
assert len(population)==60 and sum(map(len,population.values()))==496 and len(admit['files'])==859
for path,h in admit['files'].items():assert sha(path)==h
assert soft['lambda_h']==100 and soft['lambda_a']==1 and soft['iterations']==20 and soft['freeze_sha256']==p['artifacts']['lambda_freeze']['sha256'] and soft['scored'] is False
expected={f'{oid}/seed{seed}/target_{target:04d}.npz' for oid,targets in population.items() for target in targets for seed in range(3)}
assert expected==set(receipt['cache_files_sha256'])=={n for n in manifest if n.endswith('.npz')} and len(expected)==1488
assert set(soft['objects'])==set(population)==set(soft['files'])
checks=[];values=0
for oid,targets in population.items():
 points=np.load(Path(p['objects_root'])/oid/'points.npy',allow_pickle=False).astype(np.float64)
 con=load(out/'constraints'/f'{oid}.json');assert con['object_id']==oid and con['point_sha256']==sha(Path(p['objects_root'])/oid/'points.npy') and set(con['targets'])=={str(t) for t in targets}
 assert set(soft['files'][oid])=={f'seed{s}/target_{t:04d}.npz' for t in targets for s in range(3)}
 for target in targets:
  # Lazy access only: the reference positions member is never indexed.
  with np.load(Path(p['reference_root'])/'objects'/oid/f'target_{target:04d}.npz',allow_pickle=False) as z:d=z['drags'];c=z['control_indices']
  assert np.array_equal(np.asarray(con['targets'][str(target)]['drags']),d) and np.array_equal(np.asarray(con['targets'][str(target)]['control_indices']),c)
  for seed in range(3):
   name=f'{oid}/seed{seed}/target_{target:04d}.npz'
   assert manifest[name]==receipt['cache_files_sha256'][name]==soft['files'][oid][f'seed{seed}/target_{target:04d}.npz']
   with np.load(out/name,allow_pickle=False) as z:assert z.files==['positions'];x=z['positions']
   assert x.dtype==np.float64 and x.shape==(16,2048,3) and np.isfinite(x).all()
   assert np.array_equal(x[:,c],points[c][None]+d[:,None])
   values+=x.size;checks.append({'object_id':oid,'target_id':target,'repair_seed':seed,'sha256':manifest[name],'shape':[16,2048,3],'dtype':'float64','finite':True,'hard_controls_exact':True})
execution=Path(p['execution_checkout']);head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=execution,text=True).strip();dirty=subprocess.check_output(['git','status','--porcelain'],cwd=execution,text=True).strip();assert head==p['execution_commit'] and not dirty
for name,h in p['source_sha256'].items():assert sha(execution/name)==h
(B/'per_cache.json').write_text(json.dumps(checks,indent=2)+'\n')
r={'status':'C_ACCEPTS_COMPLETED_C4_CACHE_BATCH','scope':'cache intake only, no method scoring','execution_commit':head,'execution_checkout_clean':True,'objects':60,'valid_targets':496,'repair_seeds':[0,1,2],'position_files_verified':1488,'drag_conditions':23808,'float64_coordinate_values_format_checked':values,'all_cache_shapes_finite_and_controls_exact':True,'payload_manifest_hashes_verified':len(manifest),'admitted_input_hashes_reverified':859,'log_events':['started','finished'],'generation_elapsed_seconds':(datetime.fromisoformat(log[1]['utc'])-datetime.fromisoformat(log[0]['utc'])).total_seconds(),'cache_manifest_sha256':sha(out/'FILES_SHA256.json'),'receipt_sha256':sha(out/'receipt.json'),'preflight_sha256':sha(p['preflight']),'batch_log_sha256':sha(p['batch_log']),'plan_sha256':sha(PLAN),'teacher_reference_positions_loaded_for_this_audit':False,'model_solver_or_scorer_called_for_this_audit':False,'final_editing_evaluation_run':False,'original_test_access':False,'reference_constraints_only_read':True}
(B/'RESULT.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
