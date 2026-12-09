"""Final editing batch caller. Reuses frozen numerics; C4 is input, never solved.

Only original seen-val rehearsal is permitted without a separately confirmed
and released held-out registration. Every network coordinate stage is saved
from its original single forward. This module never trains or selects.
"""
from __future__ import annotations
import argparse,json,hashlib,os,platform,subprocess,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from datetime import datetime,timezone
from .c_fixed_cache import require,sha,read,write_new,event,THREADS

METHODS=('C1','C2','C3','C4','A','B')
ROWS_PER_TARGET={'C1':48,'C2':16,'C3':48,'C4':48,'A':144,'B':144}
FROZEN_CHECKPOINTS={('A',0):'3d100e909ecc72d2b68d26e535c92e0dbc622fa34a42e019773ed29366c79e90',('A',1):'3df9d42c8b139347e1e421b3d85734ab7e08b173a0e0866fec3d086e571203e4',('A',2):'ee2fc074428351efc795a12a5b223c74fbd08590dbb121ced3bf4a27417405e1',('B',0):'02b89b0de77398bc7665213ecb5918f4ae49f7e74367a4c51b26af427797e5f8',('B',1):'46e3412ff329dc0615a148ce6ad445857192272443b4457508303b301f075a02',('B',2):'353db6eb45e36a56d0d69690585f1f06a160aac1ec6411a83af63c80e0c7bdf7'}

def design(p):
 require(p['schema']=='c_final_edit_registration_v1' and p['scope']=='C1_C4_AND_REV4_SIX_CHECKPOINTS','Wrong final scope')
 require(p['methods']==list(METHODS) and p['repair_seeds']==[0,1,2] and p['editing_seeds']==[0,1,2] and p['drags']==16,'Changed crossing/methods')
 require(p['repaired_thresholds']=={'0':.4,'1':.3,'2':.2} and p['raw_threshold']==.1,'Changed hard thresholds')
 require(p['C4_recompute'] is False and p['training_tuning_selection'] is False and p['rev5_included'] is False,'Forbidden additional computation')
 require(p['workers']==6 and p['geometry_threads']==1 and p['network_threads']==2,'Changed registered concurrency')
 require(len(p['checkpoints'])==6 and {(c['network'],c['editing_seed']) for c in p['checkpoints']}=={(n,s) for n in ('A','B') for s in range(3)},'Incomplete checkpoints')
 require({(c['network'],c['editing_seed']):c['sha256'] for c in p['checkpoints']}==FROZEN_CHECKPOINTS,'Not the frozen rev4 six checkpoints')
 require(p['bootstrap']=={'draws':5000,'seed':0,'generator':'PCG64','confidence':.95,'unit':'objects_within_category','quantile_method':'linear'},'Changed analysis')
 require(p['expected_rows']=={m:ROWS_PER_TARGET[m]*p['valid_targets'] for m in METHODS},'Condition count mismatch')
 require(sum(p['expected_rows'].values())==448*p['valid_targets'],'Wrong total; V already sums all objects')
 out=Path(p['output']).resolve();log=Path(p['batch_log']).resolve()
 require(out!=log and out not in log.parents,'Batch log must be outside output')
 require(len({str(Path(p[k]).resolve()) for k in ('output','batch_log','preflight')})==3,'Paths must be distinct')


def checkpoint_models(p):
 import torch
 from .b_networks import EditNet
 models={}
 for c in p['checkpoints']:
  require(sha(c['path'])==c['sha256'],'Checkpoint hash drift')
  state=torch.load(c['path'],map_location='cpu',weights_only=True)
  require(state['updates']==20000 and state['config']['network']==c['network'] and state['config']['seed']==c['editing_seed'] and state['config']['lr']==.0003,'Changed checkpoint setting')
  model=EditNet(75 if c['network']=='A' else 78,residual=c['network']=='B');model.load_state_dict(state['model'],strict=True);model.eval()
  models[(c['network'],c['editing_seed'])]=model
 return models


def _save_case_arrays(out,method,oid,data,editing_seed=None):
 import numpy as np
 folder=Path(out)/'coordinates'/method/(f'seed{editing_seed}' if editing_seed is not None else 'deterministic');folder.mkdir(parents=True,exist_ok=True)
 filename=folder/(oid+'.npz')
 values={'clamped_positions':np.asarray(data['clamped'],np.float64),'target_ids':np.asarray(data['target'],np.int64),'repair_seeds':np.asarray(data['repair']),'drag_indices':np.arange(16,dtype=np.int64)}
 if data['raw']:values['raw_positions']=np.asarray(data['raw'],np.float64)
 if editing_seed is not None:values['editing_seed']=np.int64(editing_seed)
 with filename.open('xb') as f:np.savez(f,**values)
 return {'path':str(filename),'sha256':sha(filename),'raw_stage_available':bool(data['raw'])}


def evaluate_object(job):
 import numpy as np
 import torch
 from .c_input_adapter import RealClickEditObjects
 from .c_comparators import prepare_graph,lbs_drag,hard_arap_drag
 from .c_editor_replay import metric_context,batch_metrics,features
 from .c_metrics import evaluate_drag
 p=job['plan'];oid=job['object_id'];out=Path(p['output']);torch.set_num_threads(1)
 obj=RealClickEditObjects(p['objects_root'],p['reference_root'],p['pca_path'],p['feature_scale'],[oid],
  repair_probabilities={int(s):Path(v) for s,v in p['probability_dirs'].items()},split=p['split'],allow_heldout=job['heldout_released'])
 require(obj.valid[oid]==p['population'][oid]['targets'],'Common validity changed')
 a=obj.object(oid);require(a['meta']['category']==p['population'][oid]['category'],'Category drift');graph=prepare_graph(a['xyz'])
 rows={m:[] for m in METHODS};exports={};constraints={};c4_index=[];parity=0.
 def buffer(key):return exports.setdefault(key,{'raw':[],'clamped':[],'target':[],'repair':[]})
 def append(method,target,repair,raw,pred,ref,drags,controls,context,editing=None):
  nonlocal parity
  metrics=batch_metrics(a['xyz'],pred if raw is None else raw,pred,ref,drags,controls,context)
  if raw is None:
   for values in metrics:values.pop('raw_control_error');values.pop('raw_control_error_max')
  direct=evaluate_drag(a['xyz'],pred[0],ref[0],a['gt'][target],drags[0],edges=graph.e,control_indices=controls,
    **({} if raw is None else {'raw_predicted_positions':raw[0]}))['metrics']
  error=max(abs(metrics[0][k]-v) for k,v in direct.items() if k in metrics[0]);parity=max(parity,error);require(error<=1e-12,'Frozen/batched metric parity failure')
  for d,values in enumerate(metrics):
   row={'object_id':oid,'category':a['meta']['category'],'target_id':target,'repair_seed':repair,'drag_index':d,'metrics':values}
   if editing is not None:row['editing_seed']=editing
   rows[method].append(row)
  if method!='C4':
   b=buffer((method,editing));b['clamped'].append(pred);b['target'].append(target);b['repair'].append(repair)
   if raw is not None:b['raw'].append(raw)
 # Fixed geometric methods; only public final-control coordinates are available.
 for target in obj.valid[oid]:
  ref,drags,controls=obj.reference(oid,target);context=metric_context(a['xyz'],a['gt'][target],graph.e)
  constraints[str(target)]={'drags':drags.tolist(),'control_indices':controls.tolist()}
  for method in ('C1','C2','C3'):
   for seed in (('deterministic',) if method=='C2' else (0,1,2)):
    probability=a['raw'][target] if method=='C2' else a[f'repair{seed}'][target]
    threshold=.1 if method=='C2' else p['repaired_thresholds'][str(seed)]
    pred=np.stack([(lbs_drag(graph,probability,controls,d,threshold) if method=='C1' else
      hard_arap_drag(graph,probability,controls,d,threshold,height=a['height'])).positions for d in drags])
    append(method,target,seed,None,pred,ref,drags,controls,context)
  for seed in (0,1,2):
   name=f'{oid}/seed{seed}/target_{target:04d}.npz';path=Path(p['cache_root'])/name
   require(sha(path)==p['cache_files'][name],'Accepted C4 cache changed')
   with np.load(path,allow_pickle=False) as z:pred=z['positions']
   require(pred.shape==(16,2048,3) and pred.dtype==np.float64 and np.isfinite(pred).all(),'C4 cache format')
   require(np.array_equal(pred[:,controls],a['xyz'][controls][None]+drags[:,None]),'C4 controls mismatch')
   append('C4',target,seed,None,pred,ref,drags,controls,context)
   c4_index.append({'target_id':target,'repair_seed':seed,'drag_indices':list(range(16)),'path':str(path),'sha256':p['cache_files'][name]})
 torch.set_num_threads(2);models=checkpoint_models(p)
 with torch.inference_mode():
  for target in obj.valid[oid]:
   ref,drags,controls=obj.reference(oid,target);context=metric_context(a['xyz'],a['gt'][target],graph.e);lengths=np.linalg.norm(drags,axis=1)
   for seed in (0,1,2):
    probability=a[f'repair{seed}'][target];name=f'{oid}/seed{seed}/target_{target:04d}.npz'
    path=Path(p['cache_root'])/name;require(sha(path)==p['cache_files'][name],'C4 changed between scoring and B input')
    with np.load(path,allow_pickle=False) as z:soft=z['positions']
    xs={}
    for network in ('A','B'):
     s=soft if network=='B' else None;x=features(a,probability,drags,controls,s)
     native=np.stack([obj.features(oid,probability,d,controls,None if s is None else (s[i]-a['xyz'])/lengths[i]) for i,d in enumerate(drags)])
     require(np.array_equal(x,native),'Feature arithmetic changed');xs[network]=x
    for (network,editing),model in models.items():
     # Exactly one call for this checkpoint/target/repair, batching the 16 drags.
     u=model(torch.from_numpy(xs[network])).double().numpy();raw=a['xyz'][None]+u*lengths[:,None,None]
     pred=raw.copy();pred[:,controls]=a['xyz'][controls][None]+drags[:,None]
     append(network,target,seed,raw,pred,ref,drags,controls,context,editing)
 coordinates={}
 for (method,editing),data in exports.items():coordinates[f'{method}_{editing}']=_save_case_arrays(out,method,oid,data,editing)
 write_new(out/'coordinates/C4'/f'{oid}.json',{'point_sha256':sha(Path(p['objects_root'])/oid/'points.npy'),'cache_reused_without_solve':True,'cases':c4_index})
 write_new(out/'constraints'/f'{oid}.json',{'point_sha256':sha(Path(p['objects_root'])/oid/'points.npy'),'targets':constraints})
 for method,values in rows.items():write_new(out/'rows'/method/f'{oid}.json',values)
 receipt={'object_id':oid,'complete':True,'counts':{m:len(v) for m,v in rows.items()},'source_input_hashes':obj.files_read,
  'coordinates':coordinates,'metric_parity_maximum_absolute_error':parity,'C4_recomputed':False,'forward_calls':len(obj.valid[oid])*18}
 require(receipt['counts']=={m:ROWS_PER_TARGET[m]*len(obj.valid[oid]) for m in METHODS},'Object condition coverage failure')
 write_new(out/'object_receipts'/f'{oid}.json',receipt);return receipt


def environment():
 import numpy,scipy,torch
 return {'python':platform.python_version(),'platform':platform.platform(),'numpy':numpy.__version__,'scipy':scipy.__version__,'torch':torch.__version__,'threads':{k:os.environ.get(k) for k in THREADS},'workers':6,'geometry_Torch_threads':1,'network_Torch_threads':2}


def admission(p,heldout):
 """No inference or scoring. All original/frozen file identities first."""
 if heldout:
  from .c_fixed_cache import admit
  g=read(p['cache_generation_plan']['path']);require(sha(p['cache_generation_plan']['path'])==p['cache_generation_plan']['sha256'],'C4 generation plan changed')
  jobs,bindings=admit(g);require(len(jobs)==60 and sum(len(x['targets']) for x in jobs)==496,'Held-out population mismatch')
 else:
  original=read(p['accepted_seen_val_plan']['path']);require(sha(p['accepted_seen_val_plan']['path'])==p['accepted_seen_val_plan']['sha256'],'Seen-val plan changed')
  require(original['plan_sha256']=='230ab9e9f7d15aa391b26a026533faeb830254a802c19785a59bef3ce02d7caf','Not original seen val')
  require(set(p['population'])=={o['object_id'] for o in original['objects']} and p['valid_targets']==459,'Wrong seen-val population')
  bindings=dict(original['file_bindings'])
 for path,h in p['consumed_files_sha256'].items():require(sha(path)==h,'Input file mismatch '+path)
 for c in p['checkpoints']:require(sha(c['path'])==c['sha256'],'Checkpoint identity changed')
 require(sha(p['pca_path'])=='4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913' and p['feature_scale']==10.693102285014964,'PCA/scale changed')
 require(len(p['population'])==p['objects'] and sum(len(x['targets']) for x in p['population'].values())==p['valid_targets'],'Population mismatch')
 for path,h in bindings.items():require(sha(path)==h,'Original accepted file changed')


def run(p,plan_path,rehearsal=False):
 design(p);require(all(os.environ.get(k)=='1' for k in THREADS),'Thread environment mismatch')
 require(environment()==p['environment'],'Unregistered runtime environment')
 if rehearsal:require(p['split']=='val' and p['objects']==55 and p['valid_targets']==459,'Rehearsal accepts full original seen val only')
 else:
  require(p['split']=='edit_holdout' and p['objects']==60 and p['valid_targets']==496,'Wrong held-out scope')
  require(p['confirmed'] and p['A_confirmation'] and p['C_confirmation'] and p['A_separate_release'],'Final evaluation not released')
 repo=Path(__file__).resolve().parents[3]
 for path,h in p['source_sha256'].items():require(sha(repo/path)==h,'Source changed '+path)
 if not rehearsal:
  require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()==p['execution_commit'],'Wrong execution commit')
  require(not subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True).strip(),'Dirty execution checkout')
 for key in ('output','batch_log','preflight'):require(not Path(p[key]).exists(),'New path required '+p[key])
 from multiprocessing import shared_memory
 probe=shared_memory.SharedMemory(create=True,size=8);probe.close();probe.unlink()
 write_new(p['preflight'],{'shared_memory_probe_passed':True,'paths_absent_before_preflight':True,'git_status_porcelain':subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True),'environment':environment(),'source_sha256':p['source_sha256'],'plan_sha256':sha(plan_path),'rehearsal':rehearsal,'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()})
 Path(p['batch_log']).parent.mkdir(parents=True,exist_ok=True)
 with Path(p['batch_log']).open('x'):pass
 event(p['batch_log'],'started',plan_sha256=sha(plan_path),preflight_sha256=sha(p['preflight']),rehearsal=rehearsal)
 try:
  admission(p,not rehearsal);Path(p['output']).mkdir(parents=True,exist_ok=False)
  iterator=iter(sorted(p['population']));pool=ProcessPoolExecutor(max_workers=6);pending=set();completed=[]
  try:
   for _ in range(6):pending.add(pool.submit(evaluate_object,{'object_id':next(iterator),'plan':p,'heldout_released':not rehearsal}))
   while pending:
    done,pending=wait(pending,return_when=FIRST_COMPLETED);receipts=[f.result() for f in done]
    for r in receipts:
     completed.append(r);print(json.dumps({'completed_objects':len(completed),'total':p['objects'],'object_id':r['object_id']}),flush=True)
     oid=next(iterator,None)
     if oid is not None:pending.add(pool.submit(evaluate_object,{'object_id':oid,'plan':p,'heldout_released':not rehearsal}))
  finally:
   for f in pending:f.cancel()
   pool.shutdown(wait=True,cancel_futures=True)
  counts={m:sum(r['counts'][m] for r in completed) for m in METHODS};require(counts==p['expected_rows'],'Incomplete final population')
  for path,h in p['consumed_files_sha256'].items():require(sha(path)==h,'Input changed during batch')
  for path,h in p['source_sha256'].items():require(sha(repo/path)==h,'Source changed during batch')
  receipt={'complete':True,'rehearsal':rehearsal,'counts':counts,'total_conditions':sum(counts.values()),'objects':len(completed),'valid_targets':p['valid_targets'],'checkpoints':p['checkpoints'],'C4_recomputed':False,'coordinates_saved_during_original_forward':True,'final_evaluation_if_not_rehearsal':not rehearsal,'plan_sha256':sha(plan_path),'environment':environment()}
  write_new(Path(p['output'])/'receipt.json',receipt)
  files={f.relative_to(p['output']).as_posix():sha(f) for f in sorted(Path(p['output']).rglob('*')) if f.is_file()};write_new(Path(p['output'])/'FILES_SHA256.json',files)
 except BaseException as e:event(p['batch_log'],'failed',error=repr(e),policy='incomplete; preserve files; no automatic retry');raise
 event(p['batch_log'],'finished',receipt_sha256=sha(Path(p['output'])/'receipt.json'),manifest_sha256=sha(Path(p['output'])/'FILES_SHA256.json'))


def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('check-plan','rehearse','run'));parser.add_argument('--plan',type=Path,required=True);a=parser.parse_args();p=read(a.plan);design(p)
 if a.mode=='check-plan':print(json.dumps({'design_valid':True,'final_evaluation_released':bool(p['confirmed'] and p['A_separate_release']),'no_arrays_loaded':True}));return
 run(p,a.plan,rehearsal=a.mode=='rehearse')
if __name__=='__main__':main()
