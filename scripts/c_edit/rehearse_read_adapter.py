"""Full original seen-val rehearsal only. No held-out batch command exists here."""
import argparse,json,os,time,hashlib
from pathlib import Path
import numpy as np
from srepair.edit.c_input_adapter import RealClickEditObjects,seen_val_store
from srepair.edit import c_editor_geometric_val as geo
from srepair.edit import c_editor_replay as replay
from srepair.edit.b_train import EditConfig,open_split
ORIGINAL_WORKER=geo.worker
ORIGINAL_SCORE=geo.score_variant
ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT.parent/'selection-repair-c-editor-replay-20261128/outputs/c_editor_replay_20261128'
CONFIG=OLD/'replay_preparation/replay_config.json'
# The accepted config was retained at the top level of the original preparation.
if not CONFIG.exists():CONFIG=OLD/'replay_config.json'
PLAN=ROOT.parent/'selection-repair-c-edit-v4-20261127/outputs/c_lambda_selection_20261127/SELECTION_PLAN.json'
AUDIT=OLD/'package_audit/REPORT.json'

def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def geometry_worker(job):
 geo.open_split=seen_val_store
 original=ORIGINAL_SCORE;calls=[];out=Path(job['output']);oid=job['object_id']
 def capture(*args,**kwargs):
  result=original(*args,**kwargs);i=len(calls);dest=out/'coordinates'/oid/f'case_{i:04d}.npz';dest.parent.mkdir(parents=True,exist_ok=True)
  np.savez(dest,clamped_positions=result[0]);calls.append({'path':str(dest),'sha256':sha(dest),'method':args[0]})
  return result
 geo.score_variant=capture
 result=ORIGINAL_WORKER(job)
 old=json.loads((OLD/'geometric_baselines/objects'/f'{oid}.json').read_text())
 new=json.loads(Path(result[1]).read_text());diff=0.
 for method,rows in new['rows'].items():
  assert len(rows)==len(old['rows'][method])
  for a,b in zip(rows,old['rows'][method]):
   assert all(a[k]==b[k] for k in ('object_id','category','target_id','repair_seed','drag_index'))
   diff=max(diff,max(abs(a['metrics'][k]-b['metrics'][k]) for k in a['metrics']))
 assert diff<=1e-12
 objs=seen_val_store(EditConfig(**job['config']),'val',ids=[oid]);a=objs.object(oid)
 c4=[];graph=geo.prepare_graph(a['xyz']);cachemeta=json.loads((Path(job['config']['soft_val'])/'soft_meta.json').read_text())
 for target in objs.valid[oid]:
  ref,drags,controls=objs.reference(oid,target)
  for seed in (0,1,2):
   name=f'seed{seed}/target_{target:04d}.npz';path=Path(job['config']['soft_val'])/oid/name
   assert sha(path)==cachemeta['files'][oid][name]
   with np.load(path,allow_pickle=False) as z:pred=z['positions']
   assert np.array_equal(pred[:,controls],a['xyz'][controls][None]+drags[:,None])
   vals=geo.post_control_metrics(a['xyz'],pred,ref,drags,controls,replay.metric_context(a['xyz'],a['gt'][target],graph.e))
   for d,m in enumerate(vals):c4.append(dict(object_id=oid,category=a['meta']['category'],target_id=target,repair_seed=seed,drag_index=d,metrics=m))
 write(out/'C4_rows'/f'{oid}.json',c4)
 write(out/'coordinate_receipts'/f'{oid}.json',{'files':calls,'geometry_metric_maximum_difference':diff,'C4_cache_hashes_verified':True,'C4_coordinates':'exact accepted cache; no new solve','historical_C1_C3_coordinates_available':False,'point_sha256':sha(Path(job['config']['objects'])/oid/'points.npy')})
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['synthetic','inputs','networks','geometry']);p.add_argument('--out',type=Path,required=True);p.add_argument('--config',type=Path,default=CONFIG);p.add_argument('--audit',type=Path);a=p.parse_args()
 if a.mode=='synthetic':
  import tempfile
  with tempfile.TemporaryDirectory() as t:
   r=Path(t);o=r/'objects/synthetic';o.mkdir(parents=True);ref=r/'refs/objects/synthetic';ref.mkdir(parents=True)
   np.savez(r/'pca.npz',mean=np.zeros(384),components=np.eye(64,384))
   write(ref/'audit.json',{'targets':[{'target_index':0,'valid':True}]})
   rng=np.random.default_rng(0);xyz=rng.normal(size=(2048,3)).astype('float32');d=np.tile([.1,0,0],(16,1));pred=np.tile(xyz.astype(float),(16,1,1));pred[:,0]+=d
   np.savez(ref/'target_0000.npz',positions=pred,drags=d,control_indices=np.array([0]))
   meta=dict(object_id='synthetic',category='synthetic',split='edit_holdout',seen=True,instance_targets=[{'instance_id':0}],input_protocol_version='post_freeze_click_v2_cpu');write(o/'meta.json',meta)
   for name,value in {'points':xyz,'feat_vis':np.ones(2048,np.uint8),'prompt_vis_click':np.ones((1,2048),np.uint8),'gt_mask_instance':np.ones((1,2048),np.uint8),'raw_prompt_click_logit':np.full((1,2048),.4,np.float32),'dino_feat':np.zeros((2048,384),np.float32)}.items():np.save(o/(name+'.npy'),value)
   runs={}
   for seed in (0,1,2):runs[seed]=r/f'seed{seed}';runs[seed].mkdir();np.save(runs[seed]/'synthetic.npy',np.full((1,2048),.5,np.float32))
   obj=RealClickEditObjects(r/'objects',r/'refs',r/'pca.npz',1.,['synthetic'],repair_probabilities=runs,split='edit_holdout',allow_heldout=True)
   data=obj.object('synthetic');obj.reference('synthetic',0)
   assert obj.features('synthetic',data['repair0'][0],d[0],np.array([0])).shape==(2048,75)
   assert obj.features('synthetic',data['repair0'][0],d[0],np.array([0]),np.zeros((2048,3))).shape==(2048,78)
   assert not any('sim_prompt' in x for x in obj.files_read)
   meta['input_protocol_version']='wrong';write(o/'meta.json',meta)
   bad=RealClickEditObjects(r/'objects',r/'refs',r/'pca.npz',1.,['synthetic'],repair_probabilities=runs,split='edit_holdout',allow_heldout=True)
   try:bad.object('synthetic')
   except ValueError:pass
   else:raise ValueError('Wrong protocol accepted')
   write(a.out,{'synthetic_schema':True,'no_simulator_file_exists':True,'features':[75,78],'references_checked':True,'wrong_protocol_rejected':True,'real_heldout_read':False})
  return
 cfg=EditConfig(**json.loads(a.config.read_text()))
 if a.mode=='inputs':
  old=open_split(cfg,'val');new=seen_val_store(cfg,'val');assert old.ids==new.ids and old.valid==new.valid;count=0
  for oid in old.ids:
   x,y=old.object(oid),new.object(oid)
   for k in ('xyz','dino','feat_vis','neighbors','gt','raw','repair0','repair1','repair2'):assert np.array_equal(x[k],y[k]),(oid,k)
   assert 'sim' not in y
   for target in new.valid[oid]:
    ref,drags,controls=new.reference(oid,target)
    for seed in (0,1,2):
     mask=y[f'repair{seed}'][target]
     for drag in drags:
      for extra in (None,np.zeros((2048,3))):assert np.array_equal(old.features(oid,mask,drag,controls,extra),new.features(oid,mask,drag,controls,extra));count+=1
  write(a.out,{'objects':len(new.ids),'valid_targets':sum(map(len,new.valid.values())),'feature_matrices_bitwise_checked':count,'all_equal':True,'adapter_reads_simulator':False,'heldout_read':False})
 elif a.mode=='networks':
  replay.open_split=seen_val_store
  replay.run(a.config,OLD/'extracted/edit_runs',a.out,['A','B'],PLAN,a.audit,threads=2)
 else:
  geo.open_split=seen_val_store;geo.worker=geometry_worker
  geo.run(a.config,PLAN,a.out,workers=6)
if __name__=='__main__':main()
