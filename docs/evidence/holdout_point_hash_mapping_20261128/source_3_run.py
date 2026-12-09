"""New holdout input construction only. No predictions, scores or reference solves."""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['MPLCONFIGDIR']='/tmp/srepair-holdout-mpl'
import sys,json,time,hashlib,fcntl,argparse
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parents[2];REPO=R/'work/a-edit-teacher-evidence'
sys.path[:0]=[str(R/'work/partnext/deps'),str(R/'work/local_a_probe/vendor/python'),str(R/'work/local_a_probe/vendor/segment-anything-main'),str(REPO/'src')]
import numpy as np,torch
from segment_anything import sam_model_registry,SamPredictor
from srepair.preprocess.prompts_text import GroundedSAM
from srepair.preprocess.dino import load_dino,lift_dino
from srepair.preprocess.lift import lift_soft_prob
from prepare import prepare
O=R/'outputs/edit_holdout_preprocess';LOCK=(O/'run.lock').open('w');fcntl.flock(LOCK,fcntl.LOCK_EX|fcntl.LOCK_NB)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=1);args=ap.parse_args()
freeze=R/'outputs/edit_holdout_dedup/frozen_holdout60.json';items=json.loads(freeze.read_text())['objects']
base=json.loads((R/'outputs/scale_gpu/bulk500.json').read_text())
samfile=R/'work/demo_integration/weights/sam_vit_h_4b8939.pth';dinofile=R/'work/local_a_probe/weights/dinov2_vits14_pretrain.pth'
assert sha(samfile)=='a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e'
sourcefiles=[Path(__file__),Path(__file__).with_name('prepare.py')]+[REPO/'src/srepair/preprocess'/n for n in ['render.py','visibility.py','prompts_click.py','prompts_text.py','dino.py','lift.py']]
reg={'frozen_list_sha256':sha(freeze),'weights':{'sam_vit_h':sha(samfile),'dinov2_vits14':sha(dinofile)},'source':{str(p.relative_to(R)):sha(p) for p in sourcefiles},'torch':torch.__version__,'device':'cpu','threads':4,'protocol':'click only; SAM quality argmax; float32 points for prompt lift; original float64 sample coordinates for frozen DINO projection; no metrics'}
rp=O/'registration.json'
if rp.exists():assert json.loads(rp.read_text())==reg,'Configuration changed'
else:save(rp,reg)
torch.set_num_threads(4);torch.manual_seed(base['seed']);t=time.perf_counter()
model=GroundedSAM.__new__(GroundedSAM);model.device='cpu';model.sam=SamPredictor(sam_model_registry['vit_h'](checkpoint=str(samfile)).eval())
dinosource=next(Path('/Users/seraaaaa/.cache/torch/hub').glob('facebookresearch_dinov2_*'));dino=load_dino(dinosource,dinofile)
save(O/'environment.json',{'registration':reg,'model_load_seconds':time.perf_counter()-t,'dino_source':str(dinosource)})
for number,row in enumerate(items[:args.limit],1):
 oid=row['object_id'];out=O/'objects'/oid;done=out/'processing.json'
 if done.exists():
  for n,h in json.loads(done.read_text())['files'].items():assert sha(out/n)==h
  continue
 save(O/'status.json',{'stage':'processing','current_id':oid,'ordinal':number,'requested':args.limit,'frozen_total':60})
 start=time.perf_counter();mesh=R/'work/edit_holdout_acquisition'/f'{oid}.glb';ann=R/'work/scale_cpu/annotations'/f'{oid}.json'
 assert sha(mesh)==row['mesh_sha256'] and sha(ann)==row['annotation_sha256']
 item={'object_id':oid,'category':row['category'],'mesh':str(mesh.relative_to(R)),'annotation':str(ann.relative_to(R))}
 asset,rgb,cams,vis,clicks,meta,geometry_seconds=prepare(item,SimpleNamespace(output=O,source_root=R),base)
 # Same geometry sampler as structural screening; no post-freeze object replacement.
 np.testing.assert_array_equal(asset['points'],np.load(R/'work/edit_holdout_acquisition'/f'{oid}_points.npy'))
 points=np.load(out/'points.npy');acc=np.zeros((len(clicks),len(points)),float);vote=np.zeros_like(acc);pred=[];timings=[]
 for vi in sorted({v for c in clicks for v in c['views']}):
  t=time.perf_counter();model.set_image(rgb[vi]);encoding=time.perf_counter()-t;t=time.perf_counter()
  for ii,c in enumerate(clicks):
   if vi not in c['views']:continue
   per=next(x for x in c['per_view'] if x['view']==vi);prob,record=model.segment(clicks=np.asarray([p['pixel_xy'] for p in per['clicks']],np.float32))
   acc[ii]+=lift_soft_prob({vi:prob},points,cams,vis,[vi],'logit_mean');vote[ii]+=lift_soft_prob({vi:prob>.5},points,cams,vis,[vi],'vote')
   pred.append({'instance_id':c['instance_id'],'view':vi,**record})
  timings.append({'view':vi,'sam_encode_seconds':encoding,'prompt_seconds':time.perf_counter()-t})
 for i,c in enumerate(clicks):
  denom=np.maximum(vis[c['views']].sum(0),1);acc[i]/=denom;vote[i]/=denom
 np.save(out/'raw_prompt_click_logit.npy',acc.astype(np.float32));np.save(out/'raw_prompt_click_vote.npy',vote.astype(np.float32))
 save(out/'click_predictions.json',pred);t=time.perf_counter();feat=lift_dino(rgb,asset['points'],cams,vis,dino);dino_seconds=time.perf_counter()-t;np.save(out/'dino_feat.npy',feat)
 meta.update(input_protocol_version='post_freeze_click_v2_cpu',model_provenance=reg,training_ready=False,evaluation_ready=False);save(out/'meta.json',meta)
 for a in [acc,vote,feat]:assert np.isfinite(a).all()
 assert acc.shape==(len(meta['instance_targets']),2048) and feat.shape==(2048,384)
 assert (acc>=0).all() and (acc<=1).all() and (vote>=0).all() and (vote<=1).all()
 files={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
 save(done,{'object_id':oid,'targets':len(clicks),'geometry_seconds':geometry_seconds,'sam_timings':timings,'dino_seconds':dino_seconds,'wall_seconds':time.perf_counter()-start,'files':files,'checks':'Input hashes, point order, shapes, finite values, probability range; NO semantic quality metrics'})
 print(number,oid,'seconds',round(time.perf_counter()-start,2),flush=True)
save(O/'status.json',{'stage':'requested_batch_complete','requested':args.limit,'frozen_total':60,'completed':len(list((O/'objects').glob('*/processing.json'))),'scope':'Input preprocessing only; no repair/edit inference or scoring'})
