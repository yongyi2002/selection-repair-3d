"""Predeclared 2x2x3 text-source ablation on development objects only."""
import os,sys,json,time,hashlib,copy,fcntl,argparse
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.special import expit
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--workspace',type=Path,default=Path.cwd())
parser.add_argument('--output',type=Path);parser.add_argument('--source',type=Path)
parser.add_argument('--detector-path',type=Path);parser.add_argument('--sam-checkpoint',type=Path)
parser.add_argument('--detector-id',default='IDEA-Research/grounding-dino-tiny')
parser.add_argument('--detector-revision');parser.add_argument('--sam-type',choices=['vit_b','vit_h'],default='vit_b')
parser.add_argument('--device',choices=['cpu','cuda'],default='cpu');parser.add_argument('--threshold',type=float,choices=[.25,.30,.35],default=.25)
parser.add_argument('--reinfer-original',action='store_true',help='Required for changed detector/model/threshold; never reuse v1 boxes as a new-model result')
args=parser.parse_args()
if (args.threshold!=.25 or args.sam_type!='vit_b' or args.detector_id!='IDEA-Research/grounding-dino-tiny') and not args.reinfer_original:
 parser.error('Changed models/threshold require --reinfer-original')
ROOT=args.workspace.resolve();os.chdir(ROOT);REPO=Path(__file__).resolve().parents[1];OUT=args.output or ROOT/'outputs/text_repair_exp';SOURCE=args.source or ROOT/'outputs/scale_cpu/pilot30/objects'
OUT.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(ROOT/'work/partnext/deps'),str(REPO/'src'),str(REPO/'scripts'),str(ROOT/'work/local_a_probe/vendor/python'),str(ROOT/'work/local_a_probe/vendor/segment-anything-main')]
import torch
from srepair.preprocess.prompts_text import GroundedSAM
from srepair.preprocess.text_candidates import keep_non_enclosing,candidate_maps
from srepair.preprocess.lift import lift_soft_prob
from srepair.preprocess.scale_checks import pilot_gate
from build_development_data import metric
lock=(OUT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)

def save(path,obj):
 path=Path(path);temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2));temp.replace(path)
def status(stage,**fields):save(OUT/'status.json',dict(stage=stage,updated_unix=time.time(),pid=os.getpid(),**fields))
items=json.loads((ROOT/'outputs/scale_cpu/pilot_manifest.json').read_text());tuning=[]
for cat in sorted({x['category'] for x in items}):
 group=sorted([x for x in items if x['category']==cat],key=lambda x:hashlib.sha256(('text-ablation'+x['object_id']).encode()).hexdigest());tuning.append(group[0]['object_id'])
items.sort(key=lambda x:(x['object_id'] not in tuning,x['category'],x['object_id']))
variants=[f'{query}__{fusion}__{selection}' for query in ('original','context') for fusion in ('all','non_enclosing') for selection in ('quality','consistent','clipped')];baseline='original__all__quality'
plan={'objects':items,'tuning_ids':tuning,'validation_ids':[x['object_id'] for x in items if x['object_id'] not in tuning],'variants':variants,'baseline':baseline,'context_query':'original part phrase without trailing period + of the + lowercase object category + period; no leaf targets merged','box_filter':{'containment':.9,'small_large_area_max':.5},'sam_consistency_score':'predicted quality - 0.5 * foreground fraction outside detection box','clipped':'original selected SAM mask zeroed outside detection box','selection_rule':'Choose on 6 fixed objects only: object-macro IoU gain >=.01 and collision target fraction reduction >=.05; maximize mean object IoU minus .2 collision fraction. Require remaining 24 objects IoU no worse by >.01 and collision reduction >=.05 AND all original 30-object gates. No individual GT-based candidate selection.','scope':'All 30 were development data already. The 24-object confirmation is not an untouched final test. Keep all failures. No original output overwritten.'}
from srepair.preprocess.prompt_rerun import model_provenance
detector_path=args.detector_path or ROOT/'work/local_a_probe/weights/grounding-dino-tiny'
sam_path=args.sam_checkpoint or ROOT/'work/local_a_probe/weights/sam_vit_b_01ec64.pth'
if args.sam_type!='vit_b' and args.sam_checkpoint is None:raise ValueError('Explicit SAM checkpoint required')
plan['model_provenance']=model_provenance(detector_path,sam_path,args.detector_id,args.detector_revision,args.sam_type,args.device,args.threshold,strict=args.reinfer_original)
plan['reinfer_original']=args.reinfer_original
plan['scope_warning']='Historical 12-policy ablation only. NOT the approved fixed-policy v2 threshold selection procedure.'
if (OUT/'plan.json').exists():assert json.loads((OUT/'plan.json').read_text())==plan
else:save(OUT/'plan.json',plan)
torch.set_num_threads(4);torch.manual_seed(20261124);model=GroundedSAM(detector_path,sam_path,device=args.device,threshold=args.threshold,sam_type=args.sam_type,detector_id=args.detector_id,detector_revision=args.detector_revision)
records=[]
try:
 for item in items:
  oid=item['object_id'];out=OUT/oid;out.mkdir(exist_ok=True);source=SOURCE/oid
  if (out/'results.json').exists():records.append(json.loads((out/'results.json').read_text()));continue
  status('running',completed=len(records),target=30,current_object=oid,category=item['category']);start=time.time()
  meta=json.loads((source/'meta.json').read_text());assert meta['seen'] and meta['split']=='train', 'Development diagnostics must not read val/test';det=json.loads((source/'detections.json').read_text())['set_targets'];cams=json.loads((source/'cameras.json').read_text())['views'];points=np.load(source/'points.npy');vis=np.load(source/'visibility_by_view.npy');gt=np.load(source/'gt_mask_set.npy');raw=np.load(source/'raw_prompt_text_logit.npy');ns=len(gt)
  sums={v:np.zeros_like(raw,dtype=np.float64) for v in variants};votes={v:np.zeros_like(raw,dtype=np.float64) for v in variants};details=[]
  for vi,cam in enumerate(cams):
   rgb=np.asarray(Image.open(source/'rgb'/f'view_{vi:02d}.png'));model.set_image(rgb)
   for ti,target in enumerate(meta['set_targets']):
    old=next(x for x in det if x['name']==target['name']);vr=next(x for x in old['views'] if x['view']==vi)
    context=target['text'].rstrip('. ')+' of the '+item['category'].lower()+'.'
    inputs=model.processor(images=Image.fromarray(rgb),text=context,return_tensors='pt').to(model.device)
    with torch.inference_mode():pred=model.detector(**inputs)
    detected=model.processor.post_process_grounded_object_detection(pred,input_ids=inputs['input_ids'],threshold=args.threshold,text_threshold=args.threshold,target_sizes=[rgb.shape[:2]])[0]
    options={'original':{'boxes':np.asarray([b['box'] for b in vr['boxes']]).reshape(-1,4),'scores':[b['score'] for b in vr['boxes']],'text':target['text']},'context':{'boxes':detected['boxes'].cpu().numpy(),'scores':detected['scores'].cpu().tolist(),'text':context}}
    if args.reinfer_original:
     original_inputs=model.processor(images=Image.fromarray(rgb),text=target['text'],return_tensors='pt').to(model.device)
     with torch.inference_mode():original_pred=model.detector(**original_inputs)
     original=model.processor.post_process_grounded_object_detection(original_pred,input_ids=original_inputs['input_ids'],threshold=args.threshold,text_threshold=args.threshold,target_sizes=[rgb.shape[:2]])[0]
     options['original']={'boxes':original['boxes'].cpu().numpy(),'scores':original['scores'].cpu().tolist(),'text':target['text']}
    for query,option in options.items():
     boxes=option['boxes'];keep=keep_non_enclosing(boxes);maps={(f,s):np.zeros(rgb.shape[:2],np.float32) for f in ('all','non_enclosing') for s in ('quality','consistent','clipped')};boxrecords=[]
     for bi,box in enumerate(boxes):
      logits,scores,_=model.sam.predict(box=box,multimask_output=True,return_logits=True);candidate,info=candidate_maps(expit(logits),scores,box);boxrecords.append({'box':box.tolist(),'score':option['scores'][bi],'retained_non_enclosing':bool(keep[bi]),**info})
      for (fusion,selection),acc in maps.items():
       if fusion=='all' or keep[bi]:np.maximum(acc,candidate[selection],out=acc)
     for (fusion,selection),prob in maps.items():
      key=f'{query}__{fusion}__{selection}';sums[key][ti]+=lift_soft_prob({vi:prob},points,cams,vis,[vi],'logit_mean');votes[key][ti]+=lift_soft_prob({vi:prob>.5},points,cams,vis,[vi],'vote')
     details.append({'target_index':ti,'view':vi,'query':query,'text':option['text'],'boxes':boxrecords})
   print(oid,vi+1,'/8',flush=True)
  den=np.maximum(vis.sum(0),1);allvis=vis.any(0);pervariant={};baseq=json.loads((source/'quality.json').read_text())
  for variant in variants:
   prob=(sums[variant]/den).astype(np.float32);vote=(votes[variant]/den).astype(np.float32);np.save(out/(variant+'.npy'),prob);np.save(out/(variant+'_vote.npy'),vote)
   q=copy.deepcopy(baseq);q['metrics']['text']=[{'name':x['name'],**metric(prob[i],gt[i])} for i,x in enumerate(meta['set_targets'])];q['hard_prompt_collisions']=[]
   for i in range(ns):
    for j in range(i):
     if np.array_equal(prob[i]>.5,prob[j]>.5) and not np.array_equal(gt[i],gt[j]):q['hard_prompt_collisions'].append({'targets':[meta['set_targets'][j]['name'],meta['set_targets'][i]['name']],'soft_mae':float(np.abs(prob[i]-prob[j])[allvis].mean()),'empty':bool(not (prob[i]>.5).any())})
   pervariant[variant]=q
  delta=float(np.max(np.abs(np.load(out/(baseline+'.npy'))-raw)))
  if not args.reinfer_original and delta>1e-4:raise RuntimeError(f'Baseline reproduction failed: max probability delta {delta}')
  result={'object_id':oid,'category':item['category'],'seconds':time.time()-start,'baseline_max_delta':delta,'variants':pervariant};save(out/'detections.json',details);save(out/'results.json',result);records.append(result)
  status('running',completed=len(records),target=30,current_object=oid)
 def stats(key,ids):
  qs=[r['variants'][key] for r in records if r['object_id'] in ids];total=sum(q['set_targets'] for q in qs);collide=sum(len({n for pair in q['hard_prompt_collisions'] for n in pair['targets']}) for q in qs)
  return {'object_macro_iou':float(np.mean([np.mean([t['iou'] for t in q['metrics']['text']]) for q in qs])),'collision_fraction':collide/max(total,1),'objects':len(qs)}
 comparison={k:{'tuning':stats(k,tuning),'validation':stats(k,plan['validation_ids']),'all':stats(k,[x['object_id'] for x in items]),'gate':pilot_gate([r['variants'][k] for r in records])} for k in variants}
 eligible=[k for k in variants if comparison[k]['tuning']['object_macro_iou']>=comparison[baseline]['tuning']['object_macro_iou']+.01 and comparison[k]['tuning']['collision_fraction']<=comparison[baseline]['tuning']['collision_fraction']-.05]
 chosen=max(eligible,key=lambda k:comparison[k]['tuning']['object_macro_iou']-.2*comparison[k]['tuning']['collision_fraction']) if eligible else None
 approved=False
 if chosen:
  b=comparison[baseline]['validation'];v=comparison[chosen]['validation'];approved=v['object_macro_iou']>=b['object_macro_iou']-.01 and v['collision_fraction']<=b['collision_fraction']-.05 and comparison[chosen]['gate']['pass']
 save(OUT/'analysis.json',{'selected_on_tuning':chosen,'eligible_for_integration':bool(approved),'comparison':comparison,'note':'Original rays/schema were validated. Candidate probability/vote arrays additionally need full integrated-schema validation before bulk processing. No 500-object run launched by this diagnostic.'})
 status('candidate_ready_for_integration' if approved else 'stopped_no_valid_improvement',completed=30,target=30,chosen=chosen)
except Exception as exc:
 status('error',completed=len(records),error=str(exc));raise
