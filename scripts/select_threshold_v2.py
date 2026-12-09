"""Select one threshold under frozen rules; emit an audit, never launch inference."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from srepair.preprocess.prompt_rerun import sha,digest,file_hashes,validate_intermediate,write_json,POLICY
from srepair.preprocess.threshold_selection import collisions,select,validate_rules
from srepair.preprocess.scale_checks import pilot_gate


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--rules',type=Path,required=True);p.add_argument('--rules-sha256',required=True)
 p.add_argument('--decision-record',type=Path,required=True)
 p.add_argument('--original-pilot-plan',type=Path,required=True)
 p.add_argument('--reference',type=Path,required=True,help='Preregistered baseline objects directory')
 p.add_argument('--run-025',type=Path,required=True);p.add_argument('--run-030',type=Path,required=True);p.add_argument('--run-035',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():p.error('Refusing to overwrite an audit')
 if sha(a.rules)!=a.rules_sha256:p.error('Selection rule hash mismatch')
 rules=json.loads(a.rules.read_text());validate_rules(rules)
 if sha(a.decision_record)!=rules['decision_record_sha256']:p.error('Decision record changed')
 if sha(a.original_pilot_plan)!=rules['original_pilot_plan_sha256']:p.error('Original pilot plan changed')
 old=json.loads(a.original_pilot_plan.read_text())
 if set(old['tuning_ids'])!=set(rules['tuning_ids']) or set(old['validation_ids'])!=set(rules['confirmation_ids']):
  p.error('Pilot selection/confirmation partition differs from original')
 ids=rules['pilot_ids'];reference={};reference_hashes={}
 # Check every split before reading any semantic arrays.
 for oid in ids:
  if Path(oid).name!=oid or oid in ('.','..'):p.error('Unsafe object ID')
  meta=json.loads((a.reference/oid/'meta.json').read_text())
  if meta['split']!='train' or not meta['seen']:p.error('Pilot is not seen-train')
  reference_hashes[oid]=file_hashes(a.reference/oid)
 if digest(reference_hashes)!=rules['reference_hashes_sha256']:p.error('Preregistered reference changed')
 for oid in ids:
  source=a.reference/oid
  reference[oid]=collisions(np.load(source/'raw_prompt_text_logit.npy'),np.load(source/'gt_mask_set.npy').astype(bool),np.load(source/'feat_vis.npy').astype(bool))
 candidates={};gates={};configs={};comparable=None
 for threshold,root in [( .25,a.run_025),(.30,a.run_030),(.35,a.run_035)]:
  cfg=json.loads((root/'run_config.json').read_text());configs[str(threshold)]={'sha256':sha(root/'run_config.json'),'config':cfg}
  if cfg['mode']!='v2-pilot' or set(cfg['object_ids'])!=set(ids) or cfg['text_policy']!=POLICY or cfg['box_filter']!={'containment':.9,'area_ratio':.5}:p.error('Wrong pilot configuration')
  if cfg.get('selection_rules_sha256')!=a.rules_sha256:p.error('Rules were not registered in inference configuration')
  for k in ['box_threshold','text_threshold']:
   if cfg['models'][k]!=threshold:p.error('Detector thresholds do not match candidate')
  common=json.loads(json.dumps(cfg));common['models'].pop('box_threshold');common['models'].pop('text_threshold');common['object_ids']=sorted(common['object_ids'])
  if comparable is not None and comparable!=common:p.error('Candidates differ beyond threshold')
  comparable=common;candidates[threshold]={};records=[]
  for oid in ids:
   folder=root/'objects'/oid;validate_intermediate(folder)
   meta=json.loads((folder/'meta.json').read_text());source=a.reference/oid
   if meta['split']!='train' or not meta['seen']:p.error('Held-out pilot data forbidden')
   original=json.loads((source/'meta.json').read_text())
   for k in ['object_id','category','split','seen','instance_targets']:
    if meta[k]!=original[k]:p.error('Object identity/targets differ')
   if [{k:v for k,v in t.items() if k!='text'} for t in meta['set_targets']] != [{k:v for k,v in t.items() if k!='text'} for t in original['set_targets']]:p.error('Set target identity differs')
   for name in ['points.npy','gt_mask_set.npy','gt_mask_instance.npy','feat_vis.npy','prompt_vis_click.npy']:
    if sha(folder/name)!=reference_hashes[oid][name]:p.error('Immutable data differ')
   completion=json.loads((folder/'complete.json').read_text());actual=file_hashes(folder);actual.pop('complete.json')
   if actual!=completion['files_sha256'] or completion['fingerprint']!=digest({'config':cfg,'source':meta['source_files_sha256']}):p.error('Corrupt or mismatched output')
   prob=np.load(folder/'raw_prompt_text_logit.npy');gt=np.load(folder/'gt_mask_set.npy').astype(bool);vis=np.load(folder/'feat_vis.npy').astype(bool)
   stats=collisions(prob,gt,vis);candidates[threshold][oid]=stats
   cp=np.load(folder/'raw_prompt_click_logit.npy')>.5;cg=np.load(folder/'gt_mask_instance.npy').astype(bool)
   ci=(cp&cg).sum(1)/np.maximum((cp|cg).sum(1),1)
   records.append({'category':meta['category'],'coverage':float(vis.mean()),'seconds':completion['processing_seconds'],
                  'set_targets':len(prob),'metrics':{'text':[{'iou':x} for x in stats['target_ious']],'click':[{'iou':float(x)} for x in ci]},
                  'hard_prompt_collisions':[{'targets':pair['targets']} for pair in stats['pairs'] if pair['hard']]})
  gates[threshold]=pilot_gate(records)
 result=select(rules,reference,candidates,gates)
 result.update(rules=rules,rules_sha256=a.rules_sha256,input_configs=configs,reference=reference,
               per_object_candidates={str(k):v for k,v in candidates.items()},original_gates={str(k):v for k,v in gates.items()})
 write_json(a.output,result)
 print(json.dumps({k:result[k] for k in ['selected_threshold','confirmation_passed','bulk_authorized']}))
 if not result['confirmation_passed']:sys.exit(1)
if __name__=='__main__':main()
