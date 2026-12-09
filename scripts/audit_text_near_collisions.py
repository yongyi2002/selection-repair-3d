"""Supplementary anti-jitter audit registered before the first ablation result."""
import json
from pathlib import Path
import numpy as np
ROOT=Path.cwd().resolve();OUT=ROOT/'outputs/text_repair_exp';SOURCE=ROOT/'outputs/scale_cpu/pilot30/objects'
plan=json.loads((OUT/'plan.json').read_text());analysis=json.loads((OUT/'analysis.json').read_text());results={}
for variant in plan['variants']:
 counts={'tuning':[0,0],'validation':[0,0]};details=[]
 for item in plan['objects']:
  oid=item['object_id'];prob=np.load(OUT/oid/(variant+'.npy'));gt=np.load(SOURCE/oid/'gt_mask_set.npy');vis=np.load(SOURCE/oid/'feat_vis.npy').astype(bool);colliding=set();pairs=[]
  for i in range(len(prob)):
   for j in range(i):
    if np.array_equal(gt[i],gt[j]):continue
    a=prob[i]>.5;b=prob[j]>.5;union=int((a|b).sum());iou=float((a&b).sum()/union) if union else 1.;mae=float(np.abs(prob[i]-prob[j])[vis].mean())
    if iou>=.95 and mae<=.01:colliding.update([i,j]);pairs.append({'targets':[j,i],'mask_iou':iou,'soft_mae':mae})
  split='tuning' if oid in plan['tuning_ids'] else 'validation';counts[split][0]+=len(colliding);counts[split][1]+=len(prob);details.append({'object_id':oid,'near_collision_pairs':pairs})
 results[variant]={'fractions':{k:a/max(b,1) for k,(a,b) in counts.items()},'details':details}
chosen=analysis['selected_on_tuning'];baseline=plan['baseline'];passed=bool(chosen and results[chosen]['fractions']['validation']<=results[baseline]['fractions']['validation']-.05)
(OUT/'near_collision_audit.json').write_text(json.dumps({'criterion':'Near-identical mask IoU>=.95 AND soft mean absolute difference<=.01 over visible points. Chosen configuration must reduce validation near-collision target fraction by >=.05 absolute. Both this and original gates required.','pass':passed,'results':results},indent=2))
print(json.dumps({'chosen':chosen,'pass':passed,'baseline':results[baseline]['fractions'],'chosen_fractions':results[chosen]['fractions'] if chosen else None}))
