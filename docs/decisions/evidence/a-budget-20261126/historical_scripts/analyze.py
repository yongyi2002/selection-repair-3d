import pathlib,json,hashlib,datetime
import numpy as np
r=pathlib.Path(__file__).resolve().parents[2];out=r/'outputs/training_budget_review';ref=r/'work/training_budget_reference/E6_pointnet2/click/b_dino/seed0'
read=lambda p:json.loads(p.read_text())
a=read(out/'click_dino_seed0_4000/val/identity/metrics.json')['seen'];b=read(out/'click_dino_seed0_8000/val/identity/metrics.json')['seen'];rng=np.random.default_rng(20261126)
boot={}
for metric in ['iou','precision','recall']:
 samples=[]
 for cat in sorted(a['categories']):
  ids=sorted(k for k,v in a['objects'].items() if v['category']==cat)
  d=np.array([b['objects'][i][metric]-a['objects'][i][metric] for i in ids])
  samples.append(d[rng.integers(0,len(d),(10000,len(d)))].mean(1))
 boot[metric]={'difference':b['category_macro'][metric]-a['category_macro'][metric],'paired_stratified_object_bootstrap_95_ci':np.quantile(np.mean(samples,axis=0),[.025,.975]).tolist()}
replay=[];flips=0
for p in sorted((ref/'val/identity').glob('*.npy')):
 x=np.load(p);y=np.load(out/'reference_replay/val/identity'/p.name);replay.append(np.abs(x-y).ravel());flips+=int(np.count_nonzero((x>=.5)!=(y>=.5)))
d=np.concatenate(replay)
result={'purpose':'Exploratory single-seed training-budget analysis on seen validation only','seed':0,'objects':55,'targets':460,'steps_4000':a['category_macro'],'steps_8000':b['category_macro'],'comparison':boot,'thresholds':[.5,.5],'reference_replay':{'max_probability_difference':float(d.max()),'mean_probability_difference':float(d.mean()),'threshold_mask_changed_points':flips,'reference_iou':read(ref/'val/identity/metrics.json')['seen']['category_macro']['iou'],'replay_iou':read(out/'reference_replay/val/identity/metrics.json')['seen']['category_macro']['iou']},'limitations':['Single seed; object bootstrap does not estimate training-seed uncertainty.','Validation has previously informed model selection; these are exploratory results.','Original Linux torch 2.5.1 training differs from macOS torch 2.10.0; compare matched local 4000 and 8000 runs.','No test arrays read; no formal configuration or E7 budget changed.'],'category_iou_differences':{k:b['categories'][k]['iou']-a['categories'][k]['iou'] for k in a['categories']}}
(out/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
lines=['Training-budget check: click PointNet++ + DINO, seed 0','', 'Local CPU, real v2 prompts; unchanged model, PCA, loss, optimizer and threshold grid.','4000 steps: category-macro IoU 54.56%, precision 64.24%, recall 76.47%.','8000 steps: category-macro IoU 56.07%, precision 64.58%, recall 79.09%.',f"IoU difference: +1.51 percentage points; object-bootstrap 95% interval: {boot['iou']['paired_stratified_object_bootstrap_95_ci']} (fraction units).",'Both selected threshold 0.5, so the fixed-0.5 comparison is identical.','',*result['limitations'],'','Interpretation: a modest seed-0 gain; insufficient to change the formal training budget. Replicate the matched pair across seeds before making such a decision.']
(out/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
(out/'status.json').write_text(json.dumps({'stage':'complete_analyzed','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'test_arrays_read':False},indent=2)+'\n')
print(json.dumps(result,indent=2))
