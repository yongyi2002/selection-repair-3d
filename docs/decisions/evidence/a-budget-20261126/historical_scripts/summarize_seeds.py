import pathlib,json,fcntl,datetime
import numpy as np
r=pathlib.Path(__file__).resolve().parents[2];out=r/'outputs/training_budget_review'
lock=open(out/'run.lock','a');fcntl.flock(lock,fcntl.LOCK_EX)
read=lambda p:json.loads(p.read_text())
reports={}; runs=[]
for seed in (0,1,2):
 for steps in (4000,8000):
  p=out/f'click_dino_seed{seed}_{steps}'
  if not (p/'results.json').exists():raise RuntimeError(f'Missing completed run: {p}')
  v=read(p/'results.json');m=read(p/'val/identity/metrics.json')['seen'];a=read(p/'audit.json');assert a['test_arrays_read'] is False
  reports[seed,steps]=m
  runs.append({'seed':seed,'steps':steps,'threshold':v['output_threshold'],'metrics':m['category_macro'],'fixed_0_5_iou':next(t['seen_val_category_macro_iou'] for t in v['threshold_selection'] if t['threshold']==.5),'elapsed_seconds':v['elapsed_seconds']})
base=reports[0,4000];ids=sorted(base['objects']);rng=np.random.default_rng(20261126);comparison={}
for metric in ('iou','precision','recall'):
 means={steps:np.array([np.mean([reports[s,steps]['objects'][i][metric] for s in (0,1,2)]) for i in ids]) for steps in (4000,8000)}
 d=means[8000]-means[4000];samples=[]
 for cat in sorted(base['categories']):
  ix=[j for j,i in enumerate(ids) if base['objects'][i]['category']==cat];v=d[ix];samples.append(v[rng.integers(0,len(v),(10000,len(v)))].mean(1))
 seed_d=[reports[s,8000]['category_macro'][metric]-reports[s,4000]['category_macro'][metric] for s in (0,1,2)]
 comparison[metric]={'mean_difference':float(np.mean(seed_d)),'seed_differences':seed_d,'seed_difference_sd':float(np.std(seed_d,ddof=1)),'paired_category_stratified_object_bootstrap_95_ci':np.quantile(np.mean(samples,axis=0),[.025,.975]).tolist()}
res={'runs':runs,'comparison':comparison,'test_arrays_read':False,'interpretation_limits':['Exploratory validation analysis after seed-0 results were observed.','Bootstrap averages seeds within objects first and does not quantify full training-seed uncertainty.','No automatic change to formal configuration or E7 budget.']}
(out/'three_seed_analysis.json').write_text(json.dumps(res,indent=2)+'\n')
lines=['Three-seed exploratory budget comparison: click PointNet++ + DINO','', 'Seed | Steps | Category-macro IoU (%) | Fixed-0.5 IoU (%) | Selected threshold']
for v in runs:lines.append(f"{v['seed']} | {v['steps']} | {100*v['metrics']['iou']:.3f} | {100*v['fixed_0_5_iou']:.3f} | {v['threshold']}")
lines+=['',json.dumps(comparison,indent=2),'',*res['interpretation_limits']]
(out/'THREE_SEED_RESULTS.txt').write_text('\n'.join(lines)+'\n')
(out/'status.json').write_text(json.dumps({'stage':'three_seed_analysis_complete','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'test_arrays_read':False},indent=2)+'\n')
