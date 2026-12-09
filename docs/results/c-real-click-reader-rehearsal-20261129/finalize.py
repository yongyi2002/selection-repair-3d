from pathlib import Path
import json,hashlib,csv,subprocess
import numpy as np
from srepair.edit.c_metrics import aggregate_records
R=Path.cwd();B=Path(__file__).resolve().parent;OLD=R.parent/'selection-repair-c-editor-replay-20261128/outputs/c_editor_replay_20261128'
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
reg=load(B/'REGISTRATION.json')
for p,h in reg['source_sha256'].items():assert sha(R/p)==h
net=load(B/'networks/RESULT.json');geo=load(B/'geometry_attempt3/RESULT.json');assert net['complete'] and geo['complete']
assert all(v['metric_tolerance_passed'] for v in net['summaries'].values())
config=load(OLD/'replay_config.json');refroot=Path(config['val_references'])
comparisons=[]
for key in net['summaries']:
 before=OLD/('replay_'+key[0])/'coordinates'/key
 for new in sorted((B/'networks/coordinates'/key).glob('*.npz')):
  oid=new.stem;stats={}
  with np.load(new,allow_pickle=False) as a,np.load(before/new.name,allow_pickle=False) as b:
   assert np.array_equal(a['target_ids'],b['target_ids']) and np.array_equal(a['repair_seeds'],b['repair_seeds'])
   lengths=[]
   for target in a['target_ids']:
    with np.load(refroot/'objects'/oid/f'target_{target:04d}.npz',allow_pickle=False) as z:lengths.append(np.linalg.norm(z['drags'],axis=1))
   lengths=np.asarray(lengths)
   for name in ('raw_positions','clamped_positions'):
    x,y=a[name],b[name];assert x.dtype==y.dtype==np.float64 and x.shape==y.shape
    diff=np.linalg.norm(x-y,axis=-1)/lengths[:,:,None]
    stats[name]={'max_drag_normalized_L2':float(diff.max()),'RMS_drag_normalized_L2':float(np.sqrt(np.mean(diff**2)))}
    assert diff.max()<=1e-5
  comparisons.append(dict(checkpoint=key,object_id=oid,**stats,new_sha256=sha(new)))
assert len(comparisons)==330
prior_geo=load(R/'docs/results/c-editor-seen-val-replay-20261128/evidence/geometric/RESULT.json')
for method,v in geo['methods'].items():
 for metric,val in v['aggregate']['mean'].items():assert abs(val-prior_geo['methods'][method]['aggregate']['mean'][metric])<=1e-12
receipts=[load(p) for p in (B/'geometry_attempt3/coordinate_receipts').glob('*.json')];assert len(receipts)==55
assert all(v['geometry_metric_maximum_difference']<=1e-12 for v in receipts)
plan=load(R.parent/'selection-repair-c-edit-v4-20261127/outputs/c_lambda_selection_20261127/SELECTION_PLAN.json');pop={o['object_id']:o['valid_targets'] for o in plan['objects']}
rows=[]
for p in (B/'geometry_attempt3/C4_rows').glob('*.json'):rows+=load(p)
assert len(rows)==22032
c4=aggregate_records(rows,expected_targets=pop,expected_repair_seeds=(0,1,2))
original=next(r for r in csv.DictReader((R/'docs/results/c-editor-seen-val-replay-20261128/evidence/statistics/global_means.csv').open()) if r['method']=='C4')
for metric in original:
 if metric!='method':assert abs(c4['mean'][metric]-float(original[metric]))<=1e-12
metric_c_max=0.
for key in net['summaries']:
 oldrows=load(OLD/('replay_'+key[0])/key/'val_rows.json')
 newrows=load(B/'networks'/key/'val_rows.json')
 assert len(oldrows)==len(newrows)==22032
 for a,b in zip(newrows,oldrows):
  assert all(a[k]==b[k] for k in ('object_id','category','target_id','repair_seed','editing_seed','drag_index'))
  assert set(a['metrics'])==set(b['metrics'])
  metric_c_max=max(metric_c_max,max(abs(a['metrics'][k]-b['metrics'][k]) for k in a['metrics']))
assert metric_c_max<=1e-5
result={'status':'COMPLETE_ORIGINAL_SEEN_VAL_READER_REHEARSAL_PASSED','source_commit':'37113e2','source_sha256':reg['source_sha256'],'input_parity':load(B/'INPUT_PARITY.json'),'synthetic_contract_tests':10,'networks':['A_seed0','A_seed1','A_seed2','B_seed0','B_seed1','B_seed2'],'network_metric_rows':132192,'network_coordinate_files_compared':330,'network_raw_and_clamped_maximum_drag_normalized_L2':max(x[n]['max_drag_normalized_L2'] for x in comparisons for n in ('raw_positions','clamped_positions')),'network_metric_tolerance_passed':True,'network_metric_maximum_difference_vs_old_C_replay':metric_c_max,'geometric_rows':51408,'geometric_metric_maximum_absolute_difference':max(v['geometry_metric_maximum_difference'] for v in receipts),'C4_rows':len(rows),'C4_cache_recomputed':False,'C4_original_cache_hashes_all_verified':True,'C4_aggregate_matches_original':True,'C1_C3_historical_coordinate_arrays_available':False,'C1_C3_coordinate_statement':'captured exact unmodified public API outputs in original point order; historical coordinate comparison unavailable; complete saved scalar metric parity verified','solver_or_model_run_on_new_heldout':False,'original_test_access':False,'training_tuning_selection':False,'failed_development_launches_preserved':['geometry: missing VECLIB thread setting; stopped before registration/numeric output','geometry_attempt2: sandbox OpenMP SHM initialization failure; no completed numeric object output'],'successful_geometry_recovery':'geometry_attempt3: same source, inputs, parameters and six workers; shared-memory permission only changed','C4_heldout_or_final_evaluation_released':False,'network_elapsed_seconds':net['elapsed_seconds'],'geometry_elapsed_seconds':geo['elapsed_seconds']}
(B/'COORDINATE_COMPARISON.json').write_text(json.dumps(comparisons,indent=2)+'\n');(B/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
