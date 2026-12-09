from pathlib import Path
from collections import defaultdict
import json,hashlib,gzip,datetime
import numpy as np
ROOT=Path('/Users/twentee/Documents/Codex/2026-11-20/genj')
j=ROOT/'outputs/segment_vote_registration_20261208/aws_user_direct_v1/downloaded'
r=j/'outputs/test-user-direct-v1'
repo=ROOT/'work/selection-repair-c-segment-vote-20261208'
objects=ROOT/'work/selection-repair-yunxiang-e6/data/v21_release/simulator_v21/objects'
out=j.parent/'independent_audit'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
plan=read(repo/'docs/plans/segment-vote-test-20261208/REGISTRATION.json')
receipt=read(r/'receipt.json'); records=read(r/'records.json'); summary=read(r/'summary.json')
checks={}; comparisons=[]
archive=j.parent/'segvote_aws_test_user_direct_v1_results.tar.gz'
assert sha(archive)=='71d308d248d73ac6f6161612a651d6f0ac5086dfee8e82092c5075422053cf20'
checks['archive_sha256']=sha(archive)
manifest=read(r/'FILES_SHA256.json')
assert all(sha(r/name)==value for name,value in manifest.items())
checks['output_file_hashes_verified']=len(manifest)
assert receipt['head']=='14802663ed9a1e37dde2a9388ebfc690a598eb93' and receipt['git_status_porcelain']==''
assert receipt['complete'] is True and receipt['old_methods_recomputed'] is False and receipt['thresholds_retuned'] is False
assert receipt['plan_sha256']==sha(repo/'docs/plans/segment-vote-test-20261208/REGISTRATION.json')
assert all(sha(repo/name)==value for name,value in receipt['code_sha256'].items())
checks['source_hashes_verified']=len(receipt['code_sha256'])
logs=[json.loads(line) for line in (j/'logs/test-user-direct-v1.jsonl').read_text().splitlines()]
assert [x['event'] for x in logs]==['started','finished']
assert logs[0]['head']==receipt['head'] and logs[-1]['receipt_sha256']==sha(r/'receipt.json') and logs[-1]['files_manifest_sha256']==sha(r/'FILES_SHA256.json')
assert read(j/'FORMAL_WRAPPER.json')['exit_code']==0
checks['unique_log_events']=[x['event'] for x in logs]
ids={row['object_id']:row for row in plan['objects']['test']}
assert len(ids)==155 and sum(row['seen'] for row in ids.values())==55
input_count=0
for oid,row in ids.items():
 for name,value in row['files'].items():
  assert sha(objects/oid/name)==value==receipt['input_hashes'][oid][name]
  input_count+=1
checks['frozen_input_file_hashes_verified']=input_count
array_count=0; value_count=0; metric_max=0.; target_counts={}; decoded=set()
for protocol in ['text','click']:
 gtname='gt_mask_set.npy' if protocol=='text' else 'gt_mask_instance.npy'
 targetkey='set_targets' if protocol=='text' else 'instance_targets'
 for method in ['segvote','segvote_oracle']:
  folder=r/'predictions'/method/protocol
  assert {p.stem for p in folder.glob('*.npy')}==set(ids)
  actual_records={}
  for row in records[protocol][method]:
   key=(row['object_id'],str(row['target_id']))
   assert key not in actual_records
   actual_records[key]=row
  expected_keys=set()
  for oid,row in ids.items():
   base=objects/oid; meta=read(base/'meta.json'); side=read(folder/(oid+'.json'))
   targetsha=hashlib.sha256(json.dumps(meta[targetkey],sort_keys=True,separators=(',',':')).encode()).hexdigest()
   assert side=={'format_version':1,'object_id':oid,'protocol':protocol,'split':'test','shape':[len(meta[targetkey]),2048],
    'points_sha256':sha(base/'points.npy'),'target_order_sha256':targetsha,'prompt_version':'v2',
    'real_prompt_sha256':sha(base/f'raw_prompt_{protocol}_logit.npy'),
    'prompt_visibility_sha256':sha(base/('feat_vis.npy' if protocol=='text' else 'prompt_vis_click.npy')),
    'prediction_sha256':sha(folder/(oid+'.npy'))}
   a=np.load(folder/(oid+'.npy'),allow_pickle=False)
   assert a.dtype==np.float32 and a.shape==(len(meta[targetkey]),2048) and np.isfinite(a).all() and np.all((a>=0)&(a<=1))
   array_count+=1;value_count+=a.size
   gt=np.load(base/gtname,allow_pickle=False).astype(bool)
   assert gt.shape==a.shape
   selected=a>=receipt['settings']['thresholds'][method][protocol]
   for target,(pred,truth) in enumerate(zip(selected,gt)):
    key=(oid,str(target));expected_keys.add(key);stored=actual_records[key]
    assert stored['category']==row['category'] and stored['seen']==row['seen']
    tp=np.count_nonzero(pred&truth);fp=np.count_nonzero(pred&~truth);fn=np.count_nonzero(~pred&truth)
    recomputed={'iou':float(tp/(tp+fp+fn)) if tp+fp+fn else 1.,'precision':float(tp/(tp+fp)) if tp+fp else 0.,'recall':float(tp/(tp+fn)) if tp+fn else 0.}
    assert set(stored['metrics'])==set(recomputed)
    metric_max=max(metric_max,max(abs(stored['metrics'][k]-v) for k,v in recomputed.items()))
   decoded.add((oid,protocol))
  assert set(actual_records)==expected_keys
  target_counts[f'{protocol}/{method}']=len(actual_records)
assert array_count==620 and sum(target_counts.values())==3644 and metric_max==0
checks.update(probability_arrays=array_count,probability_values=value_count,probability_format='float32, finite, [0,1]',point_target_prompt_visibility_bindings=620,target_records=target_counts,metric_replay_max_abs_difference=metric_max)
refs=json.loads(gzip.decompress((repo/'docs/plans/segment-vote-test-20261208/frozen-references.json.gz').read_bytes()))
aggregate_max=0.;object_max=0.;category_max=0.;pair_max=0.
metrics=['iou','precision','recall']
for protocol in ['text','click']:
 for group,seen in [('seen',True),('unseen',False)]:
  for method in ['segvote','segvote_oracle','raw','smooth16','pointsam_mask','main']:
   runs={'deterministic':records[protocol][method]} if method.startswith('segvote') else refs['protocols'][protocol]['methods'][method]['runs']
   run_objects=[]
   for label,rows in runs.items():
    accum=defaultdict(list)
    for row in rows:
     if row['seen'] is seen: accum[row['object_id']].append([row['metrics'][k] for k in metrics])
    run_objects.append({oid:np.mean(v,axis=0) for oid,v in accum.items()})
   selected_ids=sorted(oid for oid,row in ids.items() if row['seen'] is seen)
   assert all(set(ro)==set(selected_ids) for ro in run_objects)
   obj={oid:np.mean([ro[oid] for ro in run_objects],axis=0) for oid in selected_ids}
   cats=sorted(set(ids[oid]['category'] for oid in selected_ids))
   categories={cat:np.mean([obj[oid] for oid in selected_ids if ids[oid]['category']==cat],axis=0) for cat in cats}
   mean=np.mean(list(categories.values()),axis=0)
   s=summary[protocol][group]['methods'][method]
   assert s['n_objects']==len(selected_ids)
   aggregate_max=max(aggregate_max,max(abs(s['mean'][k]-mean[i]) for i,k in enumerate(metrics)))
   for oid,vals in obj.items(): object_max=max(object_max,max(abs(s['objects'][oid]['metrics'][k]-vals[i]) for i,k in enumerate(metrics)))
   for cat,vals in categories.items(): category_max=max(category_max,max(abs(s['categories'][cat]['metrics'][k]-vals[i]) for i,k in enumerate(metrics)))
  for pair,p in summary[protocol][group]['paired'].items():
   left,right=pair.split('-');ls=summary[protocol][group]['methods'][left]['mean'];rs=summary[protocol][group]['methods'][right]['mean']
   pair_max=max(pair_max,max(abs(p['mean'][k]-(ls[k]-rs[k])) for k in metrics))
assert max(aggregate_max,object_max,category_max,pair_max)<1e-14
checks.update(mean_reaggregation_max_abs_difference=aggregate_max,per_object_mean_max_abs_difference=object_max,per_category_mean_max_abs_difference=category_max,paired_mean_identity_max_abs_difference=pair_max)
report={'status':'PASS','scope':'Independent saved-output audit only; no segmentation, new predictions, model forward, threshold selection, or new test execution. Saved probability masks were rescored against hash-bound frozen GT. Confidence intervals were not independently resampled.','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'checks':checks,'limitations':['Audit checks delivered files, receipt and logs, not a separate inspection of the AWS host.','NPY column and target order verified through registered original point-file and canonical target-list hashes; no reordering or geometric inference was performed.','Bootstrap intervals are retained from the AWS batch; audit checks paired mean identities but does not independently recompute bootstrap samples.']}
(out/'AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
(out/'README.md').write_text('# Independent saved-output audit\n\n**PASS.** Verified the downloaded AWS archive, all 1,244 output-file hashes, all eight source bindings, all 1,240 frozen input-file hashes, and the unique `started → finished` log.\n\nAll 620 prediction arrays are float32, finite and in [0,1], with the complete 155-object coverage in each method/protocol arm. All point, target-order, raw-prompt and visibility sidecar bindings match the original frozen inputs. The saved 3,644 target records exactly match independently rescored saved probabilities (IoU, precision, recall; maximum absolute difference 0). No segmentation, inference or new test was run.\n\nPer-object, per-category and category-macro means were independently reaggregated from saved records for both new baselines and all frozen comparison arms. Maximum differences are recorded in `AUDIT.json`; all are below 1e-14. Paired mean differences agree with the reported arm means. Bootstrap intervals were not independently resampled.\n\nThis audit verifies delivered evidence rather than separately inspecting the AWS host.\n')
print(json.dumps(report,indent=2))
