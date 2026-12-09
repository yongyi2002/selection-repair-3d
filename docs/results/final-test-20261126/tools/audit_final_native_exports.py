"""Independent export-only audit. Never opens original test arrays/GT/RGB.

Only exported prediction headers/checksums, target metric JSON, frozen source,
original model artifacts, dataset metadata inventories and execution logs are read.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, subprocess, collections, math, ast, time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
NATIVE=ROOT/'outputs/final_freeze_20261126/test/native'
OUT=ROOT/'outputs/c_final_execution_20261126/independent_native_test_review.json'
METRICS=('iou','precision','recall')
TAG='freeze-2026-11-28'
COMMIT='07b031e83a675adf337401a0747d82f27971b0bd'
TOL=1e-12
START=time.monotonic()

def require(ok, why):
 if not ok:raise ValueError(why)
def read(p):
 require(Path(p).suffix in ('.json','.jsonl'),'Only declared JSON documents may be loaded')
 return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def git(*a):return subprocess.check_output(['git','-C',str(ROOT),*a],text=True).strip()
def equal(a,b,label):
 require(abs(float(a)-float(b))<=TOL, f'{label}: {a} != {b}')
 errors.append(abs(float(a)-float(b)))

summary=read(NATIVE/'SUMMARY.json'); config=read(ROOT/'configs/final_test/execution.json')
registry=read(ROOT/config['registry']['path']); mapping=read(ROOT/config['local_mapping']['path'])
require(summary['complete'] and summary['mode']=='test' and summary['synthetic_test'] is False,'Not a completed real test export')
require(git('rev-parse',TAG+'^{commit}')==COMMIT==summary['execution_commit'],'Wrong execution commit/tag')
require(summary['execution_tag']==TAG and summary['execution_config_sha256']==sha(ROOT/'configs/final_test/execution.json'),'Wrong execution config')
require(summary['checkpoint_count']==57 and summary['condition_cells']==249 and len(summary['runs'])==57,'Wrong declared model inventory')
require(config['runtime_registration_complete'] and len(config['source_sha256'])==81,'Incomplete frozen runtime coverage')
for relative,h in config['source_sha256'].items():require(sha(ROOT/relative)==h,'Runtime source changed: '+relative)
require(sha(ROOT/config['registry']['path'])==summary['registry_sha256']==config['registry']['sha256'],'Registry changed')
require(sha(ROOT/config['local_mapping']['path'])==summary['mapping_sha256']==config['local_mapping']['sha256'],'Mapping changed')
manifest=read(config['dataset']['manifest_path']);inventory=read(config['dataset']['verified_hashes_path'])['objects']
require(sha(config['dataset']['manifest_path'])==summary['effective_manifest']['sha256']==config['dataset']['manifest_sha256'],'Manifest changed')
objects={r['object_id']:r for r in manifest['objects'] if r['split']=='test'}
require(len(objects)==155 and sum(r['seen'] for r in objects.values())==55,'Wrong seen/unseen population')
require({r['object_id']:r for r in summary['object_rows']}==objects,'Native object list differs from exact manifest')
reg={(r['arm'],r['seed']):r for r in registry};mapped={(r['arm'],r['seed']):r for r in mapping}
require(len(reg)==len(mapped)==57 and set(reg)==set(mapped),'Duplicate/missing original checkpoints')
require(sum(len(r['transforms']) for r in registry)==249,'Condition count differs')
log_path=Path(summary['source_log']['path']);log_bytes=log_path.read_bytes();complete_lines=[v for v in log_bytes.splitlines(keepends=True) if v.endswith(b'\n')]
logs=[json.loads(v) for v in complete_lines];prefix=hashlib.sha256();prefix_match=None
for i,line in enumerate(complete_lines,1):
 prefix.update(line)
 if prefix.hexdigest()==summary['source_log']['sha256_at_completion']:prefix_match=i
require(prefix_match is not None,'Native completion log checksum is not a complete-line append-only prefix')
log_ids=collections.Counter(digest(r) for r in logs);errors=[];exports={};conditions=0;npy_count=0;npy_bytes=0;all_file_count=0;input_sha_entries=0;native_log_ids=set();target_json_rows=0;model_files={}
method_matrices=collections.defaultdict(dict);target_counts={}
for pos,run in enumerate(summary['runs'],1):
 key=(run['arm'],run['seed']);row=reg[key];m=mapped[key];protocol=row['protocol']
 require(all(run[k]==v for k,v in row.items()),'Run differs from exact original registry')
 cp=Path(run['checkpoint']);require(cp==Path(run['original_checkpoint'])==Path(m['local_original_checkpoint']),'Original checkpoint path substituted')
 require(run['checkpoint_sha256']==run['original_checkpoint_sha256']==row['checkpoint_sha256']==sha(cp),'Original checkpoint SHA differs')
 state=torch.load(cp,map_location='cpu',weights_only=True)
 require(state['output_threshold']==row['output_threshold'] and state['manifest_sha256']==row['manifest_sha256'] and state['config']['seed']==row['seed'] and state['config']['protocol']==protocol and state['config']['transforms']==row['transforms'],'Checkpoint metadata differs')
 require(state['steps_completed']==state['config']['steps']==row['updates_trained'],'Wrong checkpoint training budget')
 for name,h in m['source_metadata_sha256'].items():
  p=cp.with_name(name);require(sha(p)==h,'Original model metadata/PCA changed');model_files[str(p)]=h
 folder=Path(run['native_output_root']);require(folder.is_relative_to(NATIVE/'predictions'),'Export root escaped batch')
 receipt=read(NATIVE/'runs'/f"{run['run_id']}.json")
 require(receipt['complete'] and receipt['run']==run and receipt['binding']['execution_commit']==COMMIT and receipt['binding']['mode']=='test','Run receipt mismatch')
 expected_names=set(receipt['output_sha256']);actual_names={str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()}
 require(actual_names==expected_names,'Extra/missing exported artifacts')
 for name,h in receipt['output_sha256'].items():
  p=folder/name;require(p.resolve().is_relative_to(folder) and not p.is_symlink() and sha(p)==h,'Exported file checksum differs: '+str(p));all_file_count+=1
 audit=read(folder/'audit.json');entry=audit['test_log_entry']
 require(audit['split']=='test' and audit['checkpoint_sha256']==row['checkpoint_sha256'] and audit['threshold_refitted'] is False and audit['pca_refitted'] is False,'Native audit/checkpoint/refit mismatch')
 require(entry['commit']==COMMIT and entry['config_sha256']==digest(entry['config']) and log_ids[digest(entry)]==1,'Unbound/duplicate native intent log')
 extra=entry['extra'];require(extra['execution_tag']==TAG and extra['execution_commit']==COMMIT and extra['execution_config_sha256']==summary['execution_config_sha256'] and extra['no_retuning'] is True and extra['synthetic_test'] is False and extra['manifest_binding_modified_for_synthetic_rehearsal'] is False and extra['registry_arm']==row['arm'] and extra['original_checkpoint_sha256']==row['checkpoint_sha256'],'Wrong native intent provenance')
 native_log_ids.add(digest(entry));require(digest(entry) in {digest(r) for r in logs[:prefix_match]},'Native intent lies after completion prefix')
 for name,h in audit['files_sha256'].items():
  if name=='../status.json':continue
  oid,base=name.split('/');require(oid in objects and inventory[oid][base]==h,'Native input audit differs from frozen inventory');input_sha_entries+=1
 results=read(folder/'results.json');require(set(results)==set(row['transforms']),'Missing or added evaluation condition')
 for condition in row['transforms']:
  conditions+=1;c=folder/'test'/condition;export=read(c/'config.json');metrics=read(c/'metrics.json')
  require(export['split']=='test' and export['protocol']==protocol and export['transform']==condition and export['checkpoint_sha256']==row['checkpoint_sha256'] and export['output_threshold']==row['output_threshold'] and export['point_order']=='points.npy','Wrong native export identity')
  require(set(export['objects'])==set(objects),'Native condition drops/adds objects')
  require(export['evaluation_source']=='real','Evaluation prompt source changed')
  per_object=collections.defaultdict(list);seen_targets=set()
  for metric in metrics['targets']:
   oid=metric['object_id'];idx=metric['target_index'];require(oid in objects and metric['category']==objects[oid]['category'] and metric['seen'] is objects[oid]['seen'],'Metric object/category/group drift')
   require((oid,idx) not in seen_targets,'Duplicate target metric');seen_targets.add((oid,idx))
   values=np.array([metric[k] for k in METRICS],dtype=float);require(np.isfinite(values).all() and ((values>=0)&(values<=1)).all(),'Invalid metric value')
   per_object[oid].append((idx,values));target_json_rows+=1
  mat=[]
  for oid in sorted(objects):
   obj=export['objects'][oid];require(obj['category']==objects[oid]['category'] and obj['seen'] is objects[oid]['seen'] and obj['shape']==[len(obj['targets']),2048],'Export target/population shape differs')
   canonical=exports.setdefault((protocol,oid),obj);require({k:canonical[k] for k in ('category','seen','targets','shape')}=={k:obj[k] for k in ('category','seen','targets','shape')},'Target order changes across runs')
   path=c/(oid+'.npy');require(receipt['output_sha256'][str(path.relative_to(folder))]==obj['sha256'],'Prediction hash differs from export sidecar')
   with path.open('rb') as f:
    version=np.lib.format.read_magic(f)
    if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
    elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(f)
    else:raise ValueError('Unexpected NPY header version')
    require(list(shape)==obj['shape'] and dtype==np.dtype('float32') and not fortran and f.tell()+int(np.prod(shape))*dtype.itemsize==path.stat().st_size,'Invalid prediction NPY header')
   npy_count+=1;npy_bytes+=path.stat().st_size
   records=per_object[oid];require(sorted(i for i,_ in records)==list(range(shape[0])),'Target metric coverage differs')
   avg=np.mean([v for _,v in records],axis=0);mat.append(avg);target_counts[(protocol,oid)]=len(records)
  mat=np.array(mat);method_matrices[(protocol,condition)][(row['arm'],str(row['seed']))]=mat
  for group,filter_seen in [('all',None),('seen',True),('unseen',False)]:
   ids=[oid for oid in sorted(objects) if filter_seen is None or objects[oid]['seen'] is filter_seen];saved=metrics[group]
   require(saved['n_objects']==len(ids) and saved['n_targets']==sum(target_counts[(protocol,o)] for o in ids),'Saved population count differs')
   category_means=[]
   for cat in sorted({objects[o]['category'] for o in ids}):
    vals=np.array([mat[sorted(objects).index(o)] for o in ids if objects[o]['category']==cat]);avg=vals.mean(0);category_means.append(avg)
    for j,k in enumerate(METRICS):equal(avg[j],saved['categories'][cat][k],'category metric')
   for j,k in enumerate(METRICS):equal(np.mean(category_means,axis=0)[j],saved['category_macro'][k],'category macro')
   require(results[condition][group]==saved,'Top-level saved result differs')
 if pos%6==0:print(json.dumps({'checked_runs':pos,'npy_checksums_and_headers':npy_count}),flush=True)
require(conditions==249 and npy_count==38595 and len(native_log_ids)==57,'Completed output inventory differs')
# Independent stratified bootstrap: precompute object-resampling weights once,
# maintaining the frozen draw/category RNG order, then apply to each metric matrix.
ids=sorted(objects);weights={};groups={};mean_checks=0;ci_checks=0;paired_checks=0;object_mean_checks=0
for group,seen in [('seen',True),('unseen',False)]:
 indices=[i for i,o in enumerate(ids) if objects[o]['seen'] is seen];local_ids=[ids[i] for i in indices]
 cats=sorted({objects[o]['category'] for o in local_ids});bycat=[np.array([i for i,o in enumerate(local_ids) if objects[o]['category']==cat]) for cat in cats]
 rng=np.random.default_rng(20261125);w=np.zeros((5000,len(local_ids)))
 for draw in range(5000):
  for ix in bycat:
   sampled=rng.choice(ix,len(ix),replace=True);w[draw]+=np.bincount(sampled,minlength=len(local_ids))/(len(ix)*len(bycat))
 weights[group]=w;groups[group]=(indices,local_ids,cats,bycat)
for (protocol,condition),runs in method_matrices.items():
 for group in ('seen','unseen'):
  indices,local_ids,cats,bycat=groups[group];table=summary['statistics']['tables'][protocol][condition][group];avgs={}
  arms=sorted({a for a,s in runs});require(set(table['methods'])==set(arms),'Statistics drops/adds method')
  for arm in arms:
   seeds=sorted(s for a,s in runs if a==arm);require(seeds==['0','1','2'],'Missing native training seed')
   tensors=np.array([runs[(arm,s)][indices] for s in seeds]);avg=tensors.mean(0);avgs[arm]=avg;stored=table['methods'][arm]
   require(stored['n_objects']==len(indices) and stored['n_seeds']==3 and stored['n_targets']==sum(target_counts[(protocol,o)] for o in local_ids),'Statistics population differs')
   macro=np.mean([avg[ix].mean(0) for ix in bycat],axis=0);ci=np.quantile(weights[group]@avg,[.025,.975],axis=0)
   seed_macro=np.array([np.mean([values[ix].mean(0) for ix in bycat],axis=0) for values in tensors])
   for j,k in enumerate(METRICS):
    equal(macro[j],stored['mean'][k],'independent seed-then-object macro');mean_checks+=1
    for end in (0,1):equal(ci[end,j],stored['ci'][k][end],'independent object-bootstrap CI');ci_checks+=1
    equal(seed_macro[:,j].std(ddof=1),stored['seed_std'][k],'seed spread')
   for i,oid in enumerate(local_ids):
    require(stored['objects'][oid]['category']==objects[oid]['category'],'Object statistics category differs')
    for j,k in enumerate(METRICS):equal(avg[i,j],stored['objects'][oid]['metrics'][k],'independent object seed average');object_mean_checks+=1
  for pair in table['paired_same_condition']:
   delta=avgs[pair['method']]-avgs[pair['baseline']];macro=np.mean([delta[ix].mean(0) for ix in bycat],axis=0);ci=np.quantile(weights[group]@delta,[.025,.975],axis=0)
   for j,k in enumerate(METRICS):
    equal(macro[j],pair['mean'][k],'paired mean');paired_checks+=1
    for end in (0,1):equal(ci[end,j],pair['paired_ci'][k][end],'paired object-bootstrap CI');paired_checks+=1
report={'schema':'independent_final_native_test_review_v1','created_utc':datetime.now(timezone.utc).isoformat(),'complete':True,'audit_only':True,'model_inference_repeated':False,'new_training':False,'original_test_geometry_or_gt_or_rgb_read':False,'export_probability_values_loaded':False,'export_probability_headers_and_sha_read':True,'execution_tag':TAG,'execution_commit':COMMIT,'annotated_tag_object_sha':git('rev-parse',TAG),'runtime_source_files_verified':len(config['source_sha256']),'checkpoint_count':57,'condition_cells':conditions,'objects':155,'seen_objects':55,'unseen_objects':100,'export_prediction_npy_files':npy_count,'export_prediction_npy_bytes':npy_bytes,'all_native_output_files_checksums':all_file_count,'original_model_and_metadata_files_rehashed':len(model_files),'native_input_inventory_hash_entries_checked':input_sha_entries,'native_intent_logs_verified':57,'native_completion_log_prefix_lines':prefix_match,'complete_log_lines_at_audit_snapshot':len(complete_lines),'native_completion_log_prefix_sha256':summary['source_log']['sha256_at_completion'],'append_only_later_log_entries_allowed':True,'per_target_metric_json_rows_checked':target_json_rows,'independent_macro_mean_checks':mean_checks,'independent_ci_endpoint_checks':ci_checks,'independent_object_mean_checks':object_mean_checks,'independent_paired_mean_ci_checks':paired_checks,'max_absolute_numeric_error':max(errors,default=0.0),'bootstrap_resamples':5000,'bootstrap_seed':20261125,'aggregation':'targets per object, three-seed mean per object, object mean within category, equal-category macro; stratified object bootstrap, no seed bootstrap','source_sha256':{'native_summary':sha(NATIVE/'SUMMARY.json'),'execution_config':sha(ROOT/'configs/final_test/execution.json'),'registry':sha(ROOT/config['registry']['path']),'mapping':sha(ROOT/config['local_mapping']['path']),'auditor':sha(Path(__file__))},'original_weights_and_registered_thresholds_preserved':True,'probability_shape_dtype_and_coverage_verified':True,'elapsed_seconds':time.monotonic()-START,'limitations':['This audits completed exports and saved per-target metric aggregation; it does not independently rescore original test GT or inspect probability values.','The test-run log is append-only and downstream may append during this audit; completion SHA is checked as a whole-line prefix.','Intervals condition on the frozen model/seed/category choices and are not simultaneous multiple-comparison bands.']}
OUT.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({'complete':True,'npy_files':npy_count,'max_numeric_error':report['max_absolute_numeric_error'],'seconds':report['elapsed_seconds']}),flush=True)
