from pathlib import Path
import io,json,hashlib,time
import numpy as np
from srepair.demo.single_object import FrozenRepairModel,load_cached_object
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
BASE=ROOT.parent
DATA=BASE/'selection-repair-yunxiang-e6/data/v21_release/simulator_v21/objects'
RUNS={'text':BASE/'selection-repair-yunxiang-e6/data/b_e6_reference_20261125/E2/text/b_dino/seed0','click':BASE/'selection-repair-click8000-20261126/data/b_click8000_handoff_20261126/click8000/runs/main_dino/seed0'}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=[]
for protocol,run in RUNS.items():
 cp=run/'checkpoint.pt'; saved=run/'val/identity'
 cfg=json.loads((saved/'config.json').read_text())
 assert cfg['split']=='val' and cfg['protocol']==protocol
 candidates=[]
 for oid in sorted(cfg['objects']):
  meta=json.loads((DATA/oid/'meta.json').read_text())
  assert meta['split']=='val' and meta['seen'] is True and meta['object_id']==oid
  if meta['category']=='Chair':candidates.append(oid)
 oid=candidates[0]
 meta=json.loads((DATA/oid/'meta.json').read_text())
 assert meta['split']=='val' and meta['seen'] is True
 arrays,loaded_meta=load_cached_object(DATA,oid,protocol)
 assert loaded_meta==meta
 input_names=['meta.json','points.npy','feat_vis.npy',f'raw_prompt_{protocol}_logit.npy','dino_feat.npy']+(['prompt_vis_click.npy'] if protocol=='click' else [])
 before={name:sha(DATA/oid/name) for name in input_names}
 load_start=time.perf_counter();model=FrozenRepairModel(cp);load_seconds=time.perf_counter()-load_start
 assert model.config.seed==0 and model.protocol==protocol and model.config.dino=='pca64'
 assert (model.config.backbone,model.config.steps)==(('small',4000) if protocol=='text' else ('pointnet2',8000))
 batch=np.load(saved/(oid+'.npy'),allow_pickle=False)
 assert sha(saved/(oid+'.npy'))==cfg['objects'][oid]['sha256']
 target_key='set_targets' if protocol=='text' else 'instance_targets'
 assert cfg['objects'][oid]['targets']==meta[target_key]
 assert len(arrays['prompts'])==len(meta[target_key])
 attempts=[]
 for index in range(4):
  result=model.predict(**arrays,object_id=oid)
  assert result['threshold']==cfg['output_threshold']
  assert np.array_equal(result['probabilities'],batch)
  assert np.array_equal(result['masks'],batch>=cfg['output_threshold'])
  attempts.append({'warmup':index==0,'seconds':result['seconds']})
 probs=result['probabilities'];probfile=OUT/(protocol+'_seed0_'+oid+'.npy')
 np.save(probfile,probs,allow_pickle=False)
 assert sha(probfile)==sha(saved/(oid+'.npy'))
 assert before=={name:sha(DATA/oid/name) for name in input_names}
 rows.append({'protocol':protocol,'object_id':oid,'category':meta['category'],'split':'val','seen':True,'seed':0,'n_targets':len(probs),'point_count':probs.shape[1],'model':model.describe(),'checkpoint_path':str(cp),'checkpoint_sha256':sha(cp),'pca_sha256':sha(run/'pca.npz'),'pca_audit_sha256':sha(run/'pca.json'),'feature_scale':model.pca[2],'input_sha256':before,'original_batch_prediction':str(saved/(oid+'.npy')),'original_prediction_sha256':sha(saved/(oid+'.npy')),'wrapper_prediction_sha256':sha(probfile),'bitwise_equal':True,'serialized_npy_byte_equal':True,'max_abs_probability_error':0.0,'hard_masks_equal':True,'load_seconds':load_seconds,'attempts':attempts,'steady_cached_input_median_seconds':{k:float(np.median([r['seconds'][k] for r in attempts[1:]])) for k in ('prepare','model')}})
source={name:sha(ROOT/name) for name in ['src/srepair/demo/single_object.py','src/srepair/demo/README.md','tests/test_single_object.py','src/srepair/model/data.py','src/srepair/model/experiment.py','src/srepair/model/predict.py','src/srepair/model/configuration.py']}
report={'schema':'c_single_object_wrapper_review_v1','complete':True,'validation_only':True,'production_test_arrays_read':False,'ground_truth_arrays_read':False,'full_split_inference_performed':False,'scientific_training_performed':False,'protocols_verified':['text','click'],'models_verified':2,'objects_per_protocol':1,'fixed_training_seed':0,'source_sha256':source,'comparisons':rows,'limits':['One actual held-out validation chair per protocol, all its original target rows together; not a full55-object wrapper replay.','Times are cached-input CPU checks on this host, include feature assembly and forward transfer, exclude model load unless load_seconds field, and exclude rendering/2Dseg/DINOextraction/projection-to3D.','Three steady repeats follow one warmup; no end-to-end realtime claim.','Direct-array API requires caller-provided dataset-normalized coordinates and complete features; does not build prompts or features from new rendered objects.','Single target passed alone can change batch shape and rounding; wrapper documents all-target batching for bitwise equivalence.']}
(OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'complete':True,'comparisons':[{k:r[k] for k in ('protocol','object_id','n_targets','bitwise_equal','serialized_npy_byte_equal','steady_cached_input_median_seconds')} for r in rows]},indent=2))
