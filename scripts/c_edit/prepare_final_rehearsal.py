"""Build a full original-seen-val rehearsal manifest; never reads held-out data."""
import json,hashlib,sys
from pathlib import Path
from srepair.edit.c_final_evaluation import environment,ROWS_PER_TARGET
R=Path(__file__).resolve().parents[2]
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
old=R.parent/'selection-repair-c-editor-replay-20261128/outputs/c_editor_replay_20261128'
c=read(old/'replay_config.json');sp=R.parent/'selection-repair-c-edit-v4-20261127/outputs/c_lambda_selection_20261127/SELECTION_PLAN.json';s=read(sp)
cache=Path(c['soft_val']);meta=read(cache/'soft_meta.json');files={str(Path(oid)/rel):h for oid,items in meta['files'].items() for rel,h in items.items() if rel.endswith('.npz')}
cp=read(R/'docs/results/c-editor-seen-val-replay-20261128/evidence/package_audit/selected_checkpoints.json')['selected_checkpoints']
p={'schema':'c_final_edit_registration_v1','scope':'C1_C4_AND_REV4_SIX_CHECKPOINTS','methods':['C1','C2','C3','C4','A','B'],'repair_seeds':[0,1,2],'editing_seeds':[0,1,2],'drags':16,'repaired_thresholds':{'0':.4,'1':.3,'2':.2},'raw_threshold':.1,'C4_recompute':False,'training_tuning_selection':False,'rev5_included':False,'workers':6,'geometry_threads':1,'network_threads':2,'checkpoints':cp,'bootstrap':{'draws':5000,'seed':0,'generator':'PCG64','confidence':.95,'unit':'objects_within_category','quantile_method':'linear'},'valid_targets':459,'objects':55,'split':'val','population':{o['object_id']:{'category':o['category'],'targets':o['valid_targets']} for o in s['objects']},'objects_root':c['objects'],'reference_root':c['val_references'],'pca_path':str(Path(c['base_run'])/'pca.npz'),'feature_scale':10.693102285014964,'probability_dirs':{k:str(Path(v)/'val/identity') for k,v in c['repair_runs'].items()},'cache_root':str(cache),'cache_files':files,'accepted_seen_val_plan':{'path':str(sp),'sha256':sha(sp)},'confirmed':False,'A_confirmation':None,'C_confirmation':None,'A_separate_release':None,'environment':environment(),'execution_commit':None}
p['expected_rows']={m:n*459 for m,n in ROWS_PER_TARGET.items()}
out=R/'outputs/c_final_rehearsal_20261129'/sys.argv[1];p.update(output=str(out/'run'),batch_log=str(out/'batch.jsonl'),preflight=str(out/'preflight.json'))
source=list((R/'src/srepair/edit').glob('*.py'))+list((R/'src/srepair/model').glob('*.py'))+[R/'src/srepair/preprocess/dino_pca.py',R/'src/srepair/preprocess/e7_subsets.py',R/'src/srepair/__init__.py',R/'src/srepair/preprocess/__init__.py']
p['source_sha256']={str(x.relative_to(R)):sha(x) for x in source}
bindings=dict(s['file_bindings']);bindings.update({str(cache/k):v for k,v in files.items()});bindings[str(cache/'soft_meta.json')]=sha(cache/'soft_meta.json')
for oid in p['population']:
 for name in ('meta.json','points.npy','feat_vis.npy','dino_feat.npy','gt_mask_instance.npy','raw_prompt_click_logit.npy','prompt_vis_click.npy'):
  f=Path(c['objects'])/oid/name;bindings[str(f)]=sha(f)
for item in cp:bindings[item['path']]=item['sha256']
bindings[p['pca_path']]=sha(p['pca_path']);p['consumed_files_sha256']=bindings
out.mkdir(parents=True,exist_ok=False);(out/'PLAN.json').write_text(json.dumps(p,indent=2)+'\n')
print(json.dumps({'plan':str(out/'PLAN.json'),'objects':55,'valid_targets':459,'caches':len(files),'conditions':sum(p['expected_rows'].values())}))
