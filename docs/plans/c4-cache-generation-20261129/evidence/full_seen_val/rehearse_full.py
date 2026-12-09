from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,hashlib,os,time
import numpy as np
from srepair.edit.c_fixed_cache import worker
R=Path.cwd();O=Path(os.environ['C4_REHEARSAL_DIR']).resolve();OLD=R.parent/'selection-repair-c-editor-replay-20261128/outputs/c_editor_replay_20261128'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 O.mkdir(parents=True,exist_ok=False)
 cfg=json.loads((OLD/'replay_config.json').read_text());meta=json.loads((Path(cfg['soft_val'])/'soft_meta.json').read_text());ids=sorted(meta['objects']);assert len(ids)==55
 p={'objects_root':cfg['objects'],'reference_root':cfg['val_references'],'probability_root':str(O/'val_probabilities'),'output':str(O/'seen_val_cache')};jobs=[];V=0
 for oid in ids:
  m=json.loads((Path(cfg['objects'])/oid/'meta.json').read_text());audit=json.loads((Path(cfg['val_references'])/'objects'/oid/'audit.json').read_text());targets=[x['target_index'] for x in audit['targets'] if x['valid']];V+=len(targets)
  for seed in (0,1,2):
   src=Path(cfg['repair_runs'][str(seed)])/'val/identity'/f'{oid}.npy';dst=O/'val_probabilities'/f'seed{seed}'/src.name;dst.parent.mkdir(parents=True,exist_ok=True);os.link(src,dst)
  jobs.append({'object_id':oid,'targets':targets,'target_count':len(m['instance_targets']),'plan':p})
 assert V==459
 reg={'fixed_seen_val_ids':ids,'valid_targets':V,'seeds':[0,1,2],'drags':16,'expected_files':1377,'admission_criterion':'all 1377 NPZ files must have identical SHA-256 and identical whole-file bytes to C accepted reconstructed cache; no numeric tolerance substitution','source_sha256':sha(R/'src/srepair/edit/c_fixed_cache.py'),'coordinate_tolerance_drag_units':1e-5,'scope':'original seen-val only, no held-out compute; teacher positions not used','workers':6,'threads':1}
 (O/'REHEARSAL_REGISTRATION.json').write_text(json.dumps(reg,indent=2)+'\n')
 start=time.monotonic()
 with ProcessPoolExecutor(max_workers=6) as pool:completed=list(pool.map(worker,jobs))
 rows=[]
 for oid,files in completed:
  for name,h in files.items():
   new=Path(p['output'])/name;ref=Path(cfg['soft_val'])/name;target=int(Path(name).stem.split('_')[1])
   with np.load(Path(cfg['val_references'])/'objects'/oid/f'target_{target:04d}.npz',allow_pickle=False) as z:lengths=np.linalg.norm(z['drags'],axis=1)
   with np.load(new,allow_pickle=False) as a,np.load(ref,allow_pickle=False) as b:
    x,y=a['positions'],b['positions'];assert x.dtype==y.dtype==np.float64 and x.shape==y.shape==(16,2048,3)
    diff=np.linalg.norm(x-y,axis=-1)/lengths[:,None];assert diff.max()<=1e-5
   assert new.read_bytes()==ref.read_bytes(),('whole-file byte mismatch',name)
   rows.append({'file':name,'maximum_drag_normalized_L2':float(diff.max()),'new_sha256':h,'old_sha256':sha(ref),'file_bytes_equal':h==sha(ref)})
 assert len(rows)==1377 and all(r['file_bytes_equal'] for r in rows)
 result={'scope':'seen-val only','complete':True,'objects':55,'valid_targets':V,'files':len(rows),'drags':16*len(rows),'maximum_drag_normalized_L2':max(x['maximum_drag_normalized_L2'] for x in rows),'identical_cache_files':sum(x['file_bytes_equal'] for x in rows),'all_files_compared_byte_for_byte':True,'teacher_positions_used_for_generation':False,'reference':'C previously rebuilt and accepted seen-val C4 cache, not original AWS bodies','lambda':[100,1],'iterations':20,'scoring':False,'elapsed_seconds':time.monotonic()-start,'per_file':rows}
 (O/'REHEARSAL_RESULT.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='per_file'},indent=2))
if __name__=='__main__':main()
