from pathlib import Path
import json,hashlib
import numpy as np
R=Path.cwd();B=Path(__file__).resolve().parent;OLD=R.parent/'selection-repair-c-editor-replay-20261128/outputs/c_editor_replay_20261128'
log=[json.loads(s) for s in (B/'networks.log').read_text().splitlines() if s.startswith('{')];n=log[-1]['completed_objects']
plan=json.loads((R.parent/'selection-repair-c-edit-v4-20261127/outputs/c_lambda_selection_20261127/SELECTION_PLAN.json').read_text());ids=sorted(o['object_id'] for o in plan['objects'])[:n]
refroot=Path(json.loads((OLD/'replay_config.json').read_text())['val_references'])
cache=B/'PREFIX_COORDINATES.json';prior=json.loads(cache.read_text()) if cache.exists() else [];done={(x['checkpoint'],x['object_id']) for x in prior}
for key in [f'{net}_seed{s}' for net in ('A','B') for s in range(3)]:
 for oid in ids:
  if (key,oid) in done:continue
  new=B/'networks/coordinates'/key/(oid+'.npz');before=OLD/('replay_'+key[0])/'coordinates'/key/(oid+'.npz')
  stats={}
  with np.load(new,allow_pickle=False) as a,np.load(before,allow_pickle=False) as b:
   assert np.array_equal(a['target_ids'],b['target_ids']) and np.array_equal(a['repair_seeds'],b['repair_seeds'])
   lengths=[]
   for target in a['target_ids']:
    with np.load(refroot/'objects'/oid/f'target_{target:04d}.npz') as z:lengths.append(np.linalg.norm(z['drags'],axis=1))
   lengths=np.asarray(lengths)
   for name in ('raw_positions','clamped_positions'):
    x,y=a[name],b[name];assert x.dtype==y.dtype==np.float64 and x.shape==y.shape
    diff=np.linalg.norm(x-y,axis=-1)/lengths[:,:,None];assert diff.max()<=1e-5
    stats[name]={'max_drag_normalized_L2':float(diff.max()),'RMS_drag_normalized_L2':float(np.sqrt(np.mean(diff**2)))}
  prior.append(dict(checkpoint=key,object_id=oid,**stats,new_sha256=hashlib.sha256(new.read_bytes()).hexdigest()))
cache.write_text(json.dumps(prior,indent=2)+'\n')
print(json.dumps({'completed_objects_checked':n,'coordinate_file_pairs_checked':len(prior),'max_drag_normalized_L2':max(r[k]['max_drag_normalized_L2'] for r in prior for k in ('raw_positions','clamped_positions')),'not_full_completion':n<55}))
