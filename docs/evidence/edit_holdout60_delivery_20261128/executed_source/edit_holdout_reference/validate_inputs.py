from pathlib import Path
import json,hashlib
import numpy as np
R=Path('/Users/seraaaaa/Documents/Codex/2026-11-21/ban');O=R/'outputs/edit_holdout_preprocess'
f=json.loads((R/'outputs/edit_holdout_dedup/frozen_holdout60.json').read_text()); targets=0;files=0
for item in f['objects']:
 p=O/'objects'/item['object_id'];meta=json.loads((p/'meta.json').read_text());assert meta['split']=='edit_holdout' and meta['seen'] is True
 proc=json.loads((p/'processing.json').read_text())
 for name,h in proc['files'].items():
  assert hashlib.sha256((p/name).read_bytes()).hexdigest()==h; files+=1
 arrays={q.stem:np.load(q,allow_pickle=False) for q in p.glob('*.npy')}
 assert all(np.isfinite(a).all() for a in arrays.values())
 x=arrays['points'];gt=arrays['gt_mask_instance'];k=len(gt);targets+=k
 assert x.shape==(2048,3) and x.dtype==np.float32 and np.ptp(x[:,1])>0
 assert gt.shape==(k,2048) and len(meta['instance_targets'])==k
 for n in ['gt_mask_instance','feat_vis','prompt_vis_click','visibility_by_view']:assert np.isin(arrays[n],[0,1]).all()
 assert arrays['dino_feat'].shape==(2048,384)
 vis=arrays['visibility_by_view'];assert vis.shape==(8,2048)
 np.testing.assert_array_equal(arrays['feat_vis'],vis.any(axis=0))
 assert (arrays['dino_feat'][arrays['feat_vis']==0]==0).all()
 for n in ['raw_prompt_click_logit','raw_prompt_click_vote','prompt_vis_click']:
  a=arrays[n]; assert a.shape==(k,2048) and (a>=0).all() and (a<=1).all()
 clicks=json.loads((p/'clicks.json').read_text())['instances'];assert len(clicks)==k
 for i,t in enumerate(meta['instance_targets']):
  c=[v for v in clicks if v['instance_id']==t['instance_id']];assert len(c)==1
  views=c[0]['per_view']; cc=[q for v in views for q in v['clicks']];assert len(cc)==2
  np.testing.assert_array_equal(arrays['prompt_vis_click'][i],vis[[v['view'] for v in views]].any(axis=0))
  for q in cc:
   assert 0<=q['point_index']<2048
   assert np.argmin(np.linalg.norm(x.astype(float)-q['xyz'],axis=1))==q['point_index']
 for folder in ['depth','face_ids']:
  for j in range(8):
   a=np.load(p/folder/f'view_{j:02d}.npy',allow_pickle=False);assert a.shape==(448,448) and np.isfinite(a).all()
result={'passed':True,'objects':60,'targets':targets,'verified_file_hashes':files,'checks':['shapes','finite values','ranges','click nearest-point indices','visibility union','feature visibility','render buffer shapes'],'scope':'Input validity only; no semantic quality or model metrics.'}
(O/'input_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
