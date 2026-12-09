from pathlib import Path
import sys,json,dataclasses,argparse
import numpy as np
import torch
p=argparse.ArgumentParser(description='A-side train-only integration check of B commit 79dfa29')
for name in ('repo','data','pca-dir','output'):p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();repo=a.repo.resolve();sys.path.insert(0,str(repo/'src'))
from srepair.model.configuration import ExperimentConfig
from srepair.model.data import read_manifest,training_rows,prepare_pca,ObjectStore
from srepair.model.experiment import build_model,objective
from srepair.preprocess.dino_pca import project
from srepair.preprocess.e7_subsets import file_sha256,train_ids_sha256
O=a.output.resolve();O.mkdir(parents=True,exist_ok=False);root=a.data.resolve();rows=read_manifest(root/'bulk500.json');torch.set_num_threads(4);results={};cfg0=None
for key in ('p025','p050','p100'):
 out=O/key;out.mkdir(exist_ok=False)
 cfg=ExperimentConfig(manifest=str(root/'bulk500.json'),objects=str(root/'objects'),output=str(out),train_ids={'file':str(repo/'data/splits/e7_subsets.json'),'key':key},pca=str(a.pca_dir.resolve()/f'pca_{key}.npz'),dino='pca64',source='mixed',steps=1,batch_size=2,output_thresholds=[.5])
 chosen=training_rows(cfg,rows);pca,audit=prepare_pca(cfg,chosen,out)
 assert file_sha256(out/'pca.npz')==file_sha256(cfg.pca)
 vals=[]
 for row in chosen:
  f=root/'objects'/row['object_id'];v=np.load(f/'feat_vis.npy').astype(bool);x=np.load(f/'dino_feat.npy');vals.append(project(x,v,*pca[:2])[v,0].astype('float64'))
 direct=float(np.concatenate(vals).std(ddof=0));assert np.isclose(direct,pca[2],rtol=1e-12,atol=1e-12)
 cases=[]
 for protocol in ('text','click'):
  for dino in ('none','pca64'):
   case=dataclasses.replace(cfg,protocol=protocol,dino=dino,pca=cfg.pca if dino!='none' else None)
   store=ObjectStore(case,chosen,'train',pca if dino!='none' else None)
   oid=store.ids[0];obj=store.object(oid);samples=[]
   for source in ('real','sim'):
    x,_=store.features(oid,0,source);assert x.shape==(2048,73 if dino!='none' else 9);assert np.isfinite(x).all()
    if dino!='none':assert not x[~obj['feat_vis'],9:].any()
    samples.append(x)
   torch.manual_seed(0);model=build_model(case);optimizer=torch.optim.Adam(model.parameters(),lr=.001)
   before=[p.detach().clone() for p in model.parameters()];batch=torch.from_numpy(np.stack(samples));y=torch.from_numpy(np.stack([obj['targets'][0]]*2))
   loss=objective(model(batch),y,case);assert torch.isfinite(loss);loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters());optimizer.step();assert any(not torch.equal(a,b) for a,b in zip(before,model.parameters()))
   cases.append({'protocol':protocol,'dino':dino,'input_shape':list(batch.shape),'finite_loss_and_gradients':True,'parameters_updated':True,'simulator':store.simulator})
 results[key]={'objects':len(chosen),'train_ids_sha256':train_ids_sha256([r['object_id'] for r in chosen]),'feature_scale':pca[2],'direct_numpy_std':direct,'visible_points':audit['feature_scale_visible_train_points'],'pca_copied_exactly':True,'cases':cases}
 if key=='p025':cfg0=cfg;chosen0=chosen
neg={}
wrong=dataclasses.replace(cfg0,pca=str(a.pca_dir.resolve()/'pca_p100.npz'))
try:prepare_pca(wrong,chosen0,O)
except ValueError as e:neg['wrong_pca_subset']=str(e)
else:raise AssertionError('Wrong PCA accepted')
s=json.loads((repo/'data/splits/e7_subsets.json').read_text());val_id=next(r['object_id'] for r in rows if r['split']=='val');s['subsets']['p025']=sorted([val_id]+s['subsets']['p025'][1:]);s['train_ids_sha256']['p025']=train_ids_sha256(s['subsets']['p025']);f=O/'invalid_subset_for_negative_test.json';f.write_text(json.dumps(s))
try:training_rows(dataclasses.replace(cfg0,train_ids={'file':str(f),'key':'p025'}),rows)
except ValueError as e:neg['nontrain_id']=str(e)
else:raise AssertionError('Val ID accepted')
full=training_rows(dataclasses.replace(cfg0,train_ids=None),rows);assert train_ids_sha256([r['object_id'] for r in full])==results['p100']['train_ids_sha256']
(O/'RESULTS.json').write_text(json.dumps({'B_commit':'79dfa29','entry':'python -m srepair.model.train --config CONFIG','subsets':results,'negative_checks':neg,'default_train_matches_p100':True,'optimizer_updates_total':12,'formal_training':False,'val_or_test_arrays_read':False,'CLI_training_run':False},indent=2)+'\n')
print(json.dumps({k:v['feature_scale'] for k,v in results.items()}))
