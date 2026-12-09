"""Controlled real-text E1 development experiment; no test data access."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from .networks import RepairNet
from .train import load, loss_fn
from .representations import raw, binarize, rank_normalize, transform, random_monotone_augment

METHODS=['raw','binary','augment','rank']
TRANSFORMS=['identity','center_0.8','scale_0.8','power_0.5','power_2','temperature_0.5','temperature_2']


def prepare(samples):
    neighbors={}
    prepared=[]
    for x,y,oid,cat,idx in samples:
        if oid not in neighbors:
            neighbors[oid]=cKDTree(x[:,:3].numpy()).query(x[:,:3].numpy(),k=16)[1]
        prepared.append((x.numpy(),y,oid,cat,idx,neighbors[oid]))
    return prepared


def features(s,method,change='identity',rng=None):
    x,_,_,_,_,nn=s
    p=transform(x[:,3],change);vis=x[:,4]
    if method=='rank':p=rank_normalize(p,vis)
    elif method=='binary':p=binarize(p,vis,.5)
    elif method=='augment' and rng is not None:p=random_monotone_augment(p,vis,rng)
    else:p=raw(p,vis)
    result=x.copy()
    result[:,3]=p
    result[:,6]=p[nn].mean(1)
    return torch.from_numpy(result)


def metric(mask,target):
    tp=np.logical_and(mask,target).sum();union=np.logical_or(mask,target).sum()
    return [float(tp/union) if union else 1.,float(tp/mask.sum()) if mask.sum() else 0.,float(tp/target.sum()) if target.sum() else 0.]


def evaluate(model,data,method,change):
    groups={};flips=[];feature_diffs=[]
    model.eval()
    with torch.no_grad():
        for s in data:
            x,y,oid,cat,idx,nn=s
            xx=features(s,method,change)
            pred=model(xx[None]).sigmoid()[0].numpy()>=.5
            p=raw(transform(x[:,3],change),x[:,4])
            baseline=p>=.5
            flips.append(float(np.mean(baseline!=(x[:,3]>=.5))))
            feature_diffs.append(float((xx-features(s,method)).abs().max()))
            g=groups.setdefault(oid,{'category':cat,'model':[],'baseline':[],'flips':[]})
            g['model'].append(metric(pred,y.numpy().astype(bool)))
            g['baseline'].append(metric(baseline,y.numpy().astype(bool)))
            g['flips'].append(flips[-1])
    objects={oid:{'category':v['category'],'model':np.mean(v['model'],axis=0).tolist(),'baseline':np.mean(v['baseline'],axis=0).tolist(),'threshold_crossing':float(np.mean(v['flips']))} for oid,v in groups.items()}
    cats=sorted({v['category'] for v in objects.values()})
    categories={c:{k:np.mean([v[k] for v in objects.values() if v['category']==c],axis=0).tolist() for k in ['model','baseline']} for c in cats}
    return {'objects':objects,'categories':categories,'category_macro':{k:np.mean([v[k] for v in categories.values()],axis=0).tolist() for k in ['model','baseline']},'object_macro':{k:np.mean([v[k] for v in objects.values()],axis=0).tolist() for k in ['model','baseline']},'threshold_crossing_object_macro':float(np.mean([v['threshold_crossing'] for v in objects.values()])),'max_input_change':max(feature_diffs)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--smoke-config',type=Path,required=True);p.add_argument('--objects',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(args.smoke_config.read_text())
    cfg.update({'purpose':'E1 real-text seen-validation development only','steps':1500,'seeds':[0,1,2],'methods':METHODS,'transforms':TRANSFORMS,'binary_threshold':.5,'binary_threshold_selection':'fixed a priori, no tuning','bootstrap':'2000 stratified object resamples; seeds averaged, spread separate','augmentation':'global power/temperature/loguniform[.5,2] or affine slope[.5,1],offset[0,1-slope]','source_config_sha256':hashlib.sha256(args.smoke_config.read_bytes()).hexdigest()})
    (args.output/'config.json').write_text(json.dumps(cfg,indent=2))
    torch.set_num_threads(4)
    train=prepare(load(cfg['train_objects'],args.objects,'train'));val=prepare(load(cfg['val_objects'],args.objects,'val'))
    by_object={}
    for i,s in enumerate(train):by_object.setdefault(s[2],[]).append(i)
    ids=sorted(by_object);all_results={};start=time.time()
    for seed in cfg['seeds']:
        schedule_rng=random.Random(seed)
        schedule=[[schedule_rng.choice(by_object[schedule_rng.choice(ids)]) for _ in range(4)] for _ in range(cfg['steps'])]
        for method in METHODS:
            torch.manual_seed(seed);model=RepairNet();opt=torch.optim.Adam(model.parameters(),lr=.001)
            aug_rng=np.random.default_rng(seed+1000)
            cached=[features(s,method) for s in train] if method!='augment' else None
            trace=[];model.train()
            for step,indices in enumerate(schedule):
                xx=torch.stack([cached[i] if cached is not None else features(train[i],method,rng=aug_rng) for i in indices])
                y=torch.stack([train[i][1] for i in indices])
                opt.zero_grad();loss=loss_fn(model(xx),y)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                loss.backward();opt.step()
                if (step+1)%300==0:trace.append({'step':step+1,'loss':loss.item()})
            result={name:evaluate(model,val,method,name) for name in TRANSFORMS}
            key=f'{method}_seed{seed}';all_results[key]=result
            torch.save({'model':model.state_dict(),'method':method,'seed':seed,'config':cfg},args.output/(key+'.pt'))
            (args.output/(key+'.json')).write_text(json.dumps({'trace':trace,'evaluation':result},indent=2))
            print(json.dumps({'run':key,'val_category_iou':result['identity']['category_macro']['model'][0],'elapsed':time.time()-start}),flush=True)
    # Stratified object bootstrap; every object's targets and seed outputs stay together.
    ids=sorted(all_results['raw_seed0']['identity']['objects'])
    cats=[all_results['raw_seed0']['identity']['objects'][oid]['category'] for oid in ids]
    cat_indices=[np.where(np.array(cats)==c)[0] for c in sorted(set(cats))]
    rng=np.random.default_rng(444)
    draws=[[rng.choice(ix,len(ix),replace=True) for ix in cat_indices] for _ in range(2000)]
    summary={}
    for method in METHODS:
        summary[method]={}
        for change in TRANSFORMS:
            values=np.array([[all_results[f'{method}_seed{seed}'][change]['objects'][oid]['model'][0] for oid in ids] for seed in cfg['seeds']])
            base=np.array([all_results['raw_seed0'][change]['objects'][oid]['baseline'][0] for oid in ids])
            clean=np.array([[all_results[f'{method}_seed{seed}']['identity']['objects'][oid]['model'][0] for oid in ids] for seed in cfg['seeds']]).mean(0)
            avg=values.mean(0)
            macro=lambda a:float(np.mean([a[ix].mean() for ix in cat_indices]))
            ci=lambda a:np.quantile([np.mean([a[ix].mean() for ix in draw]) for draw in draws],[.025,.975]).tolist()
            scores=[macro(v) for v in values]
            summary[method][change]={'category_iou_mean':macro(avg),'seed_iou':scores,'seed_std':float(np.std(scores,ddof=1)),'object_bootstrap_ci':ci(avg),'delta_vs_raw_prompt':macro(avg-base),'paired_delta_ci':ci(avg-base),'delta_vs_identity':macro(avg-clean),'paired_transform_delta_ci':ci(avg-clean),'baseline_iou':macro(base),'max_input_change':all_results[f'{method}_seed0'][change]['max_input_change'],'threshold_crossing':all_results[f'{method}_seed0'][change]['threshold_crossing_object_macro']}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
