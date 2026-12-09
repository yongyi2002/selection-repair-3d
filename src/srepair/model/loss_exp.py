"""Predeclared loss-only development comparison on the residual architecture."""
import argparse,json,random,time,hashlib
from pathlib import Path
import numpy as np
import torch
from .networks import ResidualRepairNet
from .train import load
from .e1 import prepare,features
from .residual_exp import evaluation,NAMES


def loss_components(logits,target):
    bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,target)
    p=logits.sigmoid()
    dice=1-((2*(p*target).sum(1)+1)/(p.sum(1)+target.sum(1)+1)).mean()
    return bce,dice


def weighted_loss(logits,target,weight):
    bce,dice=loss_components(logits,target)
    return weight*bce+dice


def extra_metrics(model,data):
    groups={}
    with torch.no_grad():
        for s in data:
            x,y,oid,cat,idx,nn=s
            logits=model(features(s,'raw')[None]);p=logits.sigmoid()[0]
            bce,dice=loss_components(logits,y[None])
            values=[bce.item(),dice.item(),float((p>=.5).float().mean()),float(y.mean())]
            g=groups.setdefault(oid,{'category':cat,'values':[]});g['values'].append(values)
    objects={oid:{'category':v['category'],'values':np.mean(v['values'],axis=0).tolist()} for oid,v in groups.items()}
    cats=sorted({v['category'] for v in objects.values()})
    macro=np.mean([np.mean([v['values'] for v in objects.values() if v['category']==c],axis=0) for c in cats],axis=0)
    return {'names':['bce','dice_loss','predicted_fraction','target_fraction'],'category_macro':macro.tolist(),'objects':objects}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    base=Path('outputs/residual_repair_dev');cfg=json.loads((base/'config.json').read_text())
    cfg.update({'purpose':'E8 loss-only development comparison, residual architecture','arms':{'bce1_dice':1.,'bce025_dice':.25,'dice_only':0.},'seeds':[0,1,2],'steps':1500,'threshold':.5,'selection':'fixed final step; no threshold tuning','baseline':'cached residual BCE+Dice, re-evaluated','claim':'seen validation only, no test access'})
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    torch.set_num_threads(4);root=Path('outputs/scale_gpu/gpu_bulk500/objects')
    train=prepare(load(cfg['train_objects'],root,'train'));val=prepare(load(cfg['val_objects'],root,'val'))
    xs=[features(s,'raw') for s in train];by={}
    for i,s in enumerate(train):by.setdefault(s[2],[]).append(i)
    ids=sorted(by);results={};start=time.time()
    previous=json.loads((base/'results.json').read_text())
    for seed in cfg['seeds']:
        rng=random.Random(seed);schedule=[[rng.choice(by[rng.choice(ids)]) for _ in range(4)] for _ in range(1500)]
        for arm,weight in cfg['arms'].items():
            torch.manual_seed(seed);model=ResidualRepairNet(.01);trace=[]
            if weight==1:
                checkpoint=base/f'residual_zero_head_seed{seed}.pt'
                model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
            else:
                opt=torch.optim.Adam(model.parameters(),lr=.001)
                model.train()
                for step,indices in enumerate(schedule):
                    x=torch.stack([xs[i] for i in indices]);y=torch.stack([train[i][1] for i in indices])
                    opt.zero_grad();bce,dice=loss_components(model(x),y);loss=weight*bce+dice
                    if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
                    loss.backward();opt.step()
                    if (step+1)%300==0:trace.append({'step':step+1,'loss':loss.item(),'bce':bce.item(),'dice':dice.item()})
                checkpoint=out/f'{arm}_seed{seed}.pt'
                torch.save({'model':model.state_dict(),'arm':arm,'weight':weight,'seed':seed,'config':cfg},checkpoint)
            record={'train':evaluation(model,train),'val':evaluation(model,val),'train_extra':extra_metrics(model,train),'val_extra':extra_metrics(model,val),'trace':trace,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
            if weight==1:assert record['val']==previous[f'residual_zero_head_seed{seed}']['val']
            key=f'{arm}_seed{seed}';results[key]=record
            (out/(key+'.json')).write_text(json.dumps(record,indent=2))
            print(json.dumps({'run':key,'val':record['val']['category_macro'],'elapsed':time.time()-start}),flush=True)
    ids=sorted(results['bce1_dice_seed0']['val']['objects']);cats=[results['bce1_dice_seed0']['val']['objects'][oid]['category'] for oid in ids]
    groups=[np.where(np.array(cats)==c)[0] for c in sorted(set(cats))]
    rng=np.random.default_rng(444);draws=[[rng.choice(ix,len(ix),replace=True) for ix in groups] for _ in range(2000)]
    macro=lambda a:np.mean([a[ix].mean(axis=0) for ix in groups],axis=0)
    ci=lambda a:np.quantile([np.mean([a[ix].mean(axis=0) for ix in draw],axis=0) for draw in draws],[.025,.975],axis=0).T.tolist()
    means={};summary={}
    for arm in cfg['arms']:
        vals=np.array([[results[f'{arm}_seed{seed}']['val']['objects'][oid]['values'] for oid in ids] for seed in cfg['seeds']]);means[arm]=vals.mean(0)
        seed_scores=np.array([macro(v) for v in vals])
        summary[arm]={'mean':dict(zip(NAMES,macro(means[arm]).tolist())),'seed_std':dict(zip(NAMES,seed_scores.std(axis=0,ddof=1).tolist())),'seed_iou':seed_scores[:,0].tolist(),'object_ci':dict(zip(NAMES,ci(means[arm]))),'val_extra':np.mean([results[f'{arm}_seed{seed}']['val_extra']['category_macro'] for seed in cfg['seeds']],axis=0).tolist(),'train_iou':float(np.mean([results[f'{arm}_seed{seed}']['train']['category_macro']['iou'] for seed in cfg['seeds']]))}
    baseline=np.array([results['bce1_dice_seed0']['val']['objects'][oid]['baseline'][0] for oid in ids])
    summary['raw_prompt_iou']=float(macro(baseline))
    for arm in cfg['arms']:
        d=means[arm][:,0]-baseline
        summary[arm]['delta_vs_raw']={'mean':float(macro(d)),'paired_ci':ci(d)}
        d=means[arm]-means['bce1_dice']
        summary[arm]['delta_vs_bce1']={'mean':dict(zip(NAMES,macro(d).tolist())),'paired_ci':dict(zip(NAMES,ci(d)))}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',flush=True)

if __name__=='__main__':main()
