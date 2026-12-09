"""E8 development residual diagnostic, independent of frozen E1 outputs."""
import argparse,json,random,time,hashlib
from pathlib import Path
import numpy as np
import torch
from .networks import RepairNet,ResidualRepairNet
from .train import load,loss_fn
from .e1 import prepare,features,metric

NAMES=['iou','precision','recall','harm_all','repair_all','net_corrected','harm_given_correct','repair_given_wrong']

def evaluation(model,data):
    groups={};model.eval()
    with torch.no_grad():
        for s in data:
            x,y,oid,cat,idx,nn=s
            pred=model(features(s,'raw')[None]).sigmoid()[0].numpy()>=.5
            target=y.numpy().astype(bool);base=x[:,3]>=.5
            correct=base==target;wrong=~correct;harm=correct&(pred!=target);repair=wrong&(pred==target)
            values=metric(pred,target)+[float(harm.mean()),float(repair.mean()),float(repair.mean()-harm.mean()),float(harm.sum()/correct.sum()) if correct.any() else 0.,float(repair.sum()/wrong.sum()) if wrong.any() else 0.]
            group=groups.setdefault(oid,{'category':cat,'values':[],'baseline':[]})
            group['values'].append(values);group['baseline'].append(metric(base,target))
    objects={oid:{'category':g['category'],'values':np.mean(g['values'],axis=0).tolist(),'baseline':np.mean(g['baseline'],axis=0).tolist()} for oid,g in groups.items()}
    cats=sorted({v['category'] for v in objects.values()})
    categories={c:np.mean([v['values'] for v in objects.values() if v['category']==c],axis=0).tolist() for c in cats}
    macro=np.mean(list(categories.values()),axis=0)
    baseline=np.mean([np.mean([v['baseline'] for v in objects.values() if v['category']==c],axis=0) for c in cats],axis=0)
    return {'metric_names':NAMES,'category_macro':dict(zip(NAMES,macro.tolist())),'baseline_category_macro':baseline.tolist(),'categories':categories,'objects':objects}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(Path('outputs/e1_real_text_dev/config.json').read_text())
    cfg.update({'purpose':'E8 development residual diagnostic; no E1 changes','arms':['direct_original_cached','direct_zero_head','residual_zero_head'],'seeds':[0,1,2],'steps':1500,'epsilon':.01,'residual':'logit(clamp(raw_prompt,.01,.99))+network(x)','invisible_prior':'epsilon background; same baseline binary mask','initialization':'direct_zero_head and residual_zero_head share exact initial learned tensors; direct_original cached E1 random head','threshold':.5,'checkpoint_selection':'final step only','harm_repair':'per target fraction of all points, then object/category average; conditional rates separate; empty denominator=0','test_access':False})
    (out/'config.json').write_text(json.dumps(cfg,indent=2));torch.set_num_threads(4)
    root=Path('outputs/scale_gpu/gpu_bulk500/objects')
    train=prepare(load(cfg['train_objects'],root,'train'));val=prepare(load(cfg['val_objects'],root,'val'))
    xs=[features(s,'raw') for s in train];by={}
    for i,s in enumerate(train):by.setdefault(s[2],[]).append(i)
    ids=sorted(by);result={};start=time.time()
    for seed in cfg['seeds']:
        rng=random.Random(seed);schedule=[[rng.choice(by[rng.choice(ids)]) for _ in range(4)] for _ in range(1500)]
        # Re-evaluate existing E1 weights with the same evaluator, no retraining.
        cached=Path(f'outputs/e1_real_text_dev/raw_seed{seed}.pt')
        model=RepairNet();model.load_state_dict(torch.load(cached,map_location='cpu',weights_only=False)['model'])
        record={'train':evaluation(model,train),'val':evaluation(model,val),'checkpoint_sha256':hashlib.sha256(cached.read_bytes()).hexdigest()}
        old=json.loads(Path(f'outputs/e1_real_text_dev/raw_seed{seed}.json').read_text())['evaluation']['identity']['category_macro']['model'][0]
        assert abs(old-record['val']['category_macro']['iou'])<1e-12
        result[f'direct_original_cached_seed{seed}']=record
        for arm in ['direct_zero_head','residual_zero_head']:
            torch.manual_seed(seed)
            if arm=='residual_zero_head':model=ResidualRepairNet(.01)
            else:
                model=RepairNet();torch.nn.init.zeros_(model.head[-1].weight);torch.nn.init.zeros_(model.head[-1].bias)
            opt=torch.optim.Adam(model.parameters(),lr=.001);trace=[];model.train()
            for step,indices in enumerate(schedule):
                x=torch.stack([xs[i] for i in indices]);y=torch.stack([train[i][1] for i in indices])
                opt.zero_grad();loss=loss_fn(model(x),y)
                if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
                loss.backward();opt.step()
                if (step+1)%300==0:trace.append({'step':step+1,'loss':loss.item()})
            key=f'{arm}_seed{seed}'
            record={'train':evaluation(model,train),'val':evaluation(model,val),'trace':trace}
            result[key]=record
            torch.save({'model':model.state_dict(),'config':cfg,'arm':arm,'seed':seed},out/(key+'.pt'))
            print(json.dumps({'run':key,'val':record['val']['category_macro'],'elapsed':time.time()-start}),flush=True)
    (out/'results.json').write_text(json.dumps(result,indent=2))
    ids=sorted(result['direct_original_cached_seed0']['val']['objects']);cats=[result['direct_original_cached_seed0']['val']['objects'][oid]['category'] for oid in ids]
    groups=[np.where(np.array(cats)==c)[0] for c in sorted(set(cats))]
    rng=np.random.default_rng(444);draws=[[rng.choice(ix,len(ix),replace=True) for ix in groups] for _ in range(2000)]
    macro=lambda a:np.mean([a[ix].mean(axis=0) for ix in groups],axis=0)
    ci=lambda a:np.quantile([np.mean([a[ix].mean(axis=0) for ix in draw],axis=0) for draw in draws],[.025,.975],axis=0).T.tolist()
    means={};summary={}
    for arm in cfg['arms']:
        values=np.array([[result[f'{arm}_seed{seed}']['val']['objects'][oid]['values'] for oid in ids] for seed in cfg['seeds']]);means[arm]=values.mean(0)
        scores=np.array([macro(v) for v in values]);summary[arm]={'mean':dict(zip(NAMES,macro(means[arm]).tolist())),'seed_std':dict(zip(NAMES,scores.std(axis=0,ddof=1).tolist())),'object_ci':dict(zip(NAMES,ci(means[arm]))),'seed_iou':scores[:,0].tolist()}
    base=np.array([result['direct_original_cached_seed0']['val']['objects'][oid]['baseline'][0] for oid in ids])
    delta=means['residual_zero_head'][:,0]-base
    summary['residual_minus_raw_prompt_iou']={'mean':float(macro(delta)),'paired_ci':ci(delta)}
    delta=means['residual_zero_head']-means['direct_zero_head']
    summary['residual_minus_direct_zero_head']={'mean':dict(zip(NAMES,macro(delta).tolist())),'paired_ci':dict(zip(NAMES,ci(delta)))}
    summary['baseline_iou']=float(macro(base))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',flush=True)

if __name__=='__main__':main()
