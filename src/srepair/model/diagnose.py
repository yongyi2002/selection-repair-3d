"""Development diagnostics, not method selection or test evaluation."""
import json, random, time
from pathlib import Path
import numpy as np
import torch
from .train import load,loss_fn
from .e1 import prepare,features,evaluate,metric
from .networks import RepairNet


def altered(data,kind):
    result=[]
    for x,y,oid,cat,idx,nn in data:
        xx=x.copy()
        if kind=='zero':p=np.zeros(len(x),dtype=np.float32)
        elif kind=='oracle_visible':p=y.numpy()*x[:,4]
        else:raise ValueError(kind)
        xx[:,3]=p;xx[:,6]=p[nn].mean(1)
        result.append((xx,y,oid,cat,idx,nn))
    return result


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    base=Path('outputs/e1_real_text_dev');cfg=json.loads((base/'config.json').read_text())
    cfg.update({'purpose':'diagnostic only: zero prompt, visible-GT oracle, singleton fit, train collisions','controls':['zero','oracle_visible'],'control_steps':1500,'singleton_steps':2000,'singleton_selection':'first object ID and first target in each of 6 training categories','oracle_warning':'Uses GT as input on train/val; diagnostic, never a deployable model score'})
    (out/'config.json').write_text(json.dumps(cfg,indent=2));torch.set_num_threads(4)
    root=Path('outputs/scale_gpu/gpu_bulk500/objects')
    train=prepare(load(cfg['train_objects'],root,'train'));val=prepare(load(cfg['val_objects'],root,'val'))
    start=time.time();results={};by_object={}
    for i,s in enumerate(train):by_object.setdefault(s[2],[]).append(i)
    ids=sorted(by_object)
    for seed in [0,1,2]:
        rng=random.Random(seed)
        schedule=[[rng.choice(by_object[rng.choice(ids)]) for _ in range(4)] for _ in range(1500)]
        for kind in ['zero','oracle_visible']:
            tr=altered(train,kind);va=altered(val,kind)
            torch.manual_seed(seed);model=RepairNet();opt=torch.optim.Adam(model.parameters(),lr=.001)
            xs=[features(s,'raw') for s in tr];trace=[]
            for step,indices in enumerate(schedule):
                x=torch.stack([xs[i] for i in indices]);y=torch.stack([tr[i][1] for i in indices])
                opt.zero_grad();loss=loss_fn(model(x),y);loss.backward();opt.step()
                if (step+1)%300==0:trace.append({'step':step+1,'loss':loss.item()})
            key=f'{kind}_seed{seed}'
            results[key]={'train':evaluate(model,tr,'raw','identity'),'val':evaluate(model,va,'raw','identity'),'trace':trace}
            torch.save({'model':model.state_dict(),'kind':kind,'seed':seed,'config':cfg},out/(key+'.pt'))
            (out/(key+'.json')).write_text(json.dumps(results[key],indent=2))
            print(key,results[key]['val']['category_macro']['model'][0],flush=True)
    singleton=[]
    for cat in sorted({s[3] for s in train}):
        sample=sorted([s for s in train if s[3]==cat],key=lambda s:(s[2],s[4]))[0]
        torch.manual_seed(0);model=RepairNet();opt=torch.optim.Adam(model.parameters(),lr=.001)
        x=features(sample,'raw')[None];y=sample[1][None];trace=[]
        for step in range(2000):
            opt.zero_grad();loss=loss_fn(model(x),y);loss.backward();opt.step()
            if step+1 in [200,500,1000,2000]:
                with torch.no_grad():score=metric(model(x).sigmoid()[0].numpy()>=.5,y[0].numpy().astype(bool))[0]
                trace.append({'step':step+1,'loss':loss.item(),'iou':score})
        singleton.append({'category':cat,'object_id':sample[2],'target_index':sample[4],'trace':trace})
        print('singleton',cat,trace[-1],flush=True)
    collisions=[];affected=set();near=set()
    for oid,indices in by_object.items():
        for ai,i in enumerate(indices):
            for j in indices[ai+1:]:
                a,b=train[i],train[j];pa,pb=a[0][:,3],b[0][:,3]
                exact=bool(np.array_equal(pa,pb));mae=float(np.abs(pa-pb).mean());biou=metric(pa>=.5,pb>=.5)[0]
                gt_iou=metric(a[1].numpy().astype(bool),b[1].numpy().astype(bool))[0]
                close=biou>=.95 and mae<=.01
                if (exact or close) and gt_iou<1:
                    collisions.append({'object_id':oid,'targets':[a[4],b[4]],'exact':exact,'near':close,'soft_mae':mae,'binary_iou':biou,'gt_iou':gt_iou})
                    if exact:affected.update([(oid,a[4]),(oid,b[4])])
                    if close:near.update([(oid,a[4]),(oid,b[4])])
    result={'controls':{k:{split:v[split]['category_macro']['model'] for split in ['train','val']} for k,v in results.items()},'singletons':singleton,'train_collisions':collisions,'train_target_count':len(train),'exact_conflicting_targets':len(affected),'near_conflicting_targets':len(near),'elapsed_seconds':time.time()-start,'test_accessed':False}
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
