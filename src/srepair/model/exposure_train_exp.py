"""Matched expected-object-exposure development comparison, not equal compute."""
import argparse,json,random,hashlib,shutil,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from .networks import ResidualRepairNet
from .train import load
from .e1 import prepare,features
from .loss_exp import loss_components,extra_metrics
from .residual_exp import evaluation,NAMES


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    source=Path('outputs/loss_comparison_dev/config.json');oldcfg=json.loads(source.read_text())
    manifest=Path('outputs/scale_gpu/bulk500.json');rows=json.loads(manifest.read_text())['objects']
    train_rows=sorted([r for r in rows if r['seen'] and r['split']=='train'],key=lambda r:r['object_id'])
    val_rows=oldcfg['val_objects'];small_ids={r['object_id'] for r in oldcfg['train_objects']};full_ids={r['object_id'] for r in train_rows};val_ids={r['object_id'] for r in val_rows}
    assert len(train_rows)==len(full_ids)==290 and len(small_ids)==32 and small_ids<=full_ids
    assert len(val_ids)==55 and not full_ids&val_ids
    assert val_ids=={r['object_id'] for r in rows if r['seen'] and r['split']=='val'}
    cfg={'purpose':'matched expected object exposure, 32x1500 vs290x13594; not equal compute','architecture':'ResidualRepairNet','epsilon':.01,'loss':'pure soft Dice','seeds':[0,1,2],'steps':13594,'milestones':[1500,5000,10000,13594],'batch_size':4,'lr':.001,'threshold':.5,'points':2048,'neighbors':16,'source':'real GPU text prompts','train_objects':train_rows,'small_train_objects':oldcfg['train_objects'],'val_objects':val_rows,'selection':'last step only','sampler':'uniform object then uniform target, same as32; category frequencies may differ','train_category_counts':dict(Counter(r['category'] for r in train_rows)),'small_category_counts':dict(Counter(r['category'] for r in oldcfg['train_objects'])),'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'small_config_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'expected_object_draws':{'32':6000/32,'290':13594*4/290},'test_access':False,'aws':False}
    (out/'config.json').write_text(json.dumps(cfg,indent=2));torch.set_num_threads(4);start=time.time()
    root=Path('outputs/scale_gpu/gpu_bulk500/objects');train=prepare(load(train_rows,root,'train'));val=prepare(load(val_rows,root,'val'));xs=[features(s,'raw') for s in train];by={}
    for i,s in enumerate(train):by.setdefault(s[2],[]).append(i)
    ids=sorted(by);results={}
    print(json.dumps({'objects':len(ids),'train_targets':len(train),'val_targets':len(val),'load_seconds':time.time()-start}),flush=True)
    for seed in cfg['seeds']:
        # Cached 32-object model evaluated identically, no extra updates.
        checkpoint=Path(f'outputs/loss_comparison_dev/dice_only_seed{seed}.pt')
        small=ResidualRepairNet(.01);small.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
        small_eval=evaluation(small,val)
        assert small_eval==json.loads(Path(f'outputs/loss_comparison_dev/dice_only_seed{seed}.json').read_text())['val']
        results[f'small_seed{seed}']={'val':small_eval,'val_extra':extra_metrics(small,val),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
        torch.manual_seed(seed);model=ResidualRepairNet(.01);opt=torch.optim.Adam(model.parameters(),lr=.001);rng=random.Random(seed);trace=[];exposure=Counter();target_exposure=Counter()
        milestones={}
        for step in range(13594):
            indices=[rng.choice(by[rng.choice(ids)]) for _ in range(4)]
            for i in indices:exposure[train[i][2]]+=1;target_exposure[f'{train[i][2]}:{train[i][4]}']+=1
            x=torch.stack([xs[i] for i in indices]);y=torch.stack([train[i][1] for i in indices])
            opt.zero_grad();bce,dice=loss_components(model(x),y);loss=0*bce+dice
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            loss.backward();opt.step()
            if (step+1)%300==0:trace.append({'step':step+1,'dice':dice.item(),'bce':bce.item()})
            if step+1 in cfg['milestones']:
                if step+1==1500:
                    old=torch.load(Path(f'outputs/train_scale_32_290/full_seed{seed}.pt'),map_location='cpu',weights_only=False)['model']
                    assert all(torch.equal(v,old[k]) for k,v in model.state_dict().items()), '1500-step reproduction mismatch'
                milestones[str(step+1)]={'val':evaluation(model,val),'extra':extra_metrics(model,val)}
                model.train()
                status={'seed':seed,'step':step+1,'elapsed':time.time()-start,'val_iou':milestones[str(step+1)]['val']['category_macro']['iou']}
                (out/'status.json').write_text(json.dumps(status,indent=2))
                print(json.dumps(status),flush=True)
        key=f'full_seed{seed}'
        record={'val':evaluation(model,val),'val_extra':extra_metrics(model,val),'train':evaluation(model,train),'trace':trace,'object_exposure':dict(exposure),'target_exposure':dict(target_exposure),'unique_targets_sampled':len(target_exposure),'milestones':milestones}
        results[key]=record
        torch.save({'model':model.state_dict(),'config':cfg,'seed':seed},out/(key+'.pt'))
        (out/(key+'.json')).write_text(json.dumps(record,indent=2))
        print(json.dumps({'run':key,'val':record['val']['category_macro'],'elapsed':time.time()-start}),flush=True)
    (out/'results.json').write_text(json.dumps(results,indent=2))
    ids=sorted(results['small_seed0']['val']['objects']);cats=[results['small_seed0']['val']['objects'][oid]['category'] for oid in ids]
    groups=[np.where(np.array(cats)==c)[0] for c in sorted(set(cats))];rng=np.random.default_rng(444)
    draws=[[rng.choice(ix,len(ix),replace=True) for ix in groups] for _ in range(2000)]
    macro=lambda a:np.mean([a[ix].mean(axis=0) for ix in groups],axis=0)
    ci=lambda a:np.quantile([np.mean([a[ix].mean(axis=0) for ix in draw],axis=0) for draw in draws],[.025,.975],axis=0).T.tolist()
    summary={'train_targets':len(train),'val_targets':len(val),'elapsed_seconds':time.time()-start};means={}
    for arm in ['small','full']:
        values=np.array([[results[f'{arm}_seed{seed}']['val']['objects'][oid]['values'] for oid in ids] for seed in cfg['seeds']]);means[arm]=values.mean(0);scores=np.array([macro(v) for v in values])
        summary[arm]={'mean':dict(zip(NAMES,macro(means[arm]).tolist())),'seed_iou':scores[:,0].tolist(),'seed_std':dict(zip(NAMES,scores.std(axis=0,ddof=1).tolist())),'object_ci':dict(zip(NAMES,ci(means[arm]))),'val_extra':np.mean([results[f'{arm}_seed{s}']['val_extra']['category_macro'] for s in cfg['seeds']],axis=0).tolist()}
    delta=means['full']-means['small'];summary['full_minus_small']={'mean':dict(zip(NAMES,macro(delta).tolist())),'paired_ci':dict(zip(NAMES,ci(delta)))}
    baseline=np.array([results['small_seed0']['val']['objects'][oid]['baseline'][0] for oid in ids]);summary['raw_prompt_iou']=float(macro(baseline))
    delta=means['full'][:,0]-baseline;summary['full_minus_raw']={'mean':float(macro(delta)),'paired_ci':ci(delta)}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));code=out/'code';code.mkdir()
    for name in ['exposure_train_exp.py','networks.py','train.py','e1.py','loss_exp.py','residual_exp.py','representations.py']:shutil.copy2(Path(__file__).parent/name,code/name)
    (out/'status.json').write_text(json.dumps({'state':'complete','elapsed':time.time()-start},indent=2));print('COMPLETE',flush=True)

if __name__=='__main__':main()
