"""Complete the 2x2 direct/residual x BCE+Dice/Dice development comparison."""
import argparse,json,random,hashlib,shutil
from pathlib import Path
import numpy as np
import torch
from .networks import RepairNet,ResidualRepairNet
from .train import load
from .e1 import prepare,features
from .loss_exp import loss_components,extra_metrics
from .residual_exp import evaluation,NAMES


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(Path('outputs/loss_comparison_dev/config.json').read_text())
    cfg.update({'purpose':'E8 complete matched initialization 2x2 architecture/loss development comparison','arms':['direct_bce_dice','residual_bce_dice','direct_dice','residual_dice'],'new_training':'direct_dice only; other3 cells cached and verified','steps':1500,'seeds':[0,1,2],'head_init':'all arms zero','threshold':.5,'selection':'final step, no threshold/epoch tuning','test_access':False})
    (out/'config.json').write_text(json.dumps(cfg,indent=2));torch.set_num_threads(4)
    root=Path('outputs/scale_gpu/gpu_bulk500/objects');train=prepare(load(cfg['train_objects'],root,'train'));val=prepare(load(cfg['val_objects'],root,'val'))
    xs=[features(s,'raw') for s in train];by={}
    for i,s in enumerate(train):by.setdefault(s[2],[]).append(i)
    ids=sorted(by);results={}
    old=json.loads(Path('outputs/residual_repair_dev/results.json').read_text())
    for seed in cfg['seeds']:
        torch.manual_seed(seed);model=RepairNet();torch.nn.init.zeros_(model.head[-1].weight);torch.nn.init.zeros_(model.head[-1].bias)
        torch.manual_seed(seed);reference=ResidualRepairNet(.01)
        assert all(torch.equal(a,b) for a,b in zip(model.parameters(),reference.parameters()))
        opt=torch.optim.Adam(model.parameters(),lr=.001);rng=random.Random(seed);trace=[]
        for step in range(1500):
            indices=[rng.choice(by[rng.choice(ids)]) for _ in range(4)]
            x=torch.stack([xs[i] for i in indices]);y=torch.stack([train[i][1] for i in indices])
            opt.zero_grad();bce,dice=loss_components(model(x),y)
            if not torch.isfinite(dice):raise RuntimeError('nonfinite loss')
            dice.backward();opt.step()
            if (step+1)%300==0:trace.append({'step':step+1,'dice':dice.item(),'bce':bce.item()})
        for arm in cfg['arms']:
            if arm=='direct_dice':
                current=model;checkpoint=out/f'direct_dice_seed{seed}.pt'
                torch.save({'model':current.state_dict(),'config':cfg,'seed':seed},checkpoint)
            elif arm=='residual_dice':
                current=ResidualRepairNet(.01);checkpoint=Path(f'outputs/loss_comparison_dev/dice_only_seed{seed}.pt')
                current.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
            else:
                is_residual=arm=='residual_bce_dice';current=ResidualRepairNet(.01) if is_residual else RepairNet()
                prefix='residual_zero_head' if is_residual else 'direct_zero_head'
                checkpoint=Path(f'outputs/residual_repair_dev/{prefix}_seed{seed}.pt')
                current.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
            record={'train':evaluation(current,train),'val':evaluation(current,val),'val_extra':extra_metrics(current,val),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'checkpoint':str(checkpoint)}
            if arm=='direct_dice':record['trace']=trace
            elif arm=='residual_dice':assert record['val']==json.loads(Path(f'outputs/loss_comparison_dev/dice_only_seed{seed}.json').read_text())['val']
            else:assert record['val']==old[f'{prefix}_seed{seed}']['val']
            results[f'{arm}_seed{seed}']=record
        print('direct_dice',seed,results[f'direct_dice_seed{seed}']['val']['category_macro'],flush=True)
    (out/'results.json').write_text(json.dumps(results,indent=2))
    ids=sorted(results['direct_dice_seed0']['val']['objects']);cats=[results['direct_dice_seed0']['val']['objects'][oid]['category'] for oid in ids]
    groups=[np.where(np.array(cats)==c)[0] for c in sorted(set(cats))]
    rng=np.random.default_rng(444);draws=[[rng.choice(ix,len(ix),replace=True) for ix in groups] for _ in range(2000)]
    macro=lambda a:np.mean([a[ix].mean(axis=0) for ix in groups],axis=0)
    ci=lambda a:np.quantile([np.mean([a[ix].mean(axis=0) for ix in draw],axis=0) for draw in draws],[.025,.975],axis=0).T.tolist()
    summary={};means={}
    for arm in cfg['arms']:
        values=np.array([[results[f'{arm}_seed{seed}']['val']['objects'][oid]['values'] for oid in ids] for seed in cfg['seeds']]);means[arm]=values.mean(0)
        scores=np.array([macro(v) for v in values])
        summary[arm]={'mean':dict(zip(NAMES,macro(means[arm]).tolist())),'seed_iou':scores[:,0].tolist(),'seed_std':dict(zip(NAMES,scores.std(axis=0,ddof=1).tolist())),'object_ci':dict(zip(NAMES,ci(means[arm]))),'train_iou':float(np.mean([results[f'{arm}_seed{s}']['train']['category_macro']['iou'] for s in cfg['seeds']])),'val_extra':np.mean([results[f'{arm}_seed{s}']['val_extra']['category_macro'] for s in cfg['seeds']],axis=0).tolist()}
    baseline=np.array([results['direct_dice_seed0']['val']['objects'][oid]['baseline'][0] for oid in ids]);summary['raw_prompt_iou']=float(macro(baseline))
    comparisons={'direct_dice_minus_raw':means['direct_dice'][:,0]-baseline,'residual_dice_minus_direct_dice':means['residual_dice'][:,0]-means['direct_dice'][:,0],'direct_loss_change':means['direct_dice'][:,0]-means['direct_bce_dice'][:,0],'residual_loss_change':means['residual_dice'][:,0]-means['residual_bce_dice'][:,0]}
    comparisons['architecture_loss_interaction']=comparisons['residual_loss_change']-comparisons['direct_loss_change']
    summary['comparisons']={k:{'mean':float(macro(v)),'paired_ci':ci(v)} for k,v in comparisons.items()}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    code=out/'code';code.mkdir()
    for name in ['dice_arch_exp.py','loss_exp.py','residual_exp.py','networks.py','train.py','e1.py','representations.py']:shutil.copy2(Path(__file__).parent/name,code/name)
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
