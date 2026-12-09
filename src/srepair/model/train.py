"""Local smoke test only. Reads seen train/val, never test arrays.
Run python -m srepair.model.train --manifest ... --objects ... --output ...
"""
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


def loss_fn(logits, y):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    p = logits.sigmoid()
    dice = 1 - ((2 * (p*y).sum(1) + 1) / (p.sum(1) + y.sum(1) + 1)).mean()
    return bce + dice


def select_rows(rows, count, seed):
    rng = random.Random(seed)
    pools = {}
    for r in rows:
        pools.setdefault(r['category'], []).append(r)
    for category in sorted(pools):
        pool = pools[category]
        pool.sort(key=lambda r:r['object_id'])
        rng.shuffle(pool)
    chosen = []
    while len(chosen) < count:
        progressed = False
        for category in sorted(pools):
            if pools[category] and len(chosen) < count:
                chosen.append(pools[category].pop())
                progressed = True
        if not progressed:
            raise ValueError('Not enough eligible objects')
    return chosen


def load(rows, root, split):
    samples = []
    for r in rows:
        assert r['seen'] and r['split'] == split and split in ('train', 'val')
        folder = root / r['object_id']
        meta = json.loads((folder/'meta.json').read_text())
        assert meta['object_id'] == r['object_id'] and meta['seen'] and meta['split'] == split
        xyz = np.load(folder/'points.npy').astype('float32')
        vis = np.load(folder/'feat_vis.npy').astype('float32')
        prompts = np.load(folder/'raw_prompt_text_logit.npy')
        targets = np.load(folder/'gt_mask_set.npy')
        assert prompts.shape == targets.shape == (len(meta['set_targets']),len(xyz))
        assert xyz.shape == (2048,3)
        neighbors = cKDTree(xyz).query(xyz, k=16)[1]
        local_vis = vis[neighbors].mean(1)
        for i, (p,y) in enumerate(zip(prompts,targets)):
            assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
            assert np.isin(y,[0,1]).all() and not np.any(p[vis==0])
            # All prompt-derived features use raw representation in this smoke run.
            x = np.column_stack((xyz,p,vis,vis,p[neighbors].mean(1),local_vis,local_vis)).astype('float32')
            samples.append((torch.from_numpy(x),torch.tensor(y,dtype=torch.float32),r['object_id'],r['category'],i))
    assert samples
    return samples


def evaluate(model, samples):
    groups = {}
    model.eval()
    with torch.no_grad():
        for x,y,oid,cat,_ in samples:
            logits = model(x[None])
            pred = logits[0].sigmoid() >= .5
            raw = x[:,3] >= .5
            target = y.bool()
            def iou(mask):
                union = (mask|target).sum().item()
                return (mask&target).sum().item()/union if union else 1.
            item = groups.setdefault(oid,{'category':cat,'iou':[],'raw_iou':[],'loss':[]})
            item['iou'].append(iou(pred));item['raw_iou'].append(iou(raw))
            item['loss'].append(loss_fn(logits,y[None]).item())
    objects = {oid:{'category':v['category'],**{k:float(np.mean(v[k])) for k in ('iou','raw_iou','loss')}} for oid,v in groups.items()}
    categories = {cat:{k:float(np.mean([v[k] for v in objects.values() if v['category']==cat])) for k in ('iou','raw_iou','loss')} for cat in sorted({v['category'] for v in objects.values()})}
    return {'object_macro':{k:float(np.mean([v[k] for v in objects.values()])) for k in ('iou','raw_iou','loss')},'category_macro_iou':float(np.mean([v['iou'] for v in categories.values()])), 'categories':categories,'objects':objects}


def smoke_main():
    parser=argparse.ArgumentParser()
    for key in ('manifest','objects','output'):parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=False)
    seed=20261124
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4)
    rows=json.loads(args.manifest.read_text())['objects']
    train_rows=select_rows([r for r in rows if r['seen'] and r['split']=='train'],32,seed)
    val_rows=[r for r in rows if r['seen'] and r['split']=='val']
    assert not ({r['object_id'] for r in train_rows}&{r['object_id'] for r in val_rows})
    config={'purpose':'engineering smoke only, not E1 or final model','seed':seed,'protocol':'text','source':'real_gpu_logit_mean','representation':'raw','points':2048,'neighbors':16,'steps':300,'batch_size':4,'lr':.001,'loss':'BCE + soft Dice','threshold':.5,'DINO':False,'train_objects':train_rows,'val_objects':val_rows,'manifest_sha256':hashlib.sha256(args.manifest.read_bytes()).hexdigest(),'torch':torch.__version__}
    (args.output/'config.json').write_text(json.dumps(config,indent=2))
    start=time.time();train=load(train_rows,args.objects,'train');val=load(val_rows,args.objects,'val')
    print(json.dumps({'train_targets':len(train),'val_targets':len(val),'data_seconds':time.time()-start}),flush=True)
    # Fixed first target, not chosen for favorable results. Checks optimization wiring.
    probe=RepairNet(); opt=torch.optim.Adam(probe.parameters(),lr=.003)
    x,y,*_=train[0]; initial=loss_fn(probe(x[None]),y[None]).item()
    for _ in range(200):
        opt.zero_grad(); loss=loss_fn(probe(x[None]),y[None]);loss.backward();opt.step()
    overfit=evaluate(probe,[train[0]])['object_macro']
    overfit['initial_loss']=initial
    print(json.dumps({'overfit':overfit}),flush=True)
    torch.manual_seed(seed);model=RepairNet();opt=torch.optim.Adam(model.parameters(),lr=.001)
    before=evaluate(model,train);rng=random.Random(seed); trace=[]
    model.train()
    # Object-balanced sampling, then uniform target within that object.
    by_object={}
    for sample in train:by_object.setdefault(sample[2],[]).append(sample)
    ids=sorted(by_object)
    for step in range(300):
        batch=[rng.choice(by_object[rng.choice(ids)]) for _ in range(4)]
        x=torch.stack([s[0] for s in batch]);y=torch.stack([s[1] for s in batch])
        opt.zero_grad();loss=loss_fn(model(x),y);loss.backward()
        if not torch.isfinite(loss):raise RuntimeError('non-finite loss')
        opt.step()
        if (step+1)%25==0:
            row={'step':step+1,'loss':loss.item(),'elapsed_seconds':time.time()-start};trace.append(row);print(json.dumps(row),flush=True)
    result={'parameters':sum(p.numel() for p in model.parameters()),'train_targets':len(train),'val_targets':len(val),'overfit':overfit,'train_before':before,'train_after':evaluate(model,train),'seen_val':evaluate(model,val),'elapsed_seconds':time.time()-start,'trace':trace,'test_read':False,'formal_experiment':False}
    torch.save({'model':model.state_dict(),'config':config},args.output/'checkpoint.pt')
    (args.output/'results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('train_before','train_after','seen_val','trace')}),flush=True)

def main():
    import sys
    if any(arg == '--config' or arg.startswith('--config=') for arg in sys.argv[1:]):
        from .experiment import main as experiment_main
        experiment_main()
    else:
        smoke_main()


if __name__=='__main__':main()
