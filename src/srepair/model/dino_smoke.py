"""Train-only PCA and DINO pipeline smoke; not a formal E2 comparison."""
import json,hashlib,random,time
from pathlib import Path
import numpy as np
import torch
from .networks import ResidualRepairNet
from .train import load
from .e1 import prepare,features
from .loss_exp import loss_components
from .residual_exp import evaluation

class DinoRepairNet(ResidualRepairNet):
    def __init__(self):
        super().__init__(.01)
        self.encoder[0]=torch.nn.Linear(73,48)


def pca_fit(rows,root):
    count=0;total=np.zeros(384);cross=np.zeros((384,384));hashes={}
    for r in rows:
        if not (r['split']=='train' and r['seen']):raise ValueError('PCA may only fit seen train objects')
        folder=root/r['object_id'];meta=json.loads((folder/'meta.json').read_text())
        assert meta['split']=='train' and meta['seen']
        path=folder/'dino_feat.npy';a=np.load(path);v=np.load(folder/'feat_vis.npy').astype(bool)
        assert a.shape==(2048,384) and np.isfinite(a).all()
        a=a[v].astype('float64');count+=len(a);total+=a.sum(0);cross+=a.T@a
        hashes[r['object_id']]=hashlib.sha256(path.read_bytes()).hexdigest()
    if count<=64:raise ValueError('Not enough visible training points')
    mean=total/count;cov=(cross-count*np.outer(mean,mean))/(count-1);cov=(cov+cov.T)/2
    eigen,vectors=np.linalg.eigh(cov);order=np.argsort(eigen)[::-1];eigen=np.maximum(eigen[order],0);components=vectors[:,order[:64]].T
    # Deterministic sign convention, no val fitting or whitening.
    for row in components:
        if row[np.argmax(np.abs(row))]<0:row*=-1
    return mean,components,{'visible_train_points':count,'explained_variance_ratio_64':float(eigen[:64].sum()/eigen.sum()),'input_hashes':hashes}


def add_dino(data,root,mean,components):
    cache={};out=[]
    for s in data:
        x,y,oid,cat,idx,nn=s
        if oid not in cache:
            a=np.load(root/oid/'dino_feat.npy').astype('float64');v=x[:,5].astype(bool)
            z=np.zeros((len(a),64),dtype=np.float32);z[v]=((a[v]-mean)@components.T).astype('float32')
            assert np.isfinite(z).all();cache[oid]=z
        out.append((np.column_stack((x,cache[oid])),y,oid,cat,idx,nn))
    return out


def main():
    out=Path('outputs/pre_aws_validation/dino_smoke');out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(Path('outputs/training_smoke/config.json').read_text());cfg.update({'purpose':'DINO PCA interface smoke only, not E2','seed':0,'steps':300,'loss':'pure Dice','PCA':'384to64, fit all visible points in32 seen_train objects only, centered/no whitening','controls':'none; formal E2 requires param-matched and shuffled controls','test_access':False})
    (out/'config.json').write_text(json.dumps(cfg,indent=2));torch.set_num_threads(4);root=Path('outputs/scale_gpu/gpu_bulk500/objects');start=time.time()
    assert not ({r['object_id'] for r in cfg['train_objects']}&{r['object_id'] for r in cfg['val_objects']})
    mean,components,audit=pca_fit(cfg['train_objects'],root);np.savez(out/'pca32.npz',mean=mean,components=components)
    (out/'pca_audit.json').write_text(json.dumps(audit,indent=2))
    train=add_dino(prepare(load(cfg['train_objects'],root,'train')),root,mean,components);val=add_dino(prepare(load(cfg['val_objects'],root,'val')),root,mean,components)
    xs=[features(s,'raw') for s in train];by={}
    for i,s in enumerate(train):by.setdefault(s[2],[]).append(i)
    ids=sorted(by);torch.manual_seed(0);model=DinoRepairNet();opt=torch.optim.Adam(model.parameters(),lr=.001);rng=random.Random(0);trace=[]
    # Fixed monitoring examples chosen before training; no sample selection by outcome.
    monitor_x=torch.stack(xs[:4]);monitor_y=torch.stack([s[1] for s in train[:4]])
    with torch.no_grad():before=loss_components(model(monitor_x),monitor_y)[1].item()
    for step in range(300):
        indices=[rng.choice(by[rng.choice(ids)]) for _ in range(4)];x=torch.stack([xs[i] for i in indices]);y=torch.stack([train[i][1] for i in indices])
        opt.zero_grad();bce,dice=loss_components(model(x),y)
        if not torch.isfinite(dice):raise RuntimeError('nonfinite DINO loss')
        dice.backward();opt.step()
        if (step+1)%100==0:trace.append({'step':step+1,'dice':dice.item()})
    with torch.no_grad():after=loss_components(model(monitor_x),monitor_y)[1].item()
    result={'parameters':sum(p.numel() for p in model.parameters()),'train':evaluation(model,train),'val':evaluation(model,val),'monitor_dice_before':before,'monitor_dice_after':after,'trace':trace,'pca_audit':audit,'elapsed_seconds':time.time()-start,'formal_E2':False}
    torch.save({'model':model.state_dict(),'config':cfg},out/'checkpoint.pt');(out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps({'params':result['parameters'],'monitor_before':before,'monitor_after':after,'val_iou':result['val']['category_macro']['iou'],'seconds':result['elapsed_seconds']}),flush=True)

if __name__=='__main__':main()
