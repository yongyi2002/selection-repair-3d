"""Seen-validation-only threshold calibration. Results are exploratory/in-sample."""
import json
from pathlib import Path
import numpy as np
import torch
from .train import load
from .e1 import prepare,features,metric
from .networks import ResidualRepairNet
from ..baselines.smoothing import smooth_visible

def measure(data,predictions,threshold):
    objects={}
    for s,p in zip(data,predictions):
        x,y,oid,cat,idx,nn=s;gt=y.numpy().astype(bool);mask=p>=threshold;base=x[:,3]>=.5
        bg=~gt;fg=gt
        vals=metric(mask,gt)+[float((mask&bg).sum()/bg.sum()) if bg.any() else 0.,float((~mask&fg).sum()/fg.sum()) if fg.any() else 0.,float(((base==gt)&(mask!=gt)).mean()),float(((base!=gt)&(mask==gt)).mean()),float(mask.mean())]
        g=objects.setdefault(oid,{'category':cat,'rows':[]});g['rows'].append(vals)
    obj={k:{'category':v['category'],'values':np.mean(v['rows'],axis=0).tolist()} for k,v in objects.items()}
    cats=sorted({v['category'] for v in obj.values()});cat={c:np.mean([v['values'] for v in obj.values() if v['category']==c],axis=0).tolist() for c in cats}
    return {'objects':obj,'categories':cat,'macro':np.mean(list(cat.values()),axis=0).tolist()}

def main():
    out=Path('outputs/pre_aws_validation/baselines');out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(Path('outputs/train_equal_exposure/config.json').read_text())
    grid=[i/20 for i in range(1,20)]
    plan={'purpose':'baseline and threshold calibration, in-sample seen val only','threshold_grid':grid,'smoothing':'fixed16NN, visible-only mean, zero if no visible neighbor','threshold_selection':'shared across seeds, maximum category-macro IoU; tie nearest.5 then smaller','safety_reporting':'background FPR, target FNR, harm(all points),repair(all points),selected fraction; no hidden safety cutoff','models':'existing32x1500,290x13594; no weight training','final_test_access':False,'val_objects':cfg['val_objects']}
    (out/'config.json').write_text(json.dumps(plan,indent=2));torch.set_num_threads(4)
    data=prepare(load(cfg['val_objects'],Path('outputs/scale_gpu/gpu_bulk500/objects'),'val'))
    predictions={'raw':[[s[0][:,3] for s in data]],'smooth16':[[smooth_visible(s[0][:,3],s[0][:,4],s[5]) for s in data]]}
    for label,pattern in [('repair32','outputs/loss_comparison_dev/dice_only_seed{}.pt'),('repair290','outputs/train_equal_exposure/full_seed{}.pt')]:
        predictions[label]=[]
        for seed in range(3):
            model=ResidualRepairNet(.01);model.load_state_dict(torch.load(pattern.format(seed),map_location='cpu',weights_only=False)['model']);model.eval()
            with torch.no_grad():predictions[label].append([model(features(s,'raw')[None]).sigmoid()[0].numpy() for s in data])
    results={};selected={}
    for name,seeds in predictions.items():
        results[name]={str(t):[measure(data,ps,t) for ps in seeds] for t in grid}
        t=min(grid,key=lambda t:(-np.mean([r['macro'][0] for r in results[name][str(t)]]),abs(t-.5),t));selected[name]=t
    (out/'grid_results.json').write_text(json.dumps(results,indent=2))
    names=['iou','precision','recall','background_fpr','target_fnr','harm_all','repair_all','selected_fraction'];summary={'metric_names':names,'selected_thresholds':selected}
    for name in predictions:
        summary[name]={mode:{'threshold':t,'mean':dict(zip(names,np.mean([r['macro'] for r in results[name][str(t)]],axis=0).tolist())),'seed_iou':[r['macro'][0] for r in results[name][str(t)]]} for mode,t in [('fixed',.5),('calibrated',selected[name])]}
    # Fixed thresholds only: paired object uncertainty. Calibration uses these same objects, so no independent inference claims.
    ids=sorted(results['raw']['0.5'][0]['objects']);cats=[results['raw']['0.5'][0]['objects'][oid]['category'] for oid in ids];groups=[np.where(np.array(cats)==c)[0] for c in sorted(set(cats))]
    rng=np.random.default_rng(444);draws=[[rng.choice(ix,len(ix),replace=True) for ix in groups] for _ in range(2000)]
    base=np.array([results['raw']['0.5'][0]['objects'][oid]['values'][0] for oid in ids])
    for name in predictions:
        vals=np.mean([[v['objects'][oid]['values'][0] for oid in ids] for v in results[name]['0.5']],axis=0)-base
        summary[name]['fixed_delta_ci']=np.quantile([np.mean([vals[ix].mean() for ix in draw]) for draw in draws],[.025,.975]).tolist()
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
