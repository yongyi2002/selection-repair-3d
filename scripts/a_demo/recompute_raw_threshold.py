"""Offline descriptive correction; preserve original evidence and model outputs."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from srepair.eval.lbs_edit import stretch, bend, evaluate_edit
from safety import raw_threshold
p=argparse.ArgumentParser()
p.add_argument('--original',type=Path,required=True)
p.add_argument('--objects',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.output.exists(): raise ValueError('Output already exists; preserve previous evidence')
rows=json.loads((a.original/'results.json').read_text()); evidence={}
for r in rows:
    oid=r['object_id'];folder=a.objects/oid
    if json.loads((folder/'meta.json').read_text()).get('split')!='val': raise ValueError('Only val permitted')
    response=a.original/(oid+'_response.json')
    evidence[response.name]=hashlib.sha256(response.read_bytes()).hexdigest()
    v=json.loads(response.read_text());xyz=np.load(folder/'points.npy');gt=np.load(folder/'gt_mask_instance.npy')[r['target_index']].astype(bool)
    prob=np.asarray(v['raw']);mask=prob>=raw_threshold('click');tp=int((mask&gt).sum());union=int((mask|gt).sum())
    m=r['metrics']['raw'];m.update(iou=tp/union if union else 1.,precision=tp/max(int(mask.sum()),1),recall=tp/max(int(gt.sum()),1))
    for op,t in {'stretch':stretch(xyz,factor=1.2),'bend':bend(xyz,angle_degrees=20,span=float(np.ptp(xyz[:,1])))}.items():
        m['edits']['hard_'+op]=evaluate_edit(xyz,mask,gt,t)
    r['raw_hard_threshold']=raw_threshold('click')
summary={'scope':'Six fixed seen-val cases; GT-assisted clicks; descriptive post-review threshold correction, not formal E5/test.','raw_hard_threshold':.1,'repaired_threshold':'Unchanged checkpoint threshold','mean_iou':{k:float(np.mean([r['metrics'][k]['iou'] for r in rows])) for k in ('raw','repaired')},'hard_stretch':{k:{m:float(np.mean([r['metrics'][k]['edits']['hard_stretch'][m] for r in rows])) for m in ('completion','target_nrmse','non_target_rms_over_height','success')} for k in ('raw','repaired')}}
a.output.mkdir(parents=True)
for name,value in [('results.json',rows),('summary.json',summary),('response_hashes.json',evidence)]:
    (a.output/name).write_text(json.dumps(value,indent=2)+'\n')
print(json.dumps(summary,indent=2))
