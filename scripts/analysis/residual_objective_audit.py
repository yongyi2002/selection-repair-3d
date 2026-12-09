import json
from pathlib import Path
import numpy as np
import torch
from srepair.model.e1 import prepare,features
from srepair.model.train import load
from srepair.model.networks import ResidualRepairNet
out=Path('outputs/residual_repair_dev');cfg=json.loads((out/'config.json').read_text());torch.set_num_threads(4)
root=Path('outputs/scale_gpu/gpu_bulk500/objects');result={}
for split in ['train','val']:
 data=prepare(load(cfg['train_objects' if split=='train' else 'val_objects'],root,split))
 result[split]={}
 for stage in ['initial',0,1,2]:
  model=ResidualRepairNet(.01)
  if stage!='initial':model.load_state_dict(torch.load(out/f'residual_zero_head_seed{stage}.pt',map_location='cpu',weights_only=False)['model'])
  objects={}
  with torch.no_grad():
   for sample in data:
    x,y,oid,cat,idx,nn=sample;logits=model(features(sample,'raw')[None])[0];p=logits.sigmoid()
    bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,y).item();dice=(1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)).item()
    values=[bce,dice,bce+dice,float((p>=.5).float().mean()),float(y.mean())]
    objects.setdefault(oid,[]).append(values)
  # Uniform objects, uniform targets as expected by sampler; no category weighting.
  avg=np.mean([np.mean(v,axis=0) for v in objects.values()],axis=0)
  result[split][str(stage)]=dict(zip(['bce','soft_dice_loss','total_loss','predicted_positive_fraction','target_fraction'],avg.tolist()))
(out/'objective_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
