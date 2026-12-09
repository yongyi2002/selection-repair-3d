"""Exercise the complete held-out schema using copied original-val bytes only."""
import json,shutil,hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
from srepair.edit.c_final_evaluation import evaluate_object
from srepair.edit.b_networks import EditNet
R=Path(__file__).resolve().parents[2];p=json.loads((R/'outputs/c_final_rehearsal_20261129/full_v1/PLAN.json').read_text());oid='d0898c2a5a8e4858a365a4d1bbcbe4ab';folder=R/'outputs/c_final_rehearsal_20261129/synthetic_schema_v1';folder.mkdir(exist_ok=False)
f=folder/'objects'/oid;shutil.copytree(Path(p['objects_root'])/oid,f,ignore=shutil.ignore_patterns('sim*'))
meta=json.loads((f/'meta.json').read_text());meta.pop('prompt_version');meta['split']='edit_holdout';meta['input_protocol_version']='post_freeze_click_v2_cpu';(f/'meta.json').write_text(json.dumps(meta))
p.update(objects_root=str(folder/'objects'),split='edit_holdout',output=str(folder/'run'))
calls=[];forward=EditNet.forward
def recorded(self,x,*args,**kwargs):calls.append(tuple(x.shape));return forward(self,x,*args,**kwargs)
with patch.object(EditNet,'forward',recorded),patch('srepair.edit.c_comparators.prepare_soft_arap',side_effect=AssertionError('C4 must never be solved')):
 receipt=evaluate_object({'plan':p,'object_id':oid,'heldout_released':True})
assert len(calls)==18 and all(x[0]==16 for x in calls)
prior=R/'outputs/c_final_rehearsal_20261129/smoke_v1';maximum=0
for network in ('A','B'):
 for seed in range(3):
  with np.load(folder/f'run/coordinates/{network}/seed{seed}/{oid}.npz') as a,np.load(prior/f'coordinates/{network}/seed{seed}/{oid}.npz') as b:
   for field in a.files:
    assert np.array_equal(a[field],b[field]),field
for method in ('C1','C2','C3','C4','A','B'):
 assert json.loads((folder/f'run/rows/{method}/{oid}.json').read_text())==json.loads((prior/f'rows/{method}/{oid}.json').read_text())
result={'passed':True,'source':'Original seen-val object copied and metadata converted to a synthetic held-out schema; no actual held-out object','network_calls':len(calls),'drags_per_call':16,'conditions':sum(receipt['counts'].values()),'all_metrics_identical_to_val':True,'all_network_coordinates_identical_to_val':True,'C4_recomputed':False}
(folder/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
