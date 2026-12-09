"""Compare all four prompt arrays on seen-train objects; explicit tolerances only."""
import argparse,json,sys,re
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from srepair.preprocess.prompt_rerun import PROMPTS,write_json
from srepair.preprocess.regression_stats import difference_stats,regression_pass

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True)
 p.add_argument('--mode',choices=['strict','descriptive'],required=True,help='Strict only for verified same-backend/version replay; descriptive for cross-environment comparisons')
 p.add_argument('--probability-atol',type=float);p.add_argument('--iou-atol',type=float,default=0.)
 p.add_argument('--reference-environment',type=Path,required=True)
 p.add_argument('--reference-device',choices=['cpu','cuda'],required=True)
 p.add_argument('--environment-differences',required=True,help='Use none only after verifying backend, package versions and model identities')
 p.add_argument('--report',type=Path,required=True);a=p.parse_args()
 if a.mode=='strict' and (a.probability_atol is None or a.environment_differences.lower()!='none'):p.error('Strict mode requires explicit tolerance and verified no environment differences')
 if (a.probability_atol is not None and a.probability_atol<0) or a.iou_atol<0:raise ValueError('Negative tolerance')
 reference_env=a.reference_environment.read_text()
 versions=dict(re.findall(r'^([A-Za-z0-9_-]+)==([^\s;]+)',reference_env,re.MULTILINE))
 rows={};passed=True
 for folder in sorted(a.candidate.iterdir()):
  if not folder.is_dir() or folder.name.endswith('.partial'):continue
  m=json.loads((folder/'meta.json').read_text());ref=a.reference/folder.name
  if not m['seen'] or m['split']!='train':raise ValueError('Regression metrics restricted to seen train')
  old=json.loads((ref/'meta.json').read_text())
  candidate_env=m.get('prompt_run_config',{}).get('models',{})
  if a.mode=='strict':
   if candidate_env.get('device')!=a.reference_device:raise ValueError('Strict comparison cannot cross backends')
   for package in ('torch','transformers'):
    if package not in versions or versions[package]!=candidate_env.get('versions',{}).get(package):raise ValueError('Strict comparison requires matching '+package+' version')
  if any(old[k]!=m[k] for k in ('object_id','split','seen','set_targets','instance_targets')):raise ValueError('Target metadata differs')
  result={}
  for name in PROMPTS:
   x=np.load(ref/name);y=np.load(folder/name)
   if x.shape!=y.shape or not np.isfinite(y).all():raise ValueError('Shape or finite-value failure')
   gt=np.load(ref/('gt_mask_set.npy' if '_text_' in name else 'gt_mask_instance.npy')).astype(bool)
   stats=difference_stats(x,y,gt)
   vis=np.load(ref/('feat_vis.npy' if '_text_' in name else 'prompt_vis_click.npy')).astype(bool)
   stats['visible_only']=difference_stats(x,y,gt,vis)
   ok=regression_pass(stats,a.mode,a.probability_atol,a.iou_atol)
   if ok is False:passed=False
   result[name]={**stats,'bitwise_equal':bool(np.array_equal(x,y)),'pass':ok}
  rows[folder.name]=result
 if not rows:raise ValueError('No objects compared')
 write_json(a.report,{'pass':passed if a.mode=='strict' else None,'mode':a.mode,'objects':rows,'probability_atol':a.probability_atol,'iou_atol':a.iou_atol,
 'reference_environment':reference_env,'reference_device':a.reference_device,'environment_differences':a.environment_differences,
 'scope':'Seen-train replay only; cross-environment agreement is not strict reproduction.'})
 if a.mode=='strict' and not passed:sys.exit(1)
if __name__=='__main__':main()
