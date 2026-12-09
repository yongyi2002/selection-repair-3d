"""Analyze completed saved editing rows only. No solver, model or data-array reader."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from .c_metrics import aggregate_records
from .c_editor_statistics import paired_bootstrap,METRICS,GUARDS
METHODS=('C1','C2','C3','C4','A','B')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def analyze(plan_path,output):
 p=read(plan_path);root=Path(p['output']);r=read(root/'receipt.json');manifest=read(root/'FILES_SHA256.json')
 if not r['complete'] or r['plan_sha256']!=sha(plan_path):raise ValueError('Batch is incomplete or uses another plan')
 out=Path(output);out.mkdir(parents=True,exist_ok=False)
 population={o:v['targets'] for o,v in p['population'].items()};ids=sorted(population);categories=[p['population'][o]['category'] for o in ids];values={};summaries={}
 for method in METHODS:
  rows=[]
  for oid in ids:
   path=root/'rows'/method/f'{oid}.json'
   if sha(path)!=manifest[path.relative_to(root).as_posix()]:raise ValueError('Saved row hash mismatch')
   rows.extend(read(path))
  if len(rows)!=p['expected_rows'][method]:raise ValueError('Missing method conditions')
  kwargs={'expected_targets':population,'expected_repair_seeds':('deterministic',) if method=='C2' else (0,1,2)}
  if method in ('A','B'):kwargs['expected_editing_seeds']=(0,1,2)
  summary=aggregate_records(rows,**kwargs);summaries[method]=summary
  values[method]=np.asarray([[summary['objects'][oid]['metrics'][m] for m in METRICS] for oid in ids])
 means,samples,index_digest=paired_bootstrap(values,categories,draws=5000,seed=0);comparisons=[];success={}
 for left,right,role in [('B','C4','primary'),('A','C4','secondary'),('A','B','descriptive')]:
  delta=means[left]-means[right];lo,hi=np.quantile(samples[left]-samples[right],[.025,.975],axis=0,method='linear')
  worse=[m for i,m in enumerate(METRICS) if m in GUARDS and lo[i]>0]
  success[left+'-'+right]={'primary_interval_below_zero':bool(hi[0]<0),'guard_worsening_detected':worse,'registered_success':bool(hi[0]<0 and not worse),'role':role}
  for i,m in enumerate(METRICS):comparisons.append({'comparison':left+'-'+right,'role':role,'metric':m,'difference':float(delta[i]),'ci95_low':float(lo[i]),'ci95_high':float(hi[i])})
 result={'complete':True,'rehearsal':r['rehearsal'],'objects':len(ids),'valid_targets':p['valid_targets'],'counts':r['counts'],'category_macro':{n:dict(zip(METRICS,v.tolist())) for n,v in means.items()},'comparisons':comparisons,'success':success,'bootstrap':p['bootstrap'],'shared_bootstrap_indices_sha256':index_digest,'source_batch_manifest_sha256':sha(root/'FILES_SHA256.json'),'plan_sha256':sha(plan_path),'model_or_solver_run':False,'noninferiority_claim':False,'selection_performed':False}
 (out/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n');(out/'AGGREGATES.json').write_text(json.dumps(summaries,indent=2)+'\n');print(json.dumps({'saved_rows_analyzed':sum(r['counts'].values()),'rehearsal':r['rehearsal']}))
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--plan',type=Path,required=True);a.add_argument('--out',type=Path,required=True);x=a.parse_args();analyze(x.plan,x.out)
if __name__=='__main__':main()
