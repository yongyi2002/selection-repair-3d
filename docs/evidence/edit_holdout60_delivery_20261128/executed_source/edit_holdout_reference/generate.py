"""Train/seen-val reference export; original test is forbidden. Resume only with identical inputs and source hashes."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[name]='1'
import argparse,concurrent.futures,fcntl,hashlib,json,time,sys,platform
from pathlib import Path
import numpy as np
import scipy
from reference import Graph,generate_target,DIRECTIONS,FRACTIONS

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def write(p,v):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def worker(task):
    oid,root,out,expected,split=task;p=Path(root)/oid;o=Path(out)/'objects'/oid;o.mkdir(parents=True,exist_ok=True)
    if (o/'audit.json').exists():
        a=json.loads((o/'audit.json').read_text())
        if a['inputs']!=expected:raise ValueError('Resume input mismatch')
        for name,h in a['files'].items():
            if sha(o/name)!=h:raise ValueError('Resume output mismatch')
        return a
    start=time.perf_counter()
    for n,h in expected.items():
        if sha(p/n)!=h:raise ValueError('Input changed after registration')
    meta=json.loads((p/'meta.json').read_text())
    if split not in ('train','val','edit_holdout') or meta['split']!=split:raise ValueError('Split mismatch or prohibited split')
    points=np.load(p/'points.npy').astype(np.float64);masks=np.load(p/'gt_mask_instance.npy').astype(bool)
    clicks=json.loads((p/'clicks.json').read_text())['instances'];height=float(np.ptp(points[:,1]));g=Graph(points,8)
    records=[];files={}
    for ti,mask in enumerate(masks):
        matches=[c for c in clicks if c['instance_id']==meta['instance_targets'][ti]['instance_id']]
        if len(matches)!=1:raise ValueError('Ambiguous clicks')
        cc=[c for v in matches[0]['per_view'] for c in v['clicks']]
        if len(cc)!=2:raise ValueError('Expected two benchmark clicks')
        ids=[c['point_index'] for c in cc]
        if any(not isinstance(i,int) for i in ids):raise ValueError('Noninteger control')
        label,info=generate_target(g,mask,ids,height)
        info.update(target_index=ti,instance_id=meta['instance_targets'][ti]['instance_id'],
            snapping_distances_over_height=(np.linalg.norm(points[ids]-np.array([c['xyz'] for c in cc]),axis=1)/height).tolist())
        name=f'target_{ti:04d}.npz';dest=o/name
        if label is not None:
            tmp=o/(name+'.tmp')
            with tmp.open('wb') as f:np.savez_compressed(f,**label)
            tmp.replace(dest);files[name]=sha(dest)
        elif dest.exists():raise ValueError('Invalid target has stale label; stop for audit')
        records.append(info)
    a={'object_id':oid,'split':split,'height':height,'inputs':expected,'targets':records,'files':files,'wall_seconds':time.perf_counter()-start}
    write(o/'audit.json',a);return a

def select_ids(manifest, split):
    if split not in ('train','val','edit_holdout'): raise ValueError('Original test is prohibited')
    if split == 'edit_holdout':
        if manifest.get('count') != 60 or not manifest.get('audit_sha256'): raise ValueError('Expected frozen holdout manifest')
        items = manifest['objects']
        ids = sorted(x['object_id'] for x in items)
        if len(ids)!=60 or len(set(ids))!=60: raise ValueError('Unexpected holdout size')
        return ids
    items=[x for x in manifest['objects'] if x['split']==split]
    ids=sorted(x['object_id'] for x in items)
    count={'train':290,'val':55}[split]
    if len(ids)!=count or len(set(ids))!=count: raise ValueError('Unexpected frozen split size')
    if not all(x.get('seen') is True for x in items): raise ValueError('Expected seen objects')
    return ids

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--objects',type=Path,required=True);ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--approval',type=Path,required=True);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--split',choices=['train','val','edit_holdout'],default='train');args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True);lock=(args.output/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    approval=json.loads(args.approval.read_text())
    if approval.get('revision')!=4 or not approval.get('confirmed_commit'):raise ValueError('Missing confirmation')
    if approval.get('split', 'train') != args.split: raise ValueError('Approval split mismatch')
    if approval.get('manifest_sha256') and sha(args.manifest)!=approval['manifest_sha256']:raise ValueError('Manifest mismatch')
    ids=select_ids(json.loads(args.manifest.read_text()),args.split)
    inputs={oid:{n:sha(args.objects/oid/n) for n in ['meta.json','points.npy','gt_mask_instance.npy','clicks.json']} for oid in ids}
    source={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    registration={'split':args.split,'approval':approval,'manifest_sha256':sha(args.manifest),'inputs':inputs,'source':source,'workers':args.workers,'threads_per_worker':1,'positions_dtype':'float64','directions':DIRECTIONS.tolist(),'fractions':FRACTIONS,'numpy':np.__version__,'scipy':scipy.__version__,'python':platform.python_version()}
    registration=json.loads(json.dumps(registration));rp=args.output/'registration.json'
    if rp.exists() and json.loads(rp.read_text())!=registration:raise ValueError('Refuse configuration/source/input drift on resume')
    write(rp,registration);start=time.perf_counter();results=[]
    write(args.output/'status.json',{'stage':'running','completed':0,'total':len(ids),'pid':os.getpid()})
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(worker,(oid,str(args.objects),str(args.output),inputs[oid],args.split)) for oid in ids]
            for f in concurrent.futures.as_completed(futures):
                a=f.result();results.append(a)
                write(args.output/'status.json',{'stage':'running','completed':len(results),'total':len(ids),'elapsed_seconds':time.perf_counter()-start,'last_object':a['object_id'],'pid':os.getpid()})
                print(len(results),a['object_id'],flush=True)
    except Exception as exc:
        write(args.output/'status.json',{'stage':'failed','completed':len(results),'error':repr(exc)});raise
    records=[t for a in results for t in a['targets']];valid=[t for t in records if t['valid']];elapsed=time.perf_counter()-start
    summary={'objects':len(results),'targets':len(records),'valid_targets':len(valid),'invalid_targets':len(records)-len(valid),'solves_exported':16*len(valid),'elapsed_seconds':elapsed,'parallel_solves_per_second':16*len(valid)/elapsed,'max_control_error':max(t['control_max_error'] for t in valid),'max_anchor_displacement':max(t['anchor_max_displacement'] for t in valid),'invalid':[{'object_id':a['object_id'],**t} for a in results for t in a['targets'] if not t['valid']]}
    write(args.output/'summary.json',summary)
    hashes={str(p.relative_to(args.output)):sha(p) for p in sorted((args.output/'objects').rglob('*')) if p.is_file()}
    write(args.output/'FILES_SHA256.json',hashes);write(args.output/'status.json',{'stage':'complete','completed':len(ids),'summary':'summary.json','elapsed_seconds':elapsed})
if __name__=='__main__':main()
