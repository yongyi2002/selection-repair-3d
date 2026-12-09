"""C4-only fixed-solve batch. No scorer, model or teacher-position access.

Run requires an exact clean source commit, complete hashed registration and
separate A release. A draft can be inspected without admitting any inputs.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

THREADS = ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS')
FREEZE_SHA = 'e66e32f2795c139fc0c5c03b7d720034226ca0192b0071ea7a7c8bd6e53ae382'
PROB_SHA = '3c17ee7f69ee57a784a75911abfcabac58cdd2fe9fd8e9eda31b968a382e5b44'
RECEIPT_SHA = 'b48fab2d60513a89a3c2db46ca4e287096b3a076633ccab6f80c50cb91c6dc41'

def require(value, message):
    if not value: raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text())

def write_new(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())

def design(p):
    require(p['schema']=='c_fixed_c4_registration_v1','Wrong registration schema')
    require(p['scope']=='C4_CACHE_ONLY_NO_SCORING','Wrong scope')
    require(p['lambda']==[100,1] and p['iterations']==20 and p['graph_neighbors']==8,'Changed frozen solve')
    require(p['workers']==6 and p['threads_per_worker']==1,'Changed execution concurrency')
    require(p['objects']==60 and p['valid_targets']==496 and p['repair_seeds']==[0,1,2] and p['drags']==16,'Changed population/crossing')
    require(p['artifacts']['lambda_freeze']['sha256']==FREEZE_SHA,'Changed lambda freeze')
    require(p['artifacts']['probability_manifest']['sha256']==PROB_SHA and
            p['artifacts']['probability_receipt']['sha256']==RECEIPT_SHA,'Changed accepted probabilities')
    expected={'frozen_list':'fad4e6ce5232a58fda63024fb15e0bfbef593d6338bac9b9f3b558e0421e8b4c',
        'point_mapping':'cbcfebc29ef26e93869c096266400c9211b1e73c7c54525803c736760d3d022e',
        'input_index':'f340ad8aa924c7fb37a481c592ad14737b991161ce3a206bb9fc7f20f9b547a7',
        'reference_index':'d2a1fa0af3a114dd7f6bd9ef844896a0e8ace58428dbbf08bc6ede6f6b21c7e4'}
    require(all(p['artifacts'][k]['sha256']==h for k,h in expected.items()),'Changed original input identity')
    expected_archives={'probabilities':'48e44edf5d7e7bc63aae33d2ddf01f3457326d91a4aee03411cd558fdeb525ea',
        'inputs':'aa6493ae68dd48370284e758d31977b0d8ec33f838bdad1f281d12778b40f7ee',
        'references':'9713addb5a72a5a7e7cccfc1db28fec35646e2efb1c62d5ce340e18f360e408b'}
    require({k:a['sha256'] for k,a in p['archives'].items()}==expected_archives,'Changed delivered archives')
    require(p['teacher_positions_loaded'] is False and p['scoring'] is False and p['training_or_tuning'] is False,'Wrong computation scope')
    out=Path(p['output']).resolve();log=Path(p['batch_log']).resolve()
    require(out not in log.parents and out!=log,'Batch log must be outside output')
    require(len({str(Path(p[k]).resolve()) for k in ('output','batch_log','preflight')})==3,'Paths must be distinct')

def read_constraints_only(path):
    """Lazy NPZ indexing: positions.npy is neither accessed nor decompressed."""
    import numpy as np
    with np.load(path,allow_pickle=False) as z:
        drags=z['drags'].copy();controls=z['control_indices'].copy()
    require(drags.shape==(16,3) and drags.dtype==np.float64 and np.isfinite(drags).all()
            and (np.linalg.norm(drags,axis=1)>0).all(),'Bad drags')
    require(controls.ndim==1 and controls.dtype.kind in 'iu' and len(controls)>0
            and len(set(controls.tolist()))==len(controls) and ((controls>=0)&(controls<2048)).all(),'Bad controls')
    return drags,controls

def solve_positions(points, probabilities, drags, controls):
    import numpy as np
    from .c_comparators import prepare_graph,prepare_soft_arap,ITERATIONS,GRAPH_NEIGHBORS
    require(ITERATIONS==20 and GRAPH_NEIGHBORS==8,'Frozen solver constants changed')
    context=prepare_soft_arap(prepare_graph(points),probabilities,controls,100,1)
    positions=np.stack([context.solve(d).positions for d in drags])
    require(positions.dtype==np.float64 and positions.shape==(16,2048,3) and np.isfinite(positions).all(),'Bad C4 output')
    require(np.array_equal(positions[:,controls],points[controls][None]+drags[:,None]),'Hard control mismatch')
    return positions

def verify_artifact(a):
    require(sha(a['path'])==a['sha256'],'Artifact hash mismatch: '+str(a['path']))
    return read(a['path'])

def admit(p):
    """Authenticate every consumed file before a worker loads any input array."""
    for a in p['archives'].values():require(sha(a['path'])==a['sha256'],'Archive hash mismatch')
    artifacts={k:verify_artifact(a) for k,a in p['artifacts'].items()}
    listing=artifacts['frozen_list'];mapping=artifacts['point_mapping'];ix=artifacts['input_index'];rx=artifacts['reference_index']
    population=artifacts['valid_population'];manifest=artifacts['probability_manifest'];receipt=artifacts['probability_receipt']
    frozen=artifacts['lambda_freeze'];require(frozen['complete'] and
        (frozen['selected']['lambda_h'],frozen['selected']['lambda_a'])==(100,1),'Freeze does not select (100,1)')
    ids=sorted(o['object_id'] for o in listing['objects']);mp={m['object_id']:m for m in mapping['objects']}
    require(len(ids)==len(set(ids))==60 and set(population)==set(ids)==set(mp),'ID coverage mismatch')
    require(sum(map(len,population.values()))==496,'Validity population mismatch')
    require(receipt['scored'] is receipt['thresholds_applied'] is False and receipt['objects']==60 and receipt['targets']==498,'Wrong upstream receipt')
    require(mapping['frozen_list_sha256']==p['artifacts']['frozen_list']['sha256'] and
        mapping['input_index_file_sha256']==p['artifacts']['input_index']['sha256'] and mapping['all_passed'] is True,'Mapping binding mismatch')
    root=Path(p['objects_root']);refs=Path(p['reference_root']);probs=Path(p['probability_root']);bindings={};jobs=[];targets=0
    def indexed(path,index,key):
        require(key in index and sha(path)==index[key],'Indexed file mismatch: '+str(path));bindings[str(path)]=index[key]
    for seed in (0,1,2):
        path=probs/f'seed{seed}/index.json';indexed(path,manifest,f'seed{seed}/index.json')
        index=read(path);require(set(index['objects'])==set(ids) and index['point_order']=='points.npy' and index['row_order']=='meta.json/instance_targets','Probability order contract')
        for oid in ids:
            indexed(probs/f'seed{seed}'/(oid+'.npy'),manifest,f'seed{seed}/{oid}.npy')
    indexes={s:read(probs/f'seed{s}/index.json') for s in (0,1,2)}
    frozen_lookup={o['object_id']:o for o in listing['objects']}
    for oid in ids:
        require(Path(oid).name==oid and oid not in ('.','..'),'Unsafe ID')
        for name in ('meta.json','points.npy'):indexed(root/oid/name,ix,f'objects/{oid}/{name}')
        meta=read(root/oid/'meta.json');t=len(meta['instance_targets']);targets+=t
        require(meta['object_id']==oid and meta['category']==frozen_lookup[oid]['category'] and meta['split']=='edit_holdout'
            and meta['seen'] is True and 'prompt_version' not in meta and meta['input_protocol_version']=='post_freeze_click_v2_cpu','Metadata/protocol mismatch')
        require(mp[oid]['acquisition_npy_sha256']==frozen_lookup[oid]['points_sha256'] and
            mp[oid]['delivered_npy_sha256']==mp[oid]['float32_npy_reserialization_sha256']==ix[f'objects/{oid}/points.npy'],'Point identities mismatch')
        for seed in (0,1,2):
            e=indexes[seed]['objects'][oid]
            require(e['targets']==meta['instance_targets'] and e['category']==meta['category'] and e['shape']==[t,2048]
                and e['sha256']==manifest[f'seed{seed}/{oid}.npy'],'Probability target order mismatch')
        indexed(refs/'objects'/oid/'audit.json',rx,f'objects/{oid}/audit.json')
        audit=read(refs/'objects'/oid/'audit.json');valid=[x['target_index'] for x in audit['targets'] if x['valid']]
        require(valid==population[oid] and len(set(valid))==len(valid) and all(type(x)is int and 0<=x<t for x in valid),'Changed shared validity')
        for target in valid:
            path=refs/'objects'/oid/f'target_{target:04d}.npz'
            indexed(path,rx,f'objects/{oid}/target_{target:04d}.npz')
            read_constraints_only(path)  # Check all 496 constraint sets before any solve.
        jobs.append({'object_id':oid,'targets':valid,'target_count':t,'plan':p})
    require(targets==498,'Full probability target count mismatch')
    return jobs,bindings

def worker(job):
    require(all(os.environ.get(k)=='1' for k in THREADS),'Worker thread environment changed')
    import torch
    import numpy as np
    torch.set_num_threads(1)
    p=job['plan'];oid=job['object_id'];points=np.load(Path(p['objects_root'])/oid/'points.npy',allow_pickle=False)
    require(points.dtype==np.float32 and points.shape==(2048,3) and np.isfinite(points).all(),'Delivered point format')
    points=points.astype(np.float64);arrays={}
    for seed in (0,1,2):
        a=np.load(Path(p['probability_root'])/f'seed{seed}/{oid}.npy',allow_pickle=False)
        require(a.dtype==np.float32 and a.shape==(job['target_count'],2048) and np.isfinite(a).all() and ((a>=0)&(a<=1)).all(),'Probability format')
        arrays[seed]=a
    files={};constraints={}
    for target in job['targets']:
        drags,controls=read_constraints_only(Path(p['reference_root'])/'objects'/oid/f'target_{target:04d}.npz')
        constraints[str(target)]={'control_indices':controls.tolist(),'drags':drags.tolist()}
        for seed in (0,1,2):
            positions=solve_positions(points,arrays[seed][target],drags,controls)
            path=Path(p['output'])/oid/f'seed{seed}/target_{target:04d}.npz';path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as f:np.savez(f,positions=positions)
            files[str(path.relative_to(p['output']))]=sha(path)
    write_new(Path(p['output'])/'constraints'/f'{oid}.json',{'object_id':oid,'point_sha256':sha(Path(p['objects_root'])/oid/'points.npy'),'targets':constraints})
    return oid,files

def event(path,name,**fields):
    with Path(path).open('a') as f:
        f.write(json.dumps({'event':name,'utc':datetime.now(timezone.utc).isoformat(),**fields})+'\n');f.flush();os.fsync(f.fileno())

def run(p,plan_path):
    design(p)
    require(p['confirmed_registration'] is True and p['C_confirmation'] and p['A_confirmation'] and p['A_separate_release'],
            'Missing confirmed registration or separate A release; no batch started')
    require(all(os.environ.get(k)=='1' for k in THREADS),'Set all four numerical thread variables to 1 before startup')
    repo=Path(__file__).resolve().parents[3]
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    require(head==p['execution_commit'] and not subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True).strip(),'Exact clean execution checkout required')
    for name,h in p['source_sha256'].items():require(sha(repo/name)==h,'Source drift '+name)
    for key in ('output','batch_log','preflight'):require(not Path(p[key]).exists(),'New path required: '+p[key])
    versions={k:importlib.metadata.version(k) for k in ('numpy','scipy','torch')}
    environment={'python':platform.python_version(),'platform':platform.platform(),'versions':versions,'threads':{k:os.environ[k] for k in THREADS}}
    require(environment==p['environment'],'Environment differs from registered successful rehearsal')
    from multiprocessing import shared_memory
    probe=shared_memory.SharedMemory(create=True,size=8);probe.close();probe.unlink()
    write_new(p['preflight'],{'head':head,'git_status_porcelain':'','environment':environment,'shared_memory_probe_passed':True,'plan_sha256':sha(plan_path),'paths_absent_before_preflight':True,'source_sha256':p['source_sha256']})
    Path(p['batch_log']).parent.mkdir(parents=True,exist_ok=True)
    with Path(p['batch_log']).open('x'):pass
    event(p['batch_log'],'started',head=head,plan_sha256=sha(plan_path),preflight_sha256=sha(p['preflight']))
    try:
        jobs,bindings=admit(p);Path(p['output']).mkdir(parents=True,exist_ok=False)
        write_new(Path(p['output'])/'ADMISSION.json',{'files':bindings,'objects':60,'valid_targets':496,'lambda':[100,1]})
        files={}
        from concurrent.futures import wait,FIRST_COMPLETED
        pool=ProcessPoolExecutor(max_workers=6)
        pending=set();iterator=iter(jobs)
        try:
            for _ in range(6):pending.add(pool.submit(worker,next(iterator)))
            while pending:
                done,pending=wait(pending,return_when=FIRST_COMPLETED)
                completed=[f.result() for f in done]  # No new work submitted if any fails.
                for oid,written in completed:
                    files.update(written);print(json.dumps({'completed_object':oid,'target_files':len(written)}),flush=True)
                    job=next(iterator,None)
                    if job is not None:pending.add(pool.submit(worker,job))
        finally:
            for future in pending:future.cancel()
            pool.shutdown(wait=True,cancel_futures=True)
        require(len(files)==1488,'Incomplete cache')
        for name,h in bindings.items():require(sha(name)==h,'Input changed during generation')
        for name,h in p['source_sha256'].items():require(sha(repo/name)==h,'Source changed during generation')
        nested={j['object_id']:{} for j in jobs}
        for name,h in files.items():
            oid,relative=name.split('/',1);nested[oid][relative]=h
        write_new(Path(p['output'])/'soft_meta.json',{'schema':'c_fixed_c4_cache_v1',
            'split':'edit_holdout','lambda_h':100,'lambda_a':1,'freeze_sha256':FREEZE_SHA,
            'data_seed':0,'objects':sorted(nested),'files':nested,'iterations':20,
            'source_sha256':p['source_sha256'],'scored':False,'teacher_positions_loaded':False})
        receipt={'scope':p['scope'],'complete':True,'objects':60,'valid_targets':496,'repair_seeds':[0,1,2],'drags':16,'conditions':23808,'position_npz_files':1488,'lambda':[100,1],'iterations':20,'teacher_position_arrays_loaded':False,'scoring':False,'model_inference_or_training':False,'source_sha256':p['source_sha256'],'environment':environment,'plan_sha256':sha(plan_path),'cache_files_sha256':files}
        write_new(Path(p['output'])/'receipt.json',receipt)
        manifest={str(f.relative_to(p['output'])):sha(f) for f in sorted(Path(p['output']).rglob('*')) if f.is_file()}
        write_new(Path(p['output'])/'FILES_SHA256.json',manifest)
    except BaseException as exc:
        event(p['batch_log'],'failed',error=repr(exc),policy='preserve incomplete batch; no automatic retry');raise
    event(p['batch_log'],'finished',receipt_sha256=sha(Path(p['output'])/'receipt.json'),manifest_sha256=sha(Path(p['output'])/'FILES_SHA256.json'))

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('check-plan','run'));parser.add_argument('--plan',type=Path,required=True);a=parser.parse_args();p=read(a.plan);design(p)
    if a.mode=='check-plan':
        print(json.dumps({'design_valid':True,'execution_authorized':bool(p['confirmed_registration'] and p['C_confirmation'] and p['A_confirmation'] and p['A_separate_release']),'no_input_arrays_loaded':True}));return
    run(p,a.plan)

if __name__=='__main__':main()
