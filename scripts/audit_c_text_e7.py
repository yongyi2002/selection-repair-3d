#!/usr/bin/env python3
"""Audit six text-E7 subset models and replay using their exact B source revision.

No training, checkpoint mutation, archive-code execution or final-test arrays.
The existing 79dfa29 full-train text models are not relabeled as this revision.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path,PurePosixPath
import shutil
import stat
import subprocess
import sys
import time
import zipfile
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import audit_c_controls as control
import audit_c_e7_results as helper
import analyze_c_e6_comparison as metrics
from srepair.model.data import read_manifest
from srepair.preprocess.e7_subsets import build,train_ids_sha256
from srepair.eval.stats import summarize_runs,paired_comparison,aggregate_target_records
from srepair.eval.replay_b_reference import compare_arrays
load,sha,require,write=helper.load,helper.sha,helper.require,helper.write
COMMIT='9cba6b66027929b17d6a0dac61a8f669d1460d2f'
SUBSETS=('p025','p050');EXPECTED={f'e7_{s}/seed{k}' for s in SUBSETS for k in range(3)}


def member(name):
    p=PurePosixPath(name)
    require(not p.is_absolute() and '\\' not in name and p.parts and p.parts[0]=='text_e7'
        and all(v not in ('.','..','') for v in name.rstrip('/').split('/')),'Unsafe ZIP path')
    return p


def extract(archive,destination):
    require(not destination.exists(),'Extraction destination must be new')
    with zipfile.ZipFile(archive) as z:
        items=z.infolist();names=[i.filename for i in items]
        require(len(items)<1000 and len(names)==len(set(names)) and sum(i.file_size for i in items)<100_000_000,'Unexpected ZIP size/duplicates')
        for i in items:
            member(i.filename);require(stat.S_IFMT(i.external_attr>>16) in (0,stat.S_IFDIR,stat.S_IFREG) and not i.flag_bits&1,'Unsafe ZIP member type')
        h=json.loads(z.read('text_e7/FILES_SHA256.json'));actual={i.filename.removeprefix('text_e7/') for i in items if not i.is_dir()}
        allowed={'README.txt','FILES_SHA256.json'}|{f'configs/e7_{s}_seed{k}.json' for s in SUBSETS for k in range(3)}
        require(actual-set(h)==allowed and set(h)<=actual,'Unlisted original run artifact')
        for n,v in h.items():member('text_e7/'+n);require(hashlib.sha256(z.read('text_e7/'+n)).hexdigest()==v,'ZIP SHA mismatch')
        destination.mkdir(parents=True)
        for i in items:
            target=destination.joinpath(*member(i.filename).parts)
            if i.is_dir():target.mkdir(parents=True,exist_ok=True);continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(i) as a,target.open('xb') as b:shutil.copyfileobj(a,b)
    root=destination/'text_e7'
    evidence={'archive':str(archive),'archive_sha256':sha(archive),'listed_files_verified':len(h),
      'all_file_sha256':{n:sha(root/n) for n in sorted(actual)},'archive_code_executed':False}
    write(destination/'extraction_receipt.json',evidence);return root,evidence


def verify_extraction(archive,destination):
    root=destination/'text_e7';e=load(destination/'extraction_receipt.json')
    require(e['archive_sha256']==sha(archive),'Archive changed')
    require({str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}==set(e['all_file_sha256']),'Extracted file registry changed')
    with zipfile.ZipFile(archive) as z:
        for n,h in e['all_file_sha256'].items():
            member('text_e7/'+n);require(not (root/n).is_symlink() and sha(root/n)==h==hashlib.sha256(z.read('text_e7/'+n)).hexdigest(),'Extracted artifact changed')
    return root,e


def code_hashes(implementation):
    values={p.name:sha(p) for p in (implementation/'src/srepair/model').glob('*.py')}
    require(values,'Missing model source')
    for name,h in values.items():
        require(hashlib.sha256(subprocess.check_output(['git','show',COMMIT+':src/srepair/model/'+name],cwd=implementation)).hexdigest()==h,
                'Implementation differs from original source commit: '+name)
    return values


def audit_run(root,subset,seed,objects,manifest,train,val,index,plan,code,gt,cache,out):
    folder=root/'runs'/f'e7_{subset}'/f'seed{seed}';cfg,audit,result=[load(folder/f) for f in ('config.json','audit.json','results.json')]
    expected=dict(prompt_version='v2',protocol='text',source='real',representation='raw',dino='pca64',backbone='small',
       head='direct',parameter_matched=False,seed=seed,steps=4000,batch_size=4,lr=.001,optimizer='adam',weight_decay=0.,
       bce_weight=1.,dice_weight=1.,points=2048,neighbors=16,binary_threshold=.5,output_thresholds=control.GRID,
       coverage_threshold=.1,transforms=['identity'],device='cpu',threads=4,log_every=1000,
       pn_centroids=[256,64],pn_radii=[.2,.4],pn_neighbors=32)
    require(set(cfg)==set(expected)|{'objects','manifest','output','train_ids','pca'} and all(cfg[k]==v for k,v in expected.items()),'Text subset config mismatch')
    require(load(root/'configs'/f'e7_{subset}_seed{seed}.json')==cfg and cfg['train_ids']['key']==subset
        and set(cfg['train_ids'])=={'file','key'} and Path(cfg['pca']).name==f'pca_{subset}.npz','Launch/subset/PCA config mismatch')
    require(audit['commit']==COMMIT and audit['working_tree_dirty'] is False and audit['model_code_sha256']==code
        and audit['updates']==4000 and result['status']=='complete' and audit['parameters']==result['parameters']==15009
        and audit['test_arrays_read'] is False and audit['manifest_sha256']==sha(manifest)
        and audit['train_ids_sha256']==train_ids_sha256(train) and audit['subset_file_sha256']==sha(ROOT/'data/splits/e7_subsets.json')
        and audit['source_counts']=={'real':16000,'sim':0,'legacy':0},'Training provenance mismatch')
    require('resumed_from' not in audit and 'resumed_from' not in result,'Expected fresh initialization')
    require([r['step'] for r in result['trace']]==[1000,2000,3000,4000]
            and all(math.isfinite(r['loss']) and r['elapsed_seconds']>0 for r in result['trace']),'Invalid training trace')
    control.inputs(audit,cfg,train,val,objects,index,cache)
    require(control.schedule_hash(seed,train,objects,'text')==audit['sample_schedule_sha256'],'Fresh-seed schedule mismatch')
    pc=load(folder/'pca.json');ref=plan['subsets'][subset]
    require(pc==audit['pca'] and pc['train_ids']==train and pc['train_ids_sha256']==train_ids_sha256(train)
       and pc['manifest_sha256']==sha(manifest) and pc['pca_sha256']==pc['source_pca_sha256']==sha(folder/'pca.npz')==ref['pca_sha256']
       and pc['centered'] is True and pc['whiten'] is False
       and pc['feature_scale_visible_train_points']==ref['visible_train_points']
       and math.isclose(pc['feature_scale'],ref['feature_scale'],rel_tol=1e-12),'Wrong subset train-only PCA/scale')
    with np.load(folder/'pca.npz',allow_pickle=False) as p:
        require(p['mean'].shape==(384,) and p['components'].shape==(64,384) and np.isfinite(p['mean']).all()
                and np.isfinite(p['components']).all(),'Invalid PCA tensor')
    for key,filename in [('dino_feat_sha256','dino_feat.npy'),('feat_vis_sha256','feat_vis.npy')]:
        require(set(pc[key])==set(train),'PCA input ID mismatch')
        for oid,h in pc[key].items():require(cache[str(objects/oid/filename)]==h,'PCA input hash mismatch')
    state=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)
    require(state['format_version']==1 and state['config']==cfg and state['steps_completed']==4000
        and state['manifest_sha256']==sha(manifest) and state['train_ids_sha256']==train_ids_sha256(train)
        and state['pca_sha256']==pc['pca_sha256'] and state['dino_feature_scale']==pc['feature_scale']
        and state['output_threshold']==result['output_threshold'],'Checkpoint provenance mismatch')
    require(all(torch.isfinite(v).all() for v in state['model'].values()),'Nonfinite checkpoint tensor')
    pred=folder/'val/identity';export=load(pred/'config.json');saved=load(pred/'metrics.json')
    require(export['config']==cfg and export['checkpoint_sha256']==sha(folder/'checkpoint.pt') and export['format_version']==1
        and export['dtype']=='float32' and export['protocol']=='text' and export['split']=='val' and export['transform']=='identity'
        and export['evaluation_source']=='real' and export['point_order']=='points.npy' and export['row_order']=='meta.json/set_targets'
        and export['threshold_selection']=='identity seen val only; frozen for all transforms/splits','Wrong export contract')
    require(set(export['objects'])==set(val)=={p.stem for p in pred.glob('*.npy')}
       and set(result['evaluation'])=={'identity'} and [r['threshold'] for r in result['threshold_selection']]==control.GRID,'Wrong population/threshold grid')
    scores={};hashes={}
    for oid,e in export['objects'].items():
        value=np.load(pred/(oid+'.npy'),allow_pickle=False);hashes[oid]=sha(pred/(oid+'.npy'))
        require(value.dtype==np.float32 and value.shape==tuple(e['shape'])==(len(e['targets']),2048) and e['seen'] is True
          and np.isfinite(value).all() and ((value>=0)&(value<=1)).all() and hashes[oid]==e['sha256'],'Bad probabilities')
        scores[oid]=value
    metrics.recorded_metrics(saved,export,result);records,evidence=metrics.verify_probability_gt(scores,gt,export,saved,result,audit)
    name=f'text__{subset}__seed{seed}';path=out/'records'/(name+'.json');write(path,records)
    files=['config.json','audit.json','results.json','checkpoint.pt','pca.npz','pca.json','val/identity/config.json','val/identity/metrics.json']
    return records,{'run_id':name,'subset':subset,'seed':seed,'protocol':'text','backbone':'small','folder':str(folder),
       'updates':4000,'parameters':15009,'train_objects':len(train),'output_threshold':result['output_threshold'],
       'checkpoint_sha256':sha(folder/'checkpoint.pt'),'file_sha256':{f:sha(folder/f) for f in files},'prediction_sha256':hashes,
       'records_path':str(path),'records_sha256':sha(path),'independent_gt_recomputation':evidence,
       'category_macro':aggregate_target_records(records)['category_macro'],'pca_sha256':pc['pca_sha256'],
       'feature_scale':pc['feature_scale'],'sample_schedule_sha256':audit['sample_schedule_sha256'],
       'checkpoint_loaded_weights_only':True,'training_repeated':False}


def replay_run(item,implementation,objects,manifest,gt,original,out):
    folder=Path(item['folder']);name=item['run_id'];dest=out/'replay'/name
    command=[sys.executable,'-m','srepair.model.predict','--checkpoint',str(folder/'checkpoint.pt'),'--output',str(dest),
       '--split','val','--objects',str(objects),'--manifest',str(manifest),'--device','cpu']
    write(out/'logs'/(name+'.command.json'),{'argv':command,'cwd':str(implementation),'original_config_unchanged':True,
      'model_source_commit':COMMIT,'path_overrides':['objects','manifest','output'],'threads':4})
    start=time.monotonic()
    with (out/'logs'/(name+'.log')).open('x') as log:
        code=subprocess.run(command,cwd=implementation,env=dict(os.environ,PYTHONPATH=str(implementation/'src')),
               stdout=log,stderr=subprocess.STDOUT).returncode
    require(code==0,'Original revision replay failed: '+name)
    audit=load(dest/'audit.json');old=load(folder/'audit.json');export=load(dest/'val/identity/config.json')
    require(audit['split']=='val' and audit['test_log_entry'] is None and audit['files_sha256']==old['val_files_sha256']
       and audit['threshold_refitted'] is False and audit['pca_refitted'] is False,'Replay input or refit mismatch')
    require(export['checkpoint_sha256']==item['checkpoint_sha256'] and export['output_threshold']==item['output_threshold']
       and export['config']['transforms']==['identity'] and set(export['objects'])==set(gt['objects']),'Replay export mismatch')
    arrays=[];records=[]
    for oid,g in gt['objects'].items():
        first=folder/'val/identity'/(oid+'.npy');second=dest/'val/identity'/(oid+'.npy')
        a,b=np.load(first,allow_pickle=False),np.load(second,allow_pickle=False)
        require(export['objects'][oid]['targets']==g['targets'] and export['objects'][oid]['sha256']==sha(second),'Replay target/hash mismatch')
        arrays.append({'object_id':oid,**compare_arrays(a,b,item['output_threshold']),
           'original_sha256':sha(first),'replay_sha256':sha(second),'file_bytes_equal':sha(first)==sha(second)})
        for i,v in enumerate(metrics.numpy_binary_metrics(b,g['mask'],item['output_threshold'])):
            records.append({'object_id':oid,'category':g['category'],'target_id':i,'metrics':dict(zip(helper.METRICS,v.tolist()))})
    before,after=aggregate_target_records(original),aggregate_target_records(records)
    result={'strict_checkpoint_load_and_inference':True,'model_source_commit':COMMIT,'implementation_root':str(implementation),
       'objects':len(arrays),'seconds':time.monotonic()-start,'max_absolute_probability_error':max(a['max_absolute_error'] for a in arrays),
       'byte_equal_arrays':sum(a['file_bytes_equal'] for a in arrays),
       'frozen_threshold_mask_changes':sum(a['frozen_threshold_mask_differences'] for a in arrays),
       'category_macro_delta':{m:after['category_macro'][m]-before['category_macro'][m] for m in helper.METRICS},
       'threshold_refitted':False,'pca_refitted':False,'inputs_match_original_audit':True,'arrays':arrays}
    write(dest/'independent_replay_comparison.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','extract'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--extract-only',action='store_true')
    for name in ('objects','manifest','output','implementation-root','pca-reference-plan'):p.add_argument('--'+name,type=Path)
    args=p.parse_args();archive=args.archive.resolve();destination=args.extract.resolve()
    root,extraction=verify_extraction(archive,destination) if destination.exists() else extract(archive,destination)
    if args.extract_only:print(json.dumps({'extracted':str(root),'listed_files':extraction['listed_files_verified']}));return
    require(all(getattr(args,n) is not None for n in ('objects','manifest','output','implementation_root','pca_reference_plan')),'Missing full-audit argument')
    out=args.output.resolve();require(not out.exists(),'Output must be new');out.mkdir(parents=True)
    for n in ('records','logs','replay'):(out/n).mkdir()
    status={'study_complete':False,'expected_full_runs':6,'completed_full_runs':0,'test_arrays_read':False};write(out/'status.json',status)
    try:
        write(out/'archive_verification.json',extraction)
        require({str(f.parent.relative_to(root/'runs')) for f in (root/'runs').glob('*/*/checkpoint.pt')}==EXPECTED,'Six-run registry mismatch')
        objects,manifest,impl=args.objects.resolve(),args.manifest.resolve(),args.implementation_root.resolve()
        code=code_hashes(impl);rows=read_manifest(manifest);index={r['object_id']:r for r in rows}
        val=sorted(r['object_id'] for r in rows if r['split']=='val' and r['seen'] is True)
        gt=metrics.load_validation_gt(objects,manifest,val)['text'];subsetfile=load(ROOT/'data/splits/e7_subsets.json');plan=load(args.pca_reference_plan)
        require(plan['manifest_sha256']==sha(manifest)==subsetfile['manifest_sha256'],'PCA/subset manifest mismatch')
        reconstructed=build(load(manifest),subsetfile['seed'])
        require(all(subsetfile[k]==v for k,v in reconstructed.items()),'Train subsets differ from deterministic reconstruction')
        runs=[];data={s:{} for s in SUBSETS};cache={}
        for subset,count in [('p025',74),('p050',145)]:
            train=subsetfile['subsets'][subset];require(len(train)==count and train==plan['subsets'][subset]['train_ids'],'Train subset/PCA population mismatch')
            for seed in range(3):
                records,item=audit_run(root,subset,seed,objects,manifest,train,val,index,plan,code,gt,cache,out)
                data[subset][str(seed)]=records;runs.append(item);print('Artifact/GT verified: '+item['run_id'],flush=True)
        write(out/'artifact_audit.json',{'study_complete':False,'runs':runs,'all_original_artifacts_verified':True})
        for item in runs:
            item['replay']=replay_run(item,impl,objects,manifest,gt,data[item['subset']][str(item['seed'])],out)
            status['completed_full_runs']+=1;write(out/'status.json',status);print('Replay complete: '+item['run_id'],flush=True)
        groups={s:summarize_runs(v,num_resamples=5000,seed=20261126) for s,v in data.items()}
        comparison=paired_comparison(data['p050'],data['p025'],num_resamples=5000,seed=20261126)
        verify_extraction(archive,destination);require(code_hashes(impl)==code,'Source changed during replay')
        for path,h in cache.items():require(sha(path)==h,'Input changed during replay')
        summary={**status,'schema':'c_text_e7_independent_audit_v1','study_complete':True,'source_commit':COMMIT,
          'implementation_root':str(impl),'model_code_sha256':code,'all_six_checkpoints_replayed':True,
          'replayed_arrays':sum(r['replay']['objects'] for r in runs),'unique_input_files_verified':len(cache),
          'archive_sha256':extraction['archive_sha256'],'manifest_sha256':sha(manifest),
          'pca_reference_plan_sha256':sha(args.pca_reference_plan),'runs':runs,'groups':groups,'p050_minus_p025':comparison,
          'created_utc':datetime.now(timezone.utc).isoformat(),'training_repeated':False,'final_test_arrays_read':False,
          'statistics_source':'Original delivered identity probabilities, independently rescored against seen-val GT',
          'limitations':['Six new subset runs only; p100 remains the previously audited 79dfa29 text-main reference.',
           'The README reports same-host training and fresh-run equivalence across the resume-support code change; this audit does not independently rerun training to establish those claims.',
           'Val-selected thresholds and repeated development analysis are not final-test generalization. Fixed-seed object CIs exclude selection and seed uncertainty.',
           'No train_state.pt supplied or loaded; no model was resumed or trained. No E1 raw-nine-transform checkpoint or equivalence declaration is included.']}
        write(out/'audit.json',summary);write(out/'status.json',{**status,'study_complete':True})
        lines=['# Independent text E7 subset audit','','All six 4000-update small + real + DINO subset checkpoints were actually replayed using their original 9cba6b6 model-source hashes. Original saved probabilities determine the independently recomputed statistics. No final-test arrays or training were used.','',
          '| Subset | Seeds 0 / 1 / 2 IoU (%) | Mean (%) | 95% object CI (%) |','|---|---|---:|---|']
        for s,g in groups.items():lo,hi=g['ci']['iou'];scores=' / '.join(f"{100*g['seed_scores'][str(k)]['iou']:.2f}" for k in range(3));lines.append(f"| {s} | {scores} | {100*g['mean']['iou']:.2f} | {100*lo:.2f}, {100*hi:.2f} |")
        lo,hi=comparison['paired_ci']['iou'];lines+=['',f"p050 minus p025: {100*comparison['mean']['iou']:.2f} percentage points; paired object 95% CI [{100*lo:.2f}, {100*hi:.2f}].",'',
          '| Run | Threshold | Max probability error | Changed frozen-mask bits | IoU replay delta |','|---|---|---:|---:|---:|']
        for r in runs:q=r['replay'];lines.append(f"| {r['run_id']} | {r['output_threshold']} | {q['max_absolute_probability_error']:.9g} | {q['frozen_threshold_mask_changes']} | {q['category_macro_delta']['iou']:.9g} |")
        lines+=['',*['- '+x for x in summary['limitations']],'- Targets are averaged within objects; seeds are averaged within objects before 5000 category-stratified object resamples. All categories receive equal weight.','']
        (out/'REPORT.md').write_text('\n'.join(lines));print(json.dumps({'complete':True,'runs':6,'arrays':330,'output':str(out)}),flush=True)
    except Exception as exc:write(out/'FAILURE.json',{'study_complete':False,'error':str(exc),'test_arrays_read':False});raise
if __name__=='__main__':main()
