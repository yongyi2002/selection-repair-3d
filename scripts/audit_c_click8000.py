#!/usr/bin/env python3
"""Audit all 15 post-hoc click8000 runs; replay frozen checkpoints on seen-val only.

Never executes archive code, resumes training, reads sealed-test arrays, or changes
original artifacts. Formal statistics use delivered probabilities, not replays.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import zipfile

import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import audit_c_e7_results as previous
import analyze_c_e6_comparison as metrics
from srepair.model.data import read_manifest
from srepair.preprocess.e7_subsets import build, train_ids_sha256
from srepair.eval.stats import summarize_runs, paired_comparison, aggregate_target_records

load, sha, require, write = previous.load, previous.sha, previous.require, previous.write
ARMS = {'main_dino': ('real', 'pca64', 'p100'), 'no_dino': ('real', 'none', 'p100'),
        'sim_no_dino': ('sim', 'none', 'p100'), 'e7_p025': ('real', 'pca64', 'p025'),
        'e7_p050': ('real', 'pca64', 'p050')}
SOURCE_COMMIT = 'b08cbd09833ed12ec82c5657bb9d629949bcf0b7'
GRID = [.1,.2,.3,.4,.5,.6,.7]
EXPECTED = {f'{arm}/seed{seed}' for arm in ARMS for seed in range(3)}
BOOTSTRAP_SEED = 20261126


def safe_member(name):
    p = PurePosixPath(name)
    require('\\' not in name and not p.is_absolute() and p.parts and
            p.parts[0] == 'click8000' and all(x not in ('.','..','') for x in name.rstrip('/').split('/')),
            'Unsafe archive path: ' + name)
    return p


def safe_extract(archive, destination):
    require(not destination.exists(), 'Extraction destination must be new')
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist(); names = [i.filename for i in entries]
        require(len(names) == len(set(names)), 'Duplicate ZIP member')
        require(len(entries) <= 5000 and sum(i.file_size for i in entries) < 300_000_000,
                'Unexpected archive size')
        for i in entries:
            safe_member(i.filename)
            mode = i.external_attr >> 16
            require(stat.S_IFMT(mode) in (0, stat.S_IFREG, stat.S_IFDIR), 'ZIP links/special files rejected')
            require(not i.flag_bits & 1, 'Encrypted ZIP rejected')
        hashes = json.loads(z.read('click8000/FILES_SHA256.json'))
        require(isinstance(hashes, dict) and hashes, 'Missing hash manifest')
        actual = {n.removeprefix('click8000/') for n in names if not n.endswith('/')}
        allowed = {'README.txt','summarize.py','FILES_SHA256.json'} | {
            f'configs/{a}_seed{s}.json' for a in ARMS for s in range(3)}
        require(actual-set(hashes) == allowed and set(hashes) <= actual, 'Unlisted run artifact / unexpected metadata')
        for name, digest in hashes.items():
            safe_member('click8000/'+name)
            require(isinstance(digest,str) and len(digest)==64 and
                    hashlib.sha256(z.read('click8000/'+name)).hexdigest()==digest, 'Archive hash mismatch: '+name)
        destination.mkdir(parents=True)
        for i in entries:
            target = destination.joinpath(*safe_member(i.filename).parts)
            if i.is_dir(): target.mkdir(parents=True, exist_ok=True); continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(i) as src, target.open('xb') as dst: shutil.copyfileobj(src,dst)
    root=destination/'click8000'
    all_hashes={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}
    require(all(all_hashes[k]==v for k,v in hashes.items()), 'Extracted bytes mismatch')
    return root, {'archive':str(archive),'archive_sha256':sha(archive),'members':len(entries),
                  'listed_files_verified':len(hashes),'unlisted_metadata_sha256':{k:all_hashes[k] for k in sorted(allowed)},
                  'all_file_sha256':all_hashes,'archive_code_executed':False}


def source_hashes():
    current={p.name:sha(p) for p in (ROOT/'src/srepair/model').glob('*.py')}
    for name,digest in current.items():
        frozen=subprocess.check_output(['git','show',SOURCE_COMMIT+':src/srepair/model/'+name],cwd=ROOT)
        require(hashlib.sha256(frozen).hexdigest()==digest, 'Model source differs from training commit: '+name)
    return current


def verify_inputs(audit,cfg,ids,val_ids,objects,index,cache):
    for split, admitted in [('train',ids),('val',val_ids)]:
        require(audit[split+'_ids']==admitted, 'Recorded split/order mismatch')
        require(all(index[x]['split']==split and index[x]['seen'] is True for x in admitted),'Invalid admitted split')
        names={'meta.json','points.npy','feat_vis.npy','gt_mask_instance.npy','prompt_vis_click.npy',
               'sim_prompt_click.npy' if split=='train' and cfg['source']=='sim' else 'raw_prompt_click_logit.npy'}
        if cfg['dino']=='pca64': names.add('dino_feat.npy')
        mapping=audit[split+'_files_sha256']
        require(set(mapping)=={'../status.json'} | {x+'/'+n for x in admitted for n in names}, 'Missing/extra input audit files')
        for relative,digest in mapping.items():
            path=previous.checked_path(objects,relative,set(admitted))
            if str(path) not in cache: cache[str(path)]=sha(path)
            require(cache[str(path)]==digest,'Original input hash mismatch: '+relative)


def verify_pca(folder,cfg,audit,ids,plan,subset,objects,cache):
    if cfg['dino']=='none':
        require(audit['pca'] is None and cfg['pca'] is None and not (folder/'pca.npz').exists(), 'Unexpected no-DINO PCA')
        return None
    pc=load(folder/'pca.json'); ref=plan['subsets'][subset]
    require(pc==audit['pca'] and pc['train_ids']==ids and pc['train_ids_sha256']==train_ids_sha256(ids)
            and pc['manifest_sha256']==audit['manifest_sha256'] and pc['pca_sha256']==sha(folder/'pca.npz')==ref['pca_sha256']
            and pc['source_pca_sha256']==ref['pca_sha256'] and pc['centered'] is True and pc['whiten'] is False
            and pc['feature_scale_visible_train_points']==ref['visible_train_points']
            and math.isclose(pc['feature_scale'],ref['feature_scale'],rel_tol=1e-12), 'Wrong train-only PCA/scale')
    with np.load(folder/'pca.npz',allow_pickle=False) as z:
        require(z['mean'].shape==(384,) and z['components'].shape==(64,384)
                and np.isfinite(z['mean']).all() and np.isfinite(z['components']).all(),'Invalid PCA arrays')
    # Fit provenance hashes are also matched to original admitted training features.
    for key,filename in [('dino_feat_sha256','dino_feat.npy'),('feat_vis_sha256','feat_vis.npy')]:
        if key in pc:
            require(set(pc[key])==set(ids),'PCA provenance object set mismatch')
            for oid,digest in pc[key].items():
                path=objects/oid/filename
                if str(path) not in cache: cache[str(path)]=sha(path)
                require(cache[str(path)]==digest,'PCA source feature mismatch')
    return pc


def audit_one(folder,arm,seed,root,objects,manifest,index,val_ids,subsets,plan,model_hashes,gt,cache,output):
    cfg,audit,result=[load(folder/f) for f in ('config.json','audit.json','results.json')]
    source,dino,subset=ARMS[arm]; ids=subsets['subsets'][subset]
    expected=dict(prompt_version='v2',protocol='click',source=source,representation='raw',dino=dino,
        backbone='pointnet2',head='direct',parameter_matched=False,seed=seed,steps=8000,batch_size=4,
        lr=.001,optimizer='adam',weight_decay=0.,bce_weight=1.,dice_weight=1.,points=2048,neighbors=16,
        binary_threshold=.5,output_thresholds=GRID,coverage_threshold=.1,transforms=['identity'],device='cpu',
        threads=4,log_every=500,pn_centroids=[256,64],pn_radii=[.2,.4],pn_neighbors=32)
    require(all(cfg.get(k)==v for k,v in expected.items()),'Training configuration mismatch: '+arm)
    require(set(cfg)==set(expected)|{'manifest','objects','output','train_ids','pca'},'Unreviewed training configuration field')
    require(load(root/'configs'/f'{arm}_seed{seed}.json')==cfg,'Launch/saved config mismatch')
    require((cfg['train_ids'] is None and subset=='p100') or (isinstance(cfg['train_ids'],dict)
            and set(cfg['train_ids'])=={'file','key'} and cfg['train_ids']['key']==subset),'Subset config mismatch')
    require(audit['subset_file_sha256']==(None if subset=='p100' else sha(ROOT/'data/splits/e7_subsets.json')),'Subset file hash mismatch')
    parameters=178689 if dino=='pca64' else 172545
    require(result['status']=='complete' and audit['updates']==8000 and audit['test_arrays_read'] is False
            and audit['parameters']==result['parameters']==parameters and audit['commit']==SOURCE_COMMIT
            and audit['working_tree_dirty'] is False and audit['model_code_sha256']==model_hashes
            and audit['manifest_sha256']==sha(manifest) and audit['train_ids_sha256']==train_ids_sha256(ids), 'Incomplete/provenance mismatch')
    require('resumed_from' not in audit and 'resumed_from' not in result,'Run is not fresh initialization')
    require(audit['source_counts']=={k:(32000 if k==source else 0) for k in ('real','sim','legacy')},'Source draw budget mismatch')
    trace=result['trace']
    require([r['step'] for r in trace]==list(range(500,8001,500))
            and all(math.isfinite(r['loss']) and math.isfinite(r['elapsed_seconds']) and r['elapsed_seconds']>0 for r in trace)
            and all(a['elapsed_seconds']<b['elapsed_seconds'] for a,b in zip(trace,trace[1:])),'Invalid full trace')
    verify_inputs(audit,cfg,ids,val_ids,objects,index,cache)
    schedule=previous.sample_schedule(seed,ids,objects,steps=8000)
    require(schedule==audit['sample_schedule_sha256'],'Fresh-seed sample schedule mismatch')
    pc=verify_pca(folder,cfg,audit,ids,plan,subset,objects,cache)
    state=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)
    require(state['format_version']==1 and state['config']==cfg and state['steps_completed']==8000
            and state['manifest_sha256']==sha(manifest) and state['train_ids_sha256']==train_ids_sha256(ids)
            and state['output_threshold']==result['output_threshold']
            and state['pca_sha256']==(pc['pca_sha256'] if pc else None)
            and state['dino_feature_scale']==(pc['feature_scale'] if pc else None),'Checkpoint provenance mismatch')
    require(all(torch.isfinite(t).all() for t in state['model'].values()),'Nonfinite checkpoint tensor')
    pred=folder/'val/identity'; exported=load(pred/'config.json'); saved=load(pred/'metrics.json')
    require(exported['format_version']==1 and exported['dtype']=='float32' and exported['point_order']=='points.npy'
            and exported['row_order']=='meta.json/instance_targets' and exported['config']==cfg
            and exported['checkpoint_sha256']==sha(folder/'checkpoint.pt') and exported['protocol']=='click'
            and exported['split']=='val' and exported['transform']=='identity' and exported['evaluation_source']=='real'
            and exported['threshold_selection']=='identity seen val only; frozen for all transforms/splits','Native export contract mismatch')
    require(set(exported['objects'])==set(val_ids)=={p.stem for p in pred.glob('*.npy')},'Validation export IDs differ')
    require([r['threshold'] for r in result['threshold_selection']]==GRID,'Threshold grid changed')
    probabilities={}; ph={}
    for oid,e in exported['objects'].items():
        p=np.load(pred/(oid+'.npy'),allow_pickle=False); ph[oid]=sha(pred/(oid+'.npy'))
        require(p.dtype==np.float32 and p.shape==tuple(e['shape'])==(len(e['targets']),2048)
                and np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and ph[oid]==e['sha256'] and e['seen'] is True,
                'Invalid native probability array')
        probabilities[oid]=p
    metrics.recorded_metrics(saved,exported,result)
    records,verified=metrics.verify_probability_gt(probabilities,gt,exported,saved,result,audit)
    name=f'{arm}__seed{seed}'; records_path=output/'records'/(name+'.json');write(records_path,records)
    files=['config.json','audit.json','results.json','checkpoint.pt','val/identity/config.json','val/identity/metrics.json']
    if pc: files+=['pca.npz','pca.json']
    evidence=dict(run_id=name,arm=arm,seed=seed,folder=str(folder),protocol='click',backbone='pointnet2',
        threshold=result['output_threshold'],output_threshold=result['output_threshold'],parameters=parameters,updates=8000,
        subset=subset,train_objects=len(ids),train_ids_sha256=train_ids_sha256(ids),sample_schedule_sha256=schedule,
        records_path=str(records_path),records_sha256=sha(records_path),checkpoint_sha256=sha(folder/'checkpoint.pt'),
        file_sha256={f:sha(folder/f) for f in files},prediction_sha256=ph,
        category_macro=aggregate_target_records(records)['category_macro'],independent_gt_recomputation=verified,
        elapsed_training_seconds=result['elapsed_seconds'],pca_sha256=pc['pca_sha256'] if pc else None,
        feature_scale=pc['feature_scale'] if pc else None,torch_version=audit['torch_version'],numpy_version=audit['numpy_version'],
        fresh_initialization_evidence='No resumed_from; full fresh-seed draw schedule and 8000-step trace match B trainer; not a retraining proof',
        checkpoint_loaded_weights_only=True,training_repeated=False)
    return records,evidence


def subset_records(runs,category=None,exclude=None):
    return {seed:[r for r in rows if (category is None or r['category']==category)
                  and (exclude is None or r['category']!=exclude)] for seed,rows in runs.items()}


def aggregate(data,resamples):
    require(set(data)==set(ARMS) and all(set(x)=={'0','1','2'} for x in data.values()),'Require all 15 runs')
    kwargs=dict(num_resamples=resamples,seed=BOOTSTRAP_SEED)
    groups={a:summarize_runs(r,**kwargs) for a,r in data.items()}
    pairs={a+'__minus__'+b:paired_comparison(data[a],data[b],**kwargs) for a,b in
        [('main_dino','no_dino'),('no_dino','sim_no_dino'),('e7_p050','e7_p025'),('main_dino','e7_p050'),('main_dino','e7_p025')]}
    categories=sorted({r['category'] for r in data['main_dino']['0']})
    bycat={c:paired_comparison(subset_records(data['main_dino'],category=c),subset_records(data['no_dino'],category=c),**kwargs) for c in categories}
    require('Mug' in categories,'Expected Mug category absent')
    nomug=paired_comparison(subset_records(data['main_dino'],exclude='Mug'),subset_records(data['no_dino'],exclude='Mug'),**kwargs)
    return groups,pairs,bycat,nomug


def report(out,summary):
    lines=['# Independent click8000 handoff audit','',
      'All 15 delivered checkpoints were loaded and replayed through unchanged B inference on 55 seen-validation objects (825 arrays). Original saved probabilities define the statistics; replay differences never replace them. No final-test arrays were read and no training was run.','',
      'This is a team post-hoc change from 4000 to 8000 updates after validation observations, not a prespecified budget decision or proof of saturation. All 15 runs report fresh random initialization, supported by the absence of resume provenance and exact fresh-seed sampling schedules. Training itself was not repeated; train_state.pt was not supplied or unpickled.','',
      '| Group | Seed 0/1/2 IoU (%) | Mean IoU (%) | Object CI (%) |','|---|---|---|---|']
    for a,g in summary['groups'].items():
        seeds=' / '.join(f"{g['seed_scores'][str(s)]['iou']*100:.2f}" for s in range(3)); ci=g['ci']['iou']
        lines.append(f"| {a} | {seeds} | {g['mean']['iou']*100:.2f} | {ci[0]*100:.2f}, {ci[1]*100:.2f} |")
    lines+=['','Targets are averaged within each object; seeds are averaged within each object before stratified object resampling; categories have equal weight. CIs condition on these six categories and three selected training seeds. They exclude model-selection and training-seed uncertainty. Repeated threshold and model selection on this same validation set makes these descriptive development estimates.','',
            '| Paired difference | IoU difference (percentage points) | 95% paired CI |','|---|---|---|']
    for name,g in summary['comparisons'].items():
        lo,hi=g['paired_ci']['iou'];lines.append(f"| {name} | {100*g['mean']['iou']:.2f} | {100*lo:.2f}, {100*hi:.2f} |")
    lines+=['','| DINO minus no-DINO | IoU difference (pp) | 95% paired CI |','|---|---|---|']
    for c,g in {**summary['dino_by_category'],'All except Mug':summary['dino_without_mug']}.items():
        lo,hi=g['paired_ci']['iou'];lines.append(f"| {c} | {100*g['mean']['iou']:.2f} | {100*lo:.2f}, {100*hi:.2f} |")
    lines+=['','Category and no-Mug analyses are post-hoc diagnostics without multiplicity correction. No-Mug removes Mug before aggregation and retains equal weights for the remaining categories.','',
      '| Run | Threshold | Max probability error | Changed frozen-mask bits | IoU replay delta |','|---|---|---|---|---|']
    for r in summary['runs']:
        q=r['replay'];lines.append(f"| {r['run_id']} | {r['threshold']} | {q['max_absolute_probability_error']:.9g} | {q['frozen_threshold_mask_changes']} | {q['category_macro_delta']['iou']:.9g} |")
    lines+=['','PCA hashes are bound to the prior independently checked train-only PCA artifacts: p025/p050 use A subset artifacts; p100 uses the historical B full-train PCA, not the alternate A p100 file. The exact fixed seven-threshold grid and original tie rule were independently rechecked against validation GT.','',
       'The 8000-vs-8000 real/DINO/sim comparisons have matched optimizer budgets. They do not replace the historical 4000-vs-4000 backbone comparison. Runtime and same-host claims in the supplied README are reported provenance, not an independent training reproduction.','']
    (out/'REPORT.md').write_text('\n'.join(lines))


def run(args):
    out=args.output.resolve();require(not out.exists(),'Output must be new');out.mkdir(parents=True)
    for name in ('logs','records','replay'): (out/name).mkdir()
    status={'study_complete':False,'expected_full_runs':15,'completed_full_runs':0,'test_arrays_read':False}
    write(out/'status.json',status)
    root,extraction=safe_extract(args.archive.resolve(),args.extract.resolve());write(out/'archive_verification.json',extraction)
    require({str(p.parent.relative_to(root/'runs')) for p in (root/'runs').glob('*/*/checkpoint.pt')}==EXPECTED,'15-run registry mismatch')
    objects=args.objects.resolve();manifest=args.manifest.resolve();rows=read_manifest(manifest);index={r['object_id']:r for r in rows}
    val_ids=sorted(r['object_id'] for r in rows if r['split']=='val' and r['seen'] is True)
    subsets=load(ROOT/'data/splits/e7_subsets.json');rebuilt=build(load(manifest),subsets['seed'])
    require(all(subsets[k]==v for k,v in rebuilt.items()) and subsets['manifest_sha256']==sha(manifest),'Nested train subset reconstruction mismatch')
    plan=load(args.pca_reference_plan);require(plan['manifest_sha256']==sha(manifest),'PCA reference manifest mismatch')
    for key,count in [('p025',74),('p050',145),('p100',290)]:
        require(len(subsets['subsets'][key])==count and subsets['subsets'][key]==plan['subsets'][key]['train_ids'],'PCA reference subset mismatch')
    model_hashes=source_hashes();gt=previous.load_click_gt(objects,rows,val_ids);gt['manifest_sha256']=sha(manifest)
    data={a:{} for a in ARMS};runs=[];cache={}
    # Finish original artifact/GT checks before invoking any checkpoint.
    for arm in ARMS:
        for seed in range(3):
            folder=root/'runs'/arm/f'seed{seed}'
            rec,ev=audit_one(folder,arm,seed,root,objects,manifest,index,val_ids,subsets,plan,model_hashes,gt,cache,out)
            data[arm][str(seed)]=rec;runs.append(ev);print('Artifact/GT verified: '+ev['run_id'],flush=True)
    write(out/'artifact_audit.json',{'study_complete':False,'runs':runs,'all_original_artifacts_verified':True})
    for ev in runs:
        ev['replay']=previous.replay_run(Path(ev['folder']),ev['run_id'],objects,manifest,gt,data[ev['arm']][str(ev['seed'])],out)
        status['completed_full_runs']+=1;write(out/'status.json',status)
        print('Replay complete: '+ev['run_id'],flush=True)
    groups,pairs,bycat,nomug=aggregate(data,args.bootstrap)
    require(source_hashes()==model_hashes,'Model sources changed during replay')
    require(sha(args.archive)==extraction['archive_sha256'],'Archive changed during audit')
    for relative,digest in extraction['all_file_sha256'].items():require(sha(root/relative)==digest,'Original handoff modified')
    for path,digest in cache.items(): require(sha(path)==digest,'Input data changed during audit')
    summary={**status,'schema':'c_click8000_independent_audit_v1','study_complete':True,
       'created_utc':datetime.now(timezone.utc).isoformat(),'completed_full_runs':15,
       'all_fifteen_checkpoints_replayed':True,'replayed_arrays':sum(r['replay']['objects'] for r in runs),
       'archive_sha256':extraction['archive_sha256'],'archive_verification':str(out/'archive_verification.json'),
       'source_commit':SOURCE_COMMIT,'model_code_sha256':model_hashes,'pca_reference_plan_sha256':sha(args.pca_reference_plan),
       'unique_input_files_verified':len(cache),'manifest_sha256':sha(manifest),'runs':runs,'groups':groups,
       'comparisons':pairs,'dino_by_category':bycat,'dino_without_mug':nomug,
       'statistics_source':'original delivered probabilities, not replayed probabilities',
       'posthoc_budget_change':True,'saturation_established':False,'training_repeated':False,
       'train_state_supplied':False,'final_test_arrays_read':False}
    write(out/'audit.json',summary);report(out,summary);write(out/'status.json',{**status,'study_complete':True})
    previous.csv_file(out/'runs.csv',[{k:r[k] for k in ('run_id','arm','seed','threshold','updates','train_objects','parameters')}|
        {'iou':r['category_macro']['iou'],'max_probability_error':r['replay']['max_absolute_probability_error'],
         'mask_changes':r['replay']['frozen_threshold_mask_changes']} for r in runs])
    print(json.dumps({'study_complete':True,'runs':15,'arrays':summary['replayed_arrays'],'output':str(out)}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','extract','output','objects','manifest','pca-reference-plan'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--bootstrap',type=int,default=5000);args=p.parse_args();require(args.bootstrap>0,'Invalid bootstrap count')
    try: run(args)
    except Exception as exc:
        if args.output.exists():write(args.output/'FAILURE.json',{'error':str(exc),'study_complete':False,'test_arrays_read':False})
        raise
if __name__=='__main__':main()
