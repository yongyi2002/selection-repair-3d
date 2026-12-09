#!/usr/bin/env python3
"""Independent 30-run B E1/E2-controls audit and unchanged full-transform replay.

Only admitted train/seen-val input files are opened. Saved identity probabilities
are rescored independently. Every registered transform is actually replayed;
only identity has supplied per-point originals for an old/new array comparison.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import random
import shutil
import stat
import subprocess
import sys
import zipfile
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import audit_c_e7_results as replay
import analyze_c_e6_comparison as metrics
from srepair.model.data import read_manifest
from srepair.preprocess.e7_subsets import train_ids_sha256
from srepair.eval.stats import summarize_runs, aggregate_target_records
load,sha,require,write=replay.load,replay.sha,replay.require,replay.write
SOURCE_COMMIT='79dfa29c3fe0a70264bc7b2e05655af07e53d8be'
TRANSFORMS=['identity','center_0.8','power_0.5','power_2','temperature_0.5','temperature_2','local_noise','missed_patch','extra_patch']
ARMS={'binary':('E1','binary','none',False,11937),'rank':('E1','rank','none',False,11937),
      'augment':('E1','augment','none',False,11937),
      'c_parameter_matched':('E2','raw','none',True,15045),'d_shuffled':('E2','raw','shuffled',False,15009)}
EXPECTED={f'{e}/{p}/{a}/seed{s}' for a,(e,*_) in ARMS.items() for p in ('text','click') for s in range(3)}
HASH_FILE='FILES_SHA256_e1e2_controls.json'
PCA_SHA='4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913'
GRID=[.1,.2,.3,.4,.5,.6,.7]


def safe_member(name):
    p=PurePosixPath(name)
    require(not p.is_absolute() and '\\' not in name and p.parts and
        all(x not in ('.','..','') for x in name.rstrip('/').split('/')) and
        (p.parts[0] in ('E1','E2') or name==HASH_FILE),'Unsafe archive path')
    return p


def extract(archive,destination):
    require(not destination.exists(),'Extraction output must be new')
    with zipfile.ZipFile(archive) as z:
        entries=z.infolist();names=[i.filename for i in entries]
        require(len(entries)<=5000 and len(names)==len(set(names)) and sum(i.file_size for i in entries)<400_000_000,'Unexpected archive size/duplicates')
        for i in entries:
            safe_member(i.filename)
            require(stat.S_IFMT(i.external_attr>>16) in (0,stat.S_IFREG,stat.S_IFDIR) and not i.flag_bits&1,'Links/special/encrypted archive rejected')
        hashes=json.loads(z.read(HASH_FILE));actual={i.filename for i in entries if not i.is_dir()}
        require(isinstance(hashes,dict) and set(hashes)==actual-{HASH_FILE},'Unlisted or missing original artifact')
        for name,h in hashes.items():
            safe_member(name);require(hashlib.sha256(z.read(name)).hexdigest()==h,'Archive SHA mismatch: '+name)
        destination.mkdir(parents=True)
        for i in entries:
            target=destination.joinpath(*safe_member(i.filename).parts)
            if i.is_dir():target.mkdir(parents=True,exist_ok=True);continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(i) as src,target.open('xb') as dst:shutil.copyfileobj(src,dst)
    evidence={'archive':str(archive),'archive_sha256':sha(archive),'listed_files_verified':len(hashes),
      'members':len(entries),'all_file_sha256':{name:sha(destination/name) for name in sorted(actual)},'archive_code_executed':False}
    write(destination/'extraction_receipt.json',evidence)
    return evidence


def verify_extraction(archive,root):
    receipt=load(root/'extraction_receipt.json');require(receipt['archive_sha256']==sha(archive),'Archive changed after extraction')
    require({str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}==set(receipt['all_file_sha256'])|{'extraction_receipt.json'},'Extracted file registry changed')
    for name,h in receipt['all_file_sha256'].items():
        safe_member(name);require(not (root/name).is_symlink() and sha(root/name)==h,'Original extracted artifact changed')
    # Rebind receipt to the supplied ZIP rather than trusting a mutable receipt.
    with zipfile.ZipFile(archive) as z:
        original=json.loads(z.read(HASH_FILE))
        require(all(receipt['all_file_sha256'].get(k)==h for k,h in original.items())
                and receipt['all_file_sha256'][HASH_FILE]==hashlib.sha256(z.read(HASH_FILE)).hexdigest(), 'Extraction receipt disagrees with archive')
    return receipt


def model_hashes():
    values={p.name:sha(p) for p in (ROOT/'src/srepair/model').glob('*.py')}
    for name,h in values.items():
        content=subprocess.check_output(['git','show',SOURCE_COMMIT+':src/srepair/model/'+name],cwd=ROOT)
        require(hashlib.sha256(content).hexdigest()==h,'Model source differs from frozen79dfa29: '+name)
    return values


def schedule_hash(seed,ids,objects,protocol):
    key='set_targets' if protocol=='text' else 'instance_targets';counts={}
    for oid in ids:
        m=load(objects/oid/'meta.json');require(m['split']=='train' and m['seen'] is True,'Nontrain scheduling metadata')
        counts[oid]=len(m[key])
    rng=random.Random(seed);h=hashlib.sha256()
    for _ in range(4000):
        batch=[]
        for _ in range(4):
            oid=rng.choice(ids);batch.append([oid,rng.choice(range(counts[oid]))])
        h.update(json.dumps(batch,separators=(',',':')).encode())
    return h.hexdigest()


def inputs(audit,cfg,train,val,objects,index,cache):
    for split,ids in [('train',train),('val',val)]:
        require(audit[split+'_ids']==ids and all(index[o]['split']==split and index[o]['seen'] is True for o in ids),'Split identity mismatch')
        names={'meta.json','points.npy','feat_vis.npy','raw_prompt_'+cfg['protocol']+'_logit.npy',
               'gt_mask_set.npy' if cfg['protocol']=='text' else 'gt_mask_instance.npy'}
        if cfg['protocol']=='click':names.add('prompt_vis_click.npy')
        if cfg['dino']!='none':names.add('dino_feat.npy')
        recorded=audit[split+'_files_sha256']
        require(set(recorded)=={'../status.json'}|{o+'/'+n for o in ids for n in names},'Input hash registry incomplete/extra')
        for rel,h in recorded.items():
            path=replay.checked_path(objects,rel,set(ids));key=str(path)
            if key not in cache:cache[key]=sha(path)
            require(cache[key]==h,'Original train/val input hash mismatch: '+rel)


def pca_state(folder,cfg,audit,train,manifest,objects,cache):
    if cfg['dino']=='none':
        require(audit['pca'] is None and not (folder/'pca.npz').exists(),'Unexpected PCA');return None
    p=load(folder/'pca.json');require(p==audit['pca'] and p['train_ids']==train and p['train_ids_sha256']==train_ids_sha256(train)
       and p['manifest_sha256']==sha(manifest) and p['pca_sha256']==sha(folder/'pca.npz')==PCA_SHA
       and p['centered'] is True and p['whiten'] is False and p['feature_scale_visible_train_points']==472352
       and math.isclose(p['feature_scale'],10.693102285014964,rel_tol=1e-12),'PCA/train-only scale mismatch')
    with np.load(folder/'pca.npz',allow_pickle=False) as arr:
        require(arr['mean'].shape==(384,) and arr['components'].shape==(64,384)
                and np.isfinite(arr['mean']).all() and np.isfinite(arr['components']).all(),'Bad PCA tensors')
    for key,filename in [('dino_feat_sha256','dino_feat.npy'),('feat_vis_sha256','feat_vis.npy')]:
        require(set(p[key])==set(train),'PCA original IDs mismatch')
        for oid,h in p[key].items():
            path=objects/oid/filename
            if str(path) not in cache:cache[str(path)]=sha(path)
            require(cache[str(path)]==h,'PCA original feature hash mismatch')
    return p


def audit_one(folder,arm,protocol,seed,objects,manifest,index,train,val,code,gt,cache,out):
    cfg,audit,result=[load(folder/f) for f in ('config.json','audit.json','results.json')]
    experiment,representation,dino,matched,parameters=ARMS[arm]
    conditions=TRANSFORMS if experiment=='E1' else ['identity']
    expected=dict(prompt_version='v2',protocol=protocol,source='real',representation=representation,dino=dino,
        backbone='small',head='direct',parameter_matched=matched,seed=seed,steps=4000,batch_size=4,lr=.001,
        optimizer='adam',weight_decay=0.,bce_weight=1.,dice_weight=1.,points=2048,neighbors=16,binary_threshold=.5,
        output_thresholds=GRID,coverage_threshold=.1,transforms=conditions,train_ids=None,pca=None,device='cpu',
        threads=4,log_every=1000,pn_centroids=[256,64],pn_radii=[.2,.4],pn_neighbors=32)
    require(set(cfg)==set(expected)|{'objects','manifest','output'} and all(cfg.get(k)==v for k,v in expected.items()),'Training config mismatch')
    require(audit['commit']==SOURCE_COMMIT and audit['model_code_sha256']==code and audit['test_arrays_read'] is False
        and audit['updates']==4000 and audit['parameters']==result['parameters']==parameters and result['status']=='complete'
        and audit['manifest_sha256']==sha(manifest) and audit['train_ids_sha256']==train_ids_sha256(train)
        and audit['subset_file_sha256'] is None and audit['source_counts']=={'real':16000,'sim':0,'legacy':0},'Run completion/source mismatch')
    require('resumed_from' not in audit and 'resumed_from' not in result,'Unexpected resumed run')
    require([r['step'] for r in result['trace']]==[1000,2000,3000,4000]
            and all(math.isfinite(r['loss']) and r['elapsed_seconds']>0 for r in result['trace']),'Invalid trace')
    inputs(audit,cfg,train,val,objects,index,cache)
    schedule=schedule_hash(seed,train,objects,protocol);require(schedule==audit['sample_schedule_sha256'],'Fresh-seed schedule mismatch')
    pc=pca_state(folder,cfg,audit,train,manifest,objects,cache)
    state=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)
    require(state['format_version']==1 and state['config']==cfg and state['steps_completed']==4000
        and state['manifest_sha256']==sha(manifest) and state['train_ids_sha256']==train_ids_sha256(train)
        and state['output_threshold']==result['output_threshold'] and state['pca_sha256']==(pc['pca_sha256'] if pc else None)
        and state['dino_feature_scale']==(pc['feature_scale'] if pc else None),'Checkpoint state binding mismatch')
    require(all(torch.isfinite(x).all() for x in state['model'].values()),'Nonfinite checkpoint')
    pred=folder/'val/identity';exported=load(pred/'config.json');saved=load(pred/'metrics.json')
    require(exported['config']==cfg and exported['checkpoint_sha256']==sha(folder/'checkpoint.pt')
        and exported['format_version']==1 and exported['dtype']=='float32' and exported['point_order']=='points.npy'
        and exported['row_order']=='meta.json/'+('set_targets' if protocol=='text' else 'instance_targets')
        and exported['protocol']==protocol and exported['split']=='val' and exported['transform']=='identity'
        and exported['evaluation_source']=='real' and exported['threshold_selection']=='identity seen val only; frozen for all transforms/splits', 'Wrong native export')
    require(set(exported['objects'])==set(val)=={p.stem for p in pred.glob('*.npy')}
       and set(result['evaluation'])==set(conditions) and [r['threshold'] for r in result['threshold_selection']]==GRID,'Wrong object/condition/threshold registry')
    arrays={};hashes={}
    for oid,e in exported['objects'].items():
        p=pred/(oid+'.npy');a=np.load(p,allow_pickle=False);hashes[oid]=sha(p)
        require(a.dtype==np.float32 and a.shape==tuple(e['shape'])==(len(e['targets']),2048) and e['seen'] is True
            and np.isfinite(a).all() and ((a>=0)&(a<=1)).all() and hashes[oid]==e['sha256'],'Bad original probability')
        arrays[oid]=a
    metrics.recorded_metrics(saved,exported,result)
    records,gt_audit=metrics.verify_probability_gt(arrays,gt,exported,saved,result,audit)
    name=f'{experiment}__{protocol}__{arm}__seed{seed}';path=out/'records'/(name+'.json');write(path,records)
    files=['config.json','audit.json','results.json','checkpoint.pt','val/identity/config.json','val/identity/metrics.json']
    if pc:files+=['pca.npz','pca.json']
    evidence={'run_id':name,'experiment':experiment,'protocol':protocol,'arm':arm,'seed':seed,'folder':str(folder),
        'output_threshold':result['output_threshold'],'parameters':parameters,'updates':4000,'conditions':conditions,
        'representation':representation,'dino':dino,'parameter_matched':matched,'checkpoint_sha256':sha(folder/'checkpoint.pt'),
        'file_sha256':{f:sha(folder/f) for f in files},'prediction_sha256':hashes,'sample_schedule_sha256':schedule,
        'records_path':str(path),'records_sha256':sha(path),'category_macro':aggregate_target_records(records)['category_macro'],
        'independent_gt_recomputation':gt_audit,'reported_working_tree_dirty':audit['working_tree_dirty'],
        'checkpoint_loaded_weights_only':True,'training_repeated':False,'pca_sha256':pc['pca_sha256'] if pc else None,
        'elapsed_training_seconds':result['elapsed_seconds']}
    return records,evidence


def check_replay_conditions(folder,out,ev,gt):
    destination=out/'replay'/ev['run_id'];results=load(destination/'results.json')
    require(set(results)==set(ev['conditions'])=={p.name for p in (destination/'val').iterdir() if p.is_dir()},'Replay omitted checkpoint-registered condition')
    counts={}
    for c in ev['conditions']:
        base=destination/'val'/c;export=load(base/'config.json')
        require(export['transform']==c and export['output_threshold']==ev['output_threshold']
          and export['checkpoint_sha256']==ev['checkpoint_sha256'] and export['config']['transforms']==ev['conditions']
          and set(export['objects'])==set(gt['objects'])=={p.stem for p in base.glob('*.npy')},'Replay condition/threshold/population mismatch')
        for oid,g in gt['objects'].items():
            e=export['objects'][oid];require(e['category']==g['category'] and e['targets']==g['targets']
                and e['seen'] is True and e['shape']==[len(g['targets']),2048] and e['sha256']==sha(base/(oid+'.npy')),
                'Replay condition target order/hash mismatch')
        counts[c]=len(export['objects'])
    return {'registered_conditions_replayed':ev['conditions'],'arrays_per_condition':counts,
            'all_original_checkpoint_transforms_preserved':True,'old_new_probability_comparison_conditions':['identity'],
            'other_conditions_note':'Fresh replay output only: archive supplies no per-point original arrays outside identity; no matched-baseline claim.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('archive','extract'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--extract-only',action='store_true')
    for n in ('objects','manifest','output'):p.add_argument('--'+n,type=Path)
    args=p.parse_args();args.archive=args.archive.resolve();args.extract=args.extract.resolve()
    ev=verify_extraction(args.archive,args.extract) if args.extract.exists() else extract(args.archive,args.extract)
    if args.extract_only:print(json.dumps({'extracted':str(args.extract),'files':ev['listed_files_verified']}));return
    require(all(getattr(args,n) is not None for n in ('objects','manifest','output')),'Full audit needs objects/manifest/output')
    out=args.output.resolve();require(not out.exists(),'Audit output must be new');out.mkdir(parents=True)
    for n in ('records','logs','replay'):(out/n).mkdir()
    write(out/'archive_verification.json',ev);status={'study_complete':False,'expected_full_runs':30,'completed_full_runs':0,'test_arrays_read':False};write(out/'status.json',status)
    try:
        require({str(p.parent.relative_to(args.extract)) for p in args.extract.glob('*/*/*/*/checkpoint.pt')}==EXPECTED,'Full 30-run registry mismatch')
        objects=args.objects.resolve();manifest=args.manifest.resolve();rows=read_manifest(manifest);index={r['object_id']:r for r in rows}
        train=sorted(r['object_id'] for r in rows if r['split']=='train' and r['seen'] is True)
        val=sorted(r['object_id'] for r in rows if r['split']=='val' and r['seen'] is True)
        require(len(train)==290 and len(val)==55,'Unexpected train/seen-val count')
        gt=metrics.load_validation_gt(objects,manifest,val);code=model_hashes();cache={};runs=[];data={p:{a:{} for a in ARMS} for p in ('text','click')}
        for protocol in ('text','click'):
            for arm,(experiment,*_) in ARMS.items():
                for seed in range(3):
                    folder=args.extract/experiment/protocol/arm/f'seed{seed}'
                    records,item=audit_one(folder,arm,protocol,seed,objects,manifest,index,train,val,code,gt[protocol],cache,out)
                    data[protocol][arm][str(seed)]=records;runs.append(item);print('Artifact/GT verified: '+item['run_id'],flush=True)
        write(out/'artifact_audit.json',{'study_complete':False,'all_original_artifacts_verified':True,'runs':runs})
        for item in runs:
            item['replay']=replay.replay_run(Path(item['folder']),item['run_id'],objects,manifest,gt[item['protocol']],data[item['protocol']][item['arm']][str(item['seed'])],out)
            item['full_transform_replay']=check_replay_conditions(Path(item['folder']),out,item,gt[item['protocol']])
            status['completed_full_runs']+=1;write(out/'status.json',status);print('Replay complete: '+item['run_id'],flush=True)
        groups={p:{a:summarize_runs(records,num_resamples=5000,seed=20261126) for a,records in arms.items()} for p,arms in data.items()}
        require(model_hashes()==code,'B source changed during replay');verify_extraction(args.archive,args.extract)
        for path,h in cache.items():require(sha(path)==h,'Original input changed during audit')
        summary={**status,'study_complete':True,'schema':'c_controls_independent_audit_v1','source_commit':SOURCE_COMMIT,
            'created_utc':datetime.now(timezone.utc).isoformat(),'runs':runs,'groups':groups,'archive_sha256':ev['archive_sha256'],
            'model_code_sha256':code,'unique_input_files_verified':len(cache),'manifest_sha256':sha(manifest),
            'all_thirty_checkpoints_replayed':True,'identity_arrays_compared':sum(r['replay']['objects'] for r in runs),
            'total_registered_replay_arrays':sum(sum(r['full_transform_replay']['arrays_per_condition'].values()) for r in runs),
            'statistics_source':'Delivered identity probabilities, independently rescored against seen-val GT',
            'final_test_arrays_read':False,'training_repeated':False,
            'limitations':['Validation-selected thresholds and repeatedly observed development population; not final-test generalization.',
               'E1 all nine original checkpoint transforms replayed, but only identity per-point original arrays are supplied for old/new comparison.',
               'Matched raw-trained transformed baselines are not invented; these controls alone do not establish paired E1 robustness gains.',
               'Parameter-matched no-DINO has 15045 parameters versus DINO 15009 (36 more), a near match rather than exact equality.',
               'Shuffled DINO preserves trained shuffle mechanism and train-only PCA; no checkpoint configuration is changed.']}
        write(out/'audit.json',summary);write(out/'status.json',{**status,'study_complete':True})
        lines=['# Independent E1/E2 controls audit','','All 30 delivered checkpoints and all original checkpoint-registered transformations were replayed using unchanged B 79dfa29 code. No training or final-test data access occurred. Identity statistics below come from original supplied probabilities and independent GT rescoring.','',
           '| Protocol | Control | Three-seed mean IoU (%) | Object 95% CI (%) |','|---|---|---:|---|']
        for protocol,arms in groups.items():
            for a,g in arms.items():lo,hi=g['ci']['iou'];lines.append(f"| {protocol} | {a} | {100*g['mean']['iou']:.2f} | {100*lo:.2f}, {100*hi:.2f} |")
        lines+=['',f"Compared {summary['identity_arrays_compared']} identity arrays against originals; produced {summary['total_registered_replay_arrays']} arrays across every registered condition.",'',
            '| Run | Threshold | Max probability error | Frozen-mask differences | IoU replay delta |','|---|---|---:|---:|---:|']
        for r in runs:q=r['replay'];lines.append(f"| {r['run_id']} | {r['output_threshold']} | {q['max_absolute_probability_error']:.9g} | {q['frozen_threshold_mask_changes']} | {q['category_macro_delta']['iou']:.9g} |")
        lines+=['',*['- '+x for x in summary['limitations']],'- Bootstrap averages targets within objects and fixed seeds within objects first; resamples objects within categories, retaining equal category weights. Intervals exclude model-selection and seed-sampling uncertainty.','']
        (out/'REPORT.md').write_text('\n'.join(lines));print(json.dumps({'complete':True,'runs':30,'output':str(out)}),flush=True)
    except Exception as exc:write(out/'FAILURE.json',{'study_complete':False,'error':str(exc),'test_arrays_read':False});raise
if __name__=='__main__':main()
