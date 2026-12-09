#!/usr/bin/env python3
"""Audit original E1/raw six checkpoints, all nine conditions, and matched controls.

Reuses the completed controls validator under an explicit raw control specification.
No B source/checkpoint configuration is changed. All model inference is the original
79dfa29 B CLI; statistics are seen-validation development evidence only.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path,PurePosixPath
import shutil
import stat
import sys
import zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import audit_c_controls as controls
import audit_c_e7_results as helper
import analyze_c_e6_comparison as metrics
from srepair.model.data import read_manifest
from srepair.eval.stats import summarize_runs,paired_comparison,aggregate_target_records
from srepair.eval.replay_b_reference import compare_arrays
load,sha,require,write=helper.load,helper.sha,helper.require,helper.write
HASH='FILES_SHA256_e1_raw.json'
EXPECTED={f'E1/{p}/raw/seed{k}' for p in ('text','click') for k in range(3)}


def member(name):
    p=PurePosixPath(name)
    require(not p.is_absolute() and '\\' not in name and p.parts and (p.parts[0]=='E1' or name==HASH)
            and all(v not in ('.','..','') for v in name.rstrip('/').split('/')),'Unsafe raw ZIP path')
    return p


def extract(archive,destination):
    require(not destination.exists(),'Extraction destination must be new')
    with zipfile.ZipFile(archive) as z:
        entries=z.infolist();names=[i.filename for i in entries]
        require(len(entries)<5000 and len(names)==len(set(names)) and sum(i.file_size for i in entries)<300_000_000,'Unexpected ZIP registry/size')
        for i in entries:member(i.filename);require(stat.S_IFMT(i.external_attr>>16) in (0,stat.S_IFREG,stat.S_IFDIR) and not i.flag_bits&1,'Unsafe ZIP member type')
        hashes=json.loads(z.read(HASH));actual={i.filename for i in entries if not i.is_dir()}
        require(set(hashes)==actual-{HASH},'Unlisted original file')
        for n,h in hashes.items():member(n);require(hashlib.sha256(z.read(n)).hexdigest()==h,'ZIP SHA mismatch')
        destination.mkdir(parents=True)
        for i in entries:
            p=destination.joinpath(*member(i.filename).parts)
            if i.is_dir():p.mkdir(parents=True,exist_ok=True);continue
            p.parent.mkdir(parents=True,exist_ok=True)
            with z.open(i) as a,p.open('xb') as b:shutil.copyfileobj(a,b)
    receipt={'archive':str(archive),'archive_sha256':sha(archive),'listed_files_verified':len(hashes),
      'all_file_sha256':{n:sha(destination/n) for n in sorted(actual)},'archive_code_executed':False}
    write(destination/'extraction_receipt.json',receipt);return receipt


def verify_extraction(archive,destination):
    e=load(destination/'extraction_receipt.json');require(e['archive_sha256']==sha(archive),'Archive changed')
    require({str(p.relative_to(destination)) for p in destination.rglob('*') if p.is_file()}==set(e['all_file_sha256'])|{'extraction_receipt.json'},'Extracted registry changed')
    with zipfile.ZipFile(archive) as z:
        for n,h in e['all_file_sha256'].items():
            member(n);require(not (destination/n).is_symlink() and sha(destination/n)==h==hashlib.sha256(z.read(n)).hexdigest(),'Original artifact changed')
    return e


def audit_raw(*args):
    """Extend only this process's validator registry, then restore it; no model edits."""
    original=controls.ARMS
    require('raw' not in original,'Unexpected preexisting raw validator specification')
    try:
        controls.ARMS={**original,'raw':('E1','raw','none',False,11937)}
        return controls.audit_one(*args)
    finally:controls.ARMS=original


def frozen_gt(folder,condition,gt,threshold,checkpoint_sha,original_cfg):
    """Fixed-threshold rescoring only; never reselect on perturbed conditions."""
    export=load(folder/'config.json');saved=load(folder/'metrics.json')
    require(export['format_version']==1 and export['protocol']==gt['protocol'] and export['split']=='val'
       and export['transform']==condition and export['evaluation_source']=='real' and export['output_threshold']==threshold
       and export['checkpoint_sha256']==checkpoint_sha and export['point_order']=='points.npy'
       and export['row_order']=='meta.json/'+('set_targets' if gt['protocol']=='text' else 'instance_targets')
       and export['dtype']=='float32','Condition export binding mismatch')
    relocation={'objects','manifest','output','device'}
    require({k:v for k,v in export['config'].items() if k not in relocation}=={k:v for k,v in original_cfg.items() if k not in relocation},'Condition altered model semantics')
    require(set(export['objects'])==set(gt['objects'])=={p.stem for p in folder.glob('*.npy')},'Condition object set mismatch')
    recorded,_=metrics.recorded_metrics(saved,export,{'evaluation':{'identity':saved}})
    bykey={(r['object_id'],r['target_id']):r['metrics'] for r in recorded};rows=[];probs={};array_hashes={};max_error=0.
    for oid,g in gt['objects'].items():
        e=export['objects'][oid];p=folder/(oid+'.npy');value=np.load(p,allow_pickle=False);array_hashes[oid]=sha(p)
        require(e['targets']==g['targets'] and e['category']==g['category'] and e['seen'] is True and e['sha256']==array_hashes[oid]
           and value.shape==tuple(e['shape'])==g['mask'].shape and value.dtype==np.float32
           and np.isfinite(value).all() and ((value>=0)&(value<=1)).all(),'Condition point/target/probability mismatch')
        probs[oid]=value
        for i,v in enumerate(metrics.numpy_binary_metrics(value,g['mask'],threshold)):
            numbers=dict(zip(helper.METRICS,v.tolist()));max_error=max(max_error,*(abs(numbers[k]-bykey[oid,i][k]) for k in numbers))
            rows.append({'object_id':oid,'category':g['category'],'target_id':i,'metrics':numbers})
    require(max_error<=1e-12,'Frozen condition GT metrics disagree')
    return rows,probs,{'condition':condition,'threshold':threshold,'threshold_refitted':False,'gt_recomputed':True,
        'max_target_metric_error':max_error,'prediction_sha256':array_hashes,'config_sha256':sha(folder/'config.json'),
        'metrics_sha256':sha(folder/'metrics.json'),'category_macro':aggregate_target_records(rows)['category_macro']}


def all_condition_replay(item,gt,out):
    original=Path(item['folder']);new=out/'replay'/item['run_id'];cfg=load(original/'config.json');evidence={};records={}
    require(set(load(new/'results.json'))==set(cfg['transforms'])==set(controls.TRANSFORMS),'Missing original transform replay')
    for c in controls.TRANSFORMS:
        old_rows,a,old_info=frozen_gt(original/'val'/c,c,gt,item['output_threshold'],item['checkpoint_sha256'],cfg)
        new_rows,b,new_info=frozen_gt(new/'val'/c,c,gt,item['output_threshold'],item['checkpoint_sha256'],cfg)
        differences=[{'object_id':oid,**compare_arrays(a[oid],b[oid],item['output_threshold']),
          'file_bytes_equal':old_info['prediction_sha256'][oid]==new_info['prediction_sha256'][oid]} for oid in sorted(a)]
        x,y=aggregate_target_records(old_rows),aggregate_target_records(new_rows)
        evidence[c]={'original_gt_audit':old_info,'replay_gt_audit':new_info,'arrays':differences,
            'max_probability_error':max(v['max_absolute_error'] for v in differences),'byte_equal_arrays':sum(v['file_bytes_equal'] for v in differences),
            'frozen_mask_changes':sum(v['frozen_threshold_mask_differences'] for v in differences),
            'category_macro_delta':{m:y['category_macro'][m]-x['category_macro'][m] for m in helper.METRICS}}
        records[c]=new_rows
        write(out/'records'/(item['run_id']+'__'+c+'.json'),{'original':old_rows,'replay':new_rows})
    return records,evidence


def paired_controls(audit_path,raw_data,gt,out):
    """Compare raw and all E1 representations at the same actual input condition."""
    a=load(audit_path);require(a['schema']=='c_controls_independent_audit_v1' and a['study_complete'] is True
       and a['all_thirty_checkpoints_replayed'] is True and a['completed_full_runs']==30 and a['test_arrays_read'] is False
       and a['source_commit']==controls.SOURCE_COMMIT,'Require completed controls audit')
    result={};provenance=[]
    for protocol in ('text','click'):
        per_condition={c:{'raw':raw_data[protocol][c]} for c in controls.TRANSFORMS}
        for arm in ('binary','rank','augment'):
            selected=sorted([r for r in a['runs'] if r['experiment']=='E1' and r['protocol']==protocol and r['arm']==arm],key=lambda r:r['seed'])
            require(len(selected)==3 and [r['seed'] for r in selected]==[0,1,2],'Missing E1 controls seeds')
            for row in selected:
                original=Path(row['folder']);cfg=load(original/'config.json')
                require(cfg['transforms']==controls.TRANSFORMS,'E1 control must keep all conditions')
                for name,h in row['file_sha256'].items():require(sha(original/name)==h,'Control artifact changed since audit')
                native=audit_path.parent/'replay'/row['run_id']
                audit=load(native/'audit.json');require(audit['files_sha256']==load(original/'audit.json')['val_files_sha256']
                    and audit['threshold_refitted'] is False and audit['pca_refitted'] is False,'Control replay input/refit mismatch')
                for c in controls.TRANSFORMS:
                    rows,_,ev=frozen_gt(native/'val'/c,c,gt[protocol],row['output_threshold'],row['checkpoint_sha256'],cfg)
                    per_condition[c].setdefault(arm,{})[str(row['seed'])]=rows
                    provenance.append({'run_id':row['run_id'],'condition':c,'source':'Previously audited original checkpoint replay; no supplied original per-point array for nonidentity',**ev})
        result[protocol]={}
        for c,arms in per_condition.items():
            result[protocol][c]={'methods':{m:summarize_runs(r,num_resamples=5000,seed=20261126) for m,r in arms.items()},
               'paired_same_condition':{m:paired_comparison(r,arms['raw'],num_resamples=5000,seed=20261126) for m,r in arms.items() if m!='raw'}}
    write(out/'matched_controls_provenance.json',provenance)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('archive','extract'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--extract-only',action='store_true')
    for n in ('objects','manifest','output','controls-audit'):p.add_argument('--'+n,type=Path)
    args=p.parse_args();archive=args.archive.resolve();root=args.extract.resolve()
    extraction=verify_extraction(archive,root) if root.exists() else extract(archive,root)
    if args.extract_only:print(json.dumps({'extracted':str(root),'files':extraction['listed_files_verified']}));return
    require(all(getattr(args,n) is not None for n in ('objects','manifest','output','controls_audit')),'Missing full-audit arguments')
    out=args.output.resolve();require(not out.exists(),'Output must be new');out.mkdir(parents=True)
    for n in ('records','logs','replay'):(out/n).mkdir()
    status={'study_complete':False,'expected_full_runs':6,'completed_full_runs':0,'test_arrays_read':False};write(out/'status.json',status)
    try:
        write(out/'archive_verification.json',extraction)
        require({str(p.parent.relative_to(root)) for p in root.glob('*/*/*/*/checkpoint.pt')}==EXPECTED,'Raw six-run registry mismatch')
        objects,manifest=args.objects.resolve(),args.manifest.resolve();rows=read_manifest(manifest);index={r['object_id']:r for r in rows}
        train=sorted(r['object_id'] for r in rows if r['split']=='train' and r['seen'] is True);val=sorted(r['object_id'] for r in rows if r['split']=='val' and r['seen'] is True)
        require(len(train)==290 and len(val)==55,'Wrong train/val population')
        gt=metrics.load_validation_gt(objects,manifest,val);code=controls.model_hashes();cache={};runs=[];identity={p:{} for p in ('text','click')}
        data={p:{c:{} for c in controls.TRANSFORMS} for p in ('text','click')}
        for protocol in ('text','click'):
            for seed in range(3):
                folder=root/'E1'/protocol/'raw'/f'seed{seed}'
                rec,item=audit_raw(folder,'raw',protocol,seed,objects,manifest,index,train,val,code,gt[protocol],cache,out)
                require(load(folder/'audit.json')['working_tree_dirty'] is False,'Unexpected dirty training source')
                identity[protocol][str(seed)]=rec;runs.append(item);print('Artifact/identity GT verified: '+item['run_id'],flush=True)
        write(out/'artifact_audit.json',{'study_complete':False,'runs':runs,'all_original_identity_artifacts_verified':True})
        for item in runs:
            item['replay']=helper.replay_run(Path(item['folder']),item['run_id'],objects,manifest,gt[item['protocol']],identity[item['protocol']][str(item['seed'])],out)
            rec,item['all_condition_comparisons']=all_condition_replay(item,gt[item['protocol']],out)
            for c,r in rec.items():data[item['protocol']][c][str(item['seed'])]=r
            status['completed_full_runs']+=1;write(out/'status.json',status);print('All-condition replay verified: '+item['run_id'],flush=True)
        paired=paired_controls(args.controls_audit.resolve(),data,gt,out)
        verify_extraction(archive,root);require(controls.model_hashes()==code,'B source changed')
        for path,h in cache.items():require(sha(path)==h,'Input changed')
        summary={**status,'study_complete':True,'schema':'c_e1_raw_independent_audit_v1','source_commit':controls.SOURCE_COMMIT,
          'created_utc':datetime.now(timezone.utc).isoformat(),'runs':runs,'matched_condition_tables':paired,
          'all_six_checkpoints_replayed':True,'identity_arrays_compared':330,'all_condition_arrays_compared':2970,
          'checkpoint_condition_cells':54,'model_code_sha256':code,'archive_sha256':extraction['archive_sha256'],
          'manifest_sha256':sha(manifest),'controls_audit_sha256':sha(args.controls_audit),'unique_input_files_verified':len(cache),
          'training_repeated':False,'final_test_arrays_read':False,
          'limitations':['All tables are on repeatedly used seen-val development objects; not final-test or selection-free generalization.',
             'All conditions keep identity-val selected thresholds. Seven-threshold selection is audited only on identity; other conditions never retune.',
             'Raw original per-point files cover all nine conditions; controls nonidentity files are fresh predictions from the previously audited frozen checkpoints.',
             'Matched comparisons use raw-trained repair under the same transform, not an unchanged raw prompt baseline.',
             'Object CIs average seeds first and stratify by category; they exclude seed/selection uncertainty and have no multiple-comparison correction.']}
        write(out/'audit.json',summary);write(out/'status.json',{**status,'study_complete':True})
        lines=['# Independent E1 raw + matched-condition audit','','All six original 79dfa29 raw-trained repair checkpoints were replayed without configuration changes, including all nine transforms. All raw original/replayed conditions were rescored at each checkpoint\'s original output threshold. No training or final-test arrays were used.','',
          '| Protocol | Condition | Raw IoU (%) | Binary minus raw (pp) | Rank minus raw (pp) | Augment minus raw (pp) |','|---|---|---:|---:|---:|---:|']
        for protocol,conditions in paired.items():
            for c,t in conditions.items():
                vals=[f"{100*t['paired_same_condition'][m]['mean']['iou']:.2f}" for m in ('binary','rank','augment')]
                lines.append(f"| {protocol} | {c} | {100*t['methods']['raw']['mean']['iou']:.2f} | "+' | '.join(vals)+' |')
        lines+=['','Complete paired confidence intervals, seed scores and category breakdowns are retained in audit.json. No favorable condition or seed was selected for this table.','',*['- '+x for x in summary['limitations']], '']
        (out/'REPORT.md').write_text('\n'.join(lines));print(json.dumps({'complete':True,'checkpoints':6,'compared_arrays':2970,'output':str(out)}),flush=True)
    except Exception as exc:write(out/'FAILURE.json',{'study_complete':False,'error':str(exc),'test_arrays_read':False});raise
if __name__=='__main__':main()
