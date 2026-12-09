#!/usr/bin/env python3
"""Append-only click E4/E5 follow-up for audited 8000-update main models.

No training/inference or test access. The strict edit protocol is unchanged;
all five background tolerances are reported as post-hoc exploratory analysis.
Historical deterministic/small/PointNet++ records remain immutable.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
from srepair.eval.evaluate import load_protocol,edit_transforms
from srepair.eval.lbs_edit import evaluate_edit
from srepair.eval.metrics import mask_metrics
from srepair.eval.predictions import file_sha256 as sha
from srepair.eval.stats import summarize_runs,paired_comparison
import analyze_c_e5_sensitivity as sensitivity

SEEDS=(0,1,2)
METHODS=('raw','smooth16','pointsam_mask','small4000','pointnet2_4000','pointnet2_8000')
BASELINES=METHODS[:-1]
LABELS={'raw':'Raw','smooth16':'Smooth-16','pointsam_mask':'Point-SAM',
        'small4000':'Small / 4000','pointnet2_4000':'PointNet++ / 4000','pointnet2_8000':'PointNet++ / 8000'}
COLORS=dict(zip(METHODS,('#7b8491','#3680a8','#9764ad','#d59435','#4a9d83','#133f51')))
KEYS=tuple(f'{op}/{mode}' for op in ('stretch','bend') for mode in ('hard','soft'))
SEG=('iou','precision','recall','background_fpr','target_fnr','selected_fraction',
     'harm_all','repair_all','net_corrected','empty_selection')
CONT=(*sensitivity.CONTINUOUS,'non_target_rms')
TAUS=sensitivity.TAUS
BOOTSTRAP=5000
BOOTSTRAP_SEED=20261125

def load(path):return json.loads(Path(path).read_text())
def require(value,message):
    if not value:raise ValueError(message)
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def csv_write(path,rows):
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def admitted_new_runs(audit_path,source):
    """Bind the full 15-run independent audit before admitting three main runs."""
    audit=load(audit_path)
    require(audit.get('schema')=='c_click8000_independent_audit_v1'
            and audit.get('study_complete') is True and audit.get('test_arrays_read') is False
            and audit.get('final_test_arrays_read') is False
            and audit.get('expected_full_runs')==audit.get('completed_full_runs')==15
            and audit.get('all_fifteen_checkpoints_replayed') is True and audit.get('replayed_arrays')==825
            and audit.get('source_commit')=='b08cbd09833ed12ec82c5657bb9d629949bcf0b7'
            and audit.get('training_repeated') is False
            and len(audit.get('runs',[]))==15,'Require complete independent 15-run audit/replay')
    arms=('main_dino','no_dino','sim_no_dino','e7_p025','e7_p050')
    require({(r['arm'],r['seed']) for r in audit['runs']}=={(a,s) for a in arms for s in SEEDS},
            'Independent audit run identities missing or duplicated')
    for row in audit['runs']:
        gt=row.get('independent_gt_recomputation',{});replay=row.get('replay',{})
        require(gt.get('verified') is True and gt.get('test_arrays_read') is False
                and [r['threshold'] for r in gt.get('threshold_scan',[])]==[.1,.2,.3,.4,.5,.6,.7]
                and gt.get('selected_threshold')==row['threshold']==row['output_threshold']
                and 0<=gt.get('max_absolute_target_metric_error',float('inf'))<=1e-12
                and 0<=gt.get('max_absolute_threshold_iou_error',float('inf'))<=1e-12
                and replay.get('strict_checkpoint_load_and_inference') is True and replay.get('objects')==55
                and replay.get('inputs_match_original_audit') is True
                and replay.get('threshold_refitted') is False and replay.get('pca_refitted') is False,
                'Missing independent GT/threshold/frozen-checkpoint verification')
    rows=[r for r in audit['runs'] if r['arm']=='main_dino']
    require(len(rows)==3 and {r['seed'] for r in rows}==set(SEEDS),'Require three audited main_dino seeds')
    source=source.resolve()
    for row in rows:
        folder=Path(row['folder'])
        expected=source/'runs/main_dino'/f"seed{row['seed']}"
        require(folder.is_absolute() and not folder.is_symlink() and folder.resolve()==expected.resolve()
                and folder.resolve().is_relative_to(source),'Main-model folder is outside this exact delivery')
        required={'config.json','audit.json','results.json','checkpoint.pt','pca.npz','pca.json',
                  'val/identity/config.json','val/identity/metrics.json'}
        require(set(row.get('file_sha256',{}))==required
                and all(re.fullmatch(r'[0-9a-f]{64}',v) for v in row['file_sha256'].values())
                and row.get('checkpoint_sha256')==row['file_sha256']['checkpoint.pt']
                and row.get('checkpoint_loaded_weights_only') is True
                and len(row.get('prediction_sha256',{}))==55
                and all(re.fullmatch(r'[0-9a-f]{64}',v) for v in row['prediction_sha256'].values()),
                'Main-model artifact hashes/checkpoint binding absent')
    return sorted(rows,key=lambda x:x['seed'])


def normalized_seg(rows):
    result=[]
    for row in rows:
        values=dict(row['metrics'])
        values['empty_selection']=float(values['tp']+values['fp']==0)
        result.append({k:row[k] for k in ('object_id','category','target_id')}|
                      {'metrics':{k:float(values[k]) for k in SEG}})
    return result


def collapse(values,method):
    require(set(values)=={'0','1','2'},'Missing seed')
    if method not in ('raw','smooth16','pointsam_mask'):return values
    first=values['0']
    require(all(v==first for v in values.values()),'Deterministic baseline differs by seed')
    return {'deterministic':first}


def check_native(row,folder,cache,steps):
    cfg,audit,result,export=[load(folder/p) for p in ('config.json','audit.json','results.json','val/identity/config.json')]
    require(cfg['steps']==audit['updates']==steps and result['status']=='complete'
            and cfg['protocol']=='click' and cfg['backbone']=='pointnet2'
            and cfg['source']=='real' and cfg['dino']=='pca64' and cfg['head']=='direct'
            and cfg['representation']=='raw' and cfg['seed']==row['seed']
            and audit['test_arrays_read'] is False,'Wrong native model protocol')
    require(export['config']==cfg and export['output_threshold']==result['output_threshold']
            and set(export['objects'])==set(cache)==set(audit['val_ids'])
            and export['point_order']=='points.npy' and export['row_order']=='meta.json/instance_targets'
            and export['checkpoint_sha256']==sha(folder/'checkpoint.pt'),'Native export binding mismatch')
    require(cfg['output_thresholds']==[.1,.2,.3,.4,.5,.6,.7],'Threshold grid changed')
    for rel,digest in row.get('file_sha256',{}).items():
        path=Path(rel)
        require(not path.is_absolute() and '..' not in path.parts,'Unsafe audited artifact path')
        require(sha(folder/path)==digest,'Artifact changed since independent audit')
    scores={}
    require(set(row['prediction_sha256'])==set(cache),'Audit prediction inventory mismatch')
    for oid,item in cache.items():
        meta,points,gt,raw,transforms=item
        p=folder/'val/identity'/f'{oid}.npy'
        require(sha(p)==row['prediction_sha256'][oid]==export['objects'][oid]['sha256'],'Prediction changed since audit')
        value=np.load(p,allow_pickle=False)
        require(value.dtype==np.float32 and value.shape==gt.shape and np.isfinite(value).all()
                and ((value>=0)&(value<=1)).all() and export['objects'][oid]['targets']==meta['instance_targets'],
                'Prediction shape, order, or probability range mismatch')
        scores[oid]=value
    return scores,result['output_threshold'],{'folder':str(folder),'checkpoint_sha256':export['checkpoint_sha256'],
        'threshold':result['output_threshold'],'steps':steps,'seed':row['seed'],
        'config_sha256':sha(folder/'config.json'),'audit_sha256':sha(folder/'audit.json'),
        'prediction_sha256':row['prediction_sha256']}


def score_native(scores,threshold,cache,*,edits):
    segmentation=[];edit_rows={k:[] for k in KEYS}
    for oid,(meta,points,gt,raw,transforms) in cache.items():
        for target,y in enumerate(gt):
            values=mask_metrics(scores[oid][target],y,threshold,baseline=raw[target],baseline_threshold=.1)
            segmentation.append({'object_id':oid,'category':meta['category'],'target_id':str(target),'metrics':values})
            if edits:
                for key in KEYS:
                    op,mode=key.split('/')
                    weights=scores[oid][target] if mode=='soft' else (scores[oid][target]>=threshold).astype(float)
                    result=evaluate_edit(points,weights,y,transforms[op])
                    result['empty_selection']=not bool(np.any(weights>0))
                    for name,passed in result['checks'].items():result['failed_'+name]=bool(result['valid'] and not passed)
                    row={'object_id':oid,'category':meta['category'],'target_id':str(target),'evaluation':result}
                    sensitivity.validate_original(row)
                    edit_rows[key].append(row)
    return normalized_seg(segmentation),edit_rows


def edit_stats(raw):
    by_method={m:collapse(v,m) for m,v in raw.items()}
    signatures=[];validity=[]
    for seeds in by_method.values():
        for rows in seeds.values():
            for row in rows:sensitivity.validate_original(row)
            signatures.append({(r['object_id'],r['category'],r['target_id']) for r in rows})
            validity.append({(r['object_id'],r['category'],r['target_id']) for r in rows if r['evaluation']['valid']})
    require(all(x==signatures[0] for x in signatures) and all(x==validity[0] for x in validity),'Unmatched E5 targets/validity')
    all_valid=signatures[0]==validity[0]
    numerical={};sensitive={}
    for method,seeds in by_method.items():
        numerical[method]={};sensitive[method]={}
        for seed,rows in seeds.items():
            numerical[method][seed]=[
                {k:r[k] for k in ('object_id','category','target_id')}|
                {'metrics':{k:float(r['evaluation'][k]) for k in CONT}} for r in rows if r['evaluation']['valid']]
            sensitive[method][seed]=sensitivity.records_for_stats(rows,include_continuous=False)
    aggregate=lambda runs:summarize_runs(runs,num_resamples=BOOTSTRAP,seed=BOOTSTRAP_SEED)
    paired=lambda a,b:paired_comparison(a,b,num_resamples=BOOTSTRAP,seed=BOOTSTRAP_SEED)
    return {'continuous':{m:aggregate(v) for m,v in numerical.items()},
        'sensitivity':{m:aggregate(v) for m,v in sensitive.items()},
        'paired_continuous':{m:paired(numerical[METHODS[-1]],numerical[m]) for m in BASELINES},
        'paired_sensitivity':{m:paired(sensitive[METHODS[-1]],sensitive[m]) for m in BASELINES},
        'all_targets_valid':all_valid,'target_count':len(signatures[0]),'invalid_target_count':len(signatures[0]-validity[0])}


def flatten(summary):
    seg=[];continuous=[];curves=[];paired=[]
    for method,table in summary['segmentation'].items():
        for metric in SEG:
            seg.append(dict(method=method,metric=metric,mean=table['mean'][metric],ci_low=table['ci'][metric][0],
                ci_high=table['ci'][metric][1],seed_std=table['seed_std'][metric],n_objects=table['n_objects']))
    for baseline,table in summary['paired_segmentation'].items():
        for metric in SEG:
            paired.append(dict(task='segmentation',operator='',weight_mode='',baseline=baseline,metric=metric,tau='',
                delta=table['mean'][metric],ci_low=table['paired_ci'][metric][0],ci_high=table['paired_ci'][metric][1]))
    for key,group in summary['edits'].items():
        op,mode=key.split('/')
        for method in METHODS:
            a,b=group['continuous'][method],group['sensitivity'][method]
            for metric in CONT:
                continuous.append(dict(operator=op,weight_mode=mode,method=method,metric=metric,mean=a['mean'][metric],
                    ci_low=a['ci'][metric][0],ci_high=a['ci'][metric][1],seed_std=a['seed_std'][metric],n_objects=a['n_objects']))
            for i,tau in enumerate(TAUS):
                metric=f'success_{i}'
                curves.append(dict(operator=op,weight_mode=mode,method=method,tau=tau,success=b['mean'][metric],
                    ci_low=b['ci'][metric][0],ci_high=b['ci'][metric][1],seed_std=b['seed_std'][metric],
                    background_failure=b['mean'][f'background_failure_{i}'],empty_selection=b['mean']['empty_selection'],
                    invalid=b['mean']['invalid'],targetcriteria_pass=b['mean']['targetcriteria_pass']))
        for kind,metrics in [('continuous',[(m,None) for m in CONT]),('sensitivity',[(f'success_{i}',t) for i,t in enumerate(TAUS)])]:
            for baseline,table in group['paired_'+kind].items():
                for metric,tau in metrics:
                    paired.append(dict(task=kind,operator=op,weight_mode=mode,baseline=baseline,metric=metric,tau='' if tau is None else tau,
                        delta=table['mean'][metric],ci_low=table['paired_ci'][metric][0],ci_high=table['paired_ci'][metric][1]))
    return seg,continuous,curves,paired


def render(summary,output):
    os.environ.setdefault('MPLCONFIGDIR',str(output/'.mpl-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator,NullFormatter
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(14,5))
    for ax,metric in zip(axes,('iou','precision','recall')):
        vals=[summary['segmentation'][m]['mean'][metric]*100 for m in METHODS]
        lows=[summary['segmentation'][m]['ci'][metric][0]*100 for m in METHODS]
        highs=[summary['segmentation'][m]['ci'][metric][1]*100 for m in METHODS]
        ax.barh(range(6),vals,color=[COLORS[m] for m in METHODS],height=.65)
        ax.errorbar(vals,range(6),xerr=[np.array(vals)-lows,np.array(highs)-vals],fmt='none',ecolor='#30343b',capsize=3)
        ax.set_yticks(range(6),[LABELS[m] for m in METHODS]);ax.invert_yaxis();ax.set_xlabel(metric.title()+' (%)');ax.grid(axis='x',alpha=.15)
    fig.suptitle('Click E4: frozen-threshold validation results (55 objects)',fontsize=15)
    fig.text(.03,.025,'Error bars: 95% category-stratified object bootstrap, 5000 draws; training seeds averaged within object. Development data.',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.94));fig.savefig(output/'e4_segmentation.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,4,figsize=(18,11))
    for col,key in enumerate(KEYS):
        for row,metric in enumerate(sensitivity.CONTINUOUS):
            ax=axes[row,col];scale=100 if metric=='non_target_rms_over_height' else 1
            tables=summary['edits'][key]['continuous'];vals=[tables[m]['mean'][metric]*scale for m in METHODS]
            lo=[tables[m]['ci'][metric][0]*scale for m in METHODS];hi=[tables[m]['ci'][metric][1]*scale for m in METHODS]
            ax.barh(range(6),vals,color=[COLORS[m] for m in METHODS],height=.6)
            ax.errorbar(vals,range(6),xerr=[np.array(vals)-lo,np.array(hi)-vals],fmt='none',ecolor='#30343b',capsize=2)
            ax.set_yticks(range(6),[LABELS[m] for m in METHODS] if col==0 else ['']*6);ax.invert_yaxis()
            ax.axvline({'completion':.8,'target_nrmse':.5,'non_target_rms_over_height':.2}[metric],ls=':',color='#555')
            ax.set_title(key if row==0 else '');ax.set_xlabel({'completion':'Completion','target_nrmse':'Target NRMSE','non_target_rms_over_height':'Background RMS / height (%)'}[metric])
            ax.grid(axis='x',alpha=.15)
    fig.suptitle('Click E5: continuous outcomes under unchanged operators',fontsize=16)
    fig.text(.025,.015,'Error bars: 95% category-stratified object intervals (5000 draws, seeds averaged first). Dotted lines: fixed per-target success criteria; a mean crossing a line does not determine success rate.',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.96));fig.savefig(output/'e5_continuous.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,9),sharex=True,sharey=True)
    for ax,key in zip(axes.flat,KEYS):
        for method in METHODS:
            t=summary['edits'][key]['sensitivity'][method];y=[100*t['mean'][f'success_{i}'] for i in range(5)]
            ax.plot(np.array(TAUS)*100,y,label=LABELS[method],color=COLORS[method],marker='o',markersize=4)
            ax.fill_between(np.array(TAUS)*100,[100*t['ci'][f'success_{i}'][0] for i in range(5)],
                [100*t['ci'][f'success_{i}'][1] for i in range(5)],color=COLORS[method],alpha=.07)
        ax.set_xscale('log');ax.set_xticks(np.array(TAUS)*100,['0.2','0.5','1','2','5']);ax.axvline(.2,ls=':',color='#555')
        ax.xaxis.set_minor_locator(NullLocator());ax.xaxis.set_minor_formatter(NullFormatter());ax.set_ylim(bottom=0)
        ax.set_title(key);ax.set_xlabel('Background tolerance (% height)');ax.set_ylabel('Successful edits (%)');ax.grid(axis='y',alpha=.15)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.5,.055),frameon=False)
    fig.suptitle('Post-hoc exploratory E5 tolerance curves — all five tolerances retained',fontsize=14)
    fig.text(.035,.015,'Shading: pointwise 95% category-stratified object intervals; 5000 draws, seeds averaged first.\nDotted line: original 0.2% tolerance. All tolerances retained; no revised success criterion selected.',fontsize=9)
    fig.tight_layout(rect=(0,.14,1,.95));fig.savefig(output/'e5_background_tolerance.png',dpi=160);plt.close(fig)


def markdown(summary):
    lines=['# Click 8000-update E4/E5 follow-up','','**Seen-validation development only; no new training, inference, threshold search or final-test access.**','',
        'The team adopted 8000 updates after inspecting additional validation evidence. This is a post-hoc team decision, '
        'not the result of the earlier stopping rule. Text and the historical 4000-versus-4000 backbone study are unchanged. '
        'A owns E7; this report evaluates the adopted click main models and does not choose an E7 configuration.','',
        'Raw, smoothing and Point-SAM retain thresholds 0.1, 0.3 and 0.7. Each learned model retains its recorded validation-IoU threshold. '
        'No threshold or tolerance is selected from the edit results. Stretch 1.2 and bend 20 degrees, Y-up bbox-bottom pivot, '
        'object-height span, completion [0.8,1.2], target NRMSE ≤0.5 and background RMS ≤0.002×height are unchanged.','',
        '## E4: segmentation','','| Method | IoU (%) | 95% object CI | Seed SD (pp) | Precision (%) | Recall (%) |','|---|---:|---|---:|---:|---:|']
    for m,t in summary['segmentation'].items():
        ci=t['ci']['iou'];sd=t['seed_std']['iou'];lines.append(f"| {LABELS[m]} | {100*t['mean']['iou']:.3f} | [{100*ci[0]:.3f}, {100*ci[1]:.3f}] | {'n/a' if sd is None else f'{100*sd:.3f}'} | {100*t['mean']['precision']:.3f} | {100*t['mean']['recall']:.3f} |")
    lines+=['','| 8000 minus comparison | IoU difference (pp) | Paired 95% object CI |','|---|---:|---|']
    for m,t in summary['paired_segmentation'].items():
        ci=t['paired_ci']['iou'];lines.append(f"| {LABELS[m]} | {100*t['mean']['iou']:+.3f} | [{100*ci[0]:.3f}, {100*ci[1]:.3f}] |")
    lines+=['','| Model | Seed | Frozen output threshold |','|---|---:|---:|']
    for row in summary['runs']:lines.append(f"| {LABELS[row['method']]} | {row['seed']} | {row['threshold']} |")
    lines+=['','| Category | Objects | Raw IoU | Smooth IoU | Point-SAM IoU | Small 4000 IoU | PN++ 4000 IoU | PN++ 8000 IoU |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for category,row in summary['segmentation']['pointnet2_8000']['categories'].items():
        values=[100*summary['segmentation'][m]['categories'][category]['metrics']['iou'] for m in METHODS]
        lines.append(f"| {category} | {row['n_objects']} | "+' | '.join(f'{v:.3f}' for v in values)+' |')
    lines+=['','## E5: unchanged strict success criterion','','| Operator / weights | Method | Success (%) | 95% object CI | Completion | Target NRMSE | BG RMS / height (%) |','|---|---|---:|---|---:|---:|---:|']
    for key,group in summary['edits'].items():
        for method in METHODS:
            s=group['sensitivity'][method];c=group['continuous'][method]['mean'];ci=s['ci']['success_0']
            lines.append(f"| {key} | {LABELS[method]} | {100*s['mean']['success_0']:.3f} | [{100*ci[0]:.3f}, {100*ci[1]:.3f}] | {c['completion']:.4f} | {c['target_nrmse']:.4f} | {100*c['non_target_rms_over_height']:.4f} |")
    lines+=['','All hard/soft paired differences for success, continuous metrics and the five fixed tolerances '
        'are in paired.csv and summary.json. Complete tolerance curves are exploratory: τ ∈ {0.002, 0.005, 0.01, 0.02, 0.05}; '
        'the original τ=0.002 results remain the strict primary edit score. Empty predictions remain failures; invalid GT/operator cases are counted separately.','',
        '## Boundaries','',
        '- All methods share 55 validation objects and 460 click targets. Targets are averaged within objects, learned seeds within objects, objects within categories, then categories equally. Deterministic baselines are counted once.',
        '- Intervals use 5000 category-stratified paired-object/bootstrap draws. They condition on the frozen seeds, model and thresholds; they do not include seed uncertainty or remove validation-selection optimism. All requested comparisons/tolerances are retained without multiple-comparison correction.',
        '- The 8000 models and historical 4000 models were trained on different hosts. Their difference is descriptive and does not isolate update count from execution environment. Small-versus-PointNet++ comparisons also differ in capacity and update budget.',
        '- Point-SAM preprocessing and potential pretraining overlap remain limitations. No pretrained checkpoint deduplication claim is made.',
        '- These are point-displacement proxies, not evidence of mesh connectivity, collision freedom, topology preservation or natural deformation.',
        '- Historical records and source predictions were rehashed and left unchanged. Only new main-model edit outcomes were generated; no model inference was repeated by this script.',
        '',f"GT controls: {summary['gt_controls']['passed']}/{summary['gt_controls']['checks']} matching historical checks.",
        '', 'Artifacts: summary.json, records.json, segmentation.csv, continuous.csv, sensitivity.csv, paired.csv, three PNG figures, and source provenance.']
    return '\n'.join(lines)+'\n'


def run(args):
    require(not args.output.exists(),'Refusing to overwrite output')
    new=admitted_new_runs(args.audit,args.source)
    previous=args.history/'c_main_val_20261125';pnprevious=args.history/'c_e6_e5_followup_20261125'
    main=load(previous/'main_summary.json');oldplan=load(previous/'plan.json')
    oldpn_summary=load(pnprevious/'summary.json')
    comparison=load(args.history/'c_e6_review_20261125/comparison.json')
    oldpn=sorted([r for r in comparison['runs'] if r['protocol']=='click' and r['arm']=='b_dino' and r['backbone']=='pointnet2'],key=lambda r:r['seed'])
    require(len(oldpn)==3 and main['test_evaluated'] is False,'Missing historical comparison')
    frozen={str(args.audit):sha(args.audit),str(previous/'main_summary.json'):sha(previous/'main_summary.json')}
    for name in ('lbs_edit.py','metrics.py','stats.py'):
        actual=ROOT/'src/srepair/eval'/name;historical=args.history.parent/'src/srepair/eval'/name
        require(sha(actual)==sha(historical),'Historical edit/statistical implementation changed: '+name)
        frozen[str(actual)]=sha(actual)
    protocol=ROOT/'docs/c_e5_protocol_20261125.md'
    require(sha(protocol)==oldplan['c_e5_protocol_sha256'],'Original E5 protocol document changed')
    frozen[str(protocol)]=sha(protocol);frozen[str(pnprevious/'summary.json')]=sha(pnprevious/'summary.json')
    cache={};input_hashes={};controls=[]
    oldhash=load(previous/'runs/calibrated/click/seed0/input_hashes.json')
    oldcontrols=load(previous/'runs/calibrated/click/seed0/click/gt_edit_controls.json')
    control_index={(r['object_id'],r['target_id'],r['operator']):r for r in oldcontrols}
    for oid in oldplan['object_ids']:
        folder=args.objects/oid;meta=load(folder/'meta.json')
        require(meta['object_id']==oid and meta['split']=='val' and meta['seen'] is True,'Nonvalidation object refused')
        points,gt,raw,_,hashes=load_protocol(folder,meta,'click')
        require(hashes==oldhash[oid]['click'],'Original evaluation inputs changed')
        transforms,parameters=edit_transforms(points);cache[oid]=(meta,points,gt,raw,transforms);input_hashes[oid]=hashes
        for op,T in transforms.items():
            for target,y in enumerate(gt):
                check={'object_id':oid,'target_id':target,'operator':op,'parameters':parameters,'evaluation':evaluate_edit(points,y.astype(float),y,T)}
                require(check==control_index[(oid,target,op)],'Historical operator/GT control mismatch');controls.append(check)
    require(len(cache)==55 and sum(len(c[2]) for c in cache.values())==460,'Wrong object/target population')
    segmentation={m:{} for m in METHODS};edits={key:{m:{} for m in METHODS} for key in KEYS};run_provenance=[]
    for seed in SEEDS:
        base=previous/f'runs/calibrated/click/seed{seed}/click'
        oldseg=load(base/'records.json');oldedit=load(base/'edit_records.json')
        pnedit=load(pnprevious/f'click/seed{seed}/edit_records.json')
        for path in (base/'records.json',base/'edit_records.json',pnprevious/f'click/seed{seed}/edit_records.json'):frozen[str(path)]=sha(path)
        for method,oldname in [('raw','raw'),('smooth16','smooth16'),('pointsam_mask','pointsam_mask'),('small4000','repair_main')]:
            segmentation[method][str(seed)]=normalized_seg(oldseg[oldname])
            for key in KEYS:edits[key][method][str(seed)]=oldedit[oldname+'/'+key]
        for key in KEYS:edits[key]['pointnet2_4000'][str(seed)]=pnedit[key]
        for method,row,steps,doedit in [('pointnet2_4000',oldpn[seed],4000,False),('pointnet2_8000',new[seed],8000,True)]:
            folder=Path(row['folder'])
            if not folder.is_absolute():folder=args.source/folder
            scores,threshold,provenance=check_native(row,folder,cache,steps)
            for relative,digest in row['file_sha256'].items():frozen[str(folder/relative)]=digest
            for oid,digest in row['prediction_sha256'].items():frozen[str(folder/'val/identity'/f'{oid}.npy')]=digest
            seg,newedits=score_native(scores,threshold,cache,edits=doedit)
            segmentation[method][str(seed)]=seg
            if doedit:
                for key in KEYS:edits[key][method][str(seed)]=newedits[key]
            run_provenance.append({'method':method,**provenance})
    prepared={m:collapse(v,m) for m,v in segmentation.items()}
    tables={m:summarize_runs(v,num_resamples=BOOTSTRAP,seed=BOOTSTRAP_SEED) for m,v in prepared.items()}
    pairs={m:paired_comparison(prepared[METHODS[-1]],prepared[m],num_resamples=BOOTSTRAP,seed=BOOTSTRAP_SEED) for m in BASELINES}
    for method,oldname in [('raw','raw'),('smooth16','smooth16'),('pointsam_mask','pointsam_mask'),('small4000','repair_main')]:
        old=main['tables']['calibrated']['click']['segmentation'][oldname]
        for metric in ('iou','precision','recall','background_fpr'):
            require(abs(tables[method]['mean'][metric]-old['mean'][metric])<1e-12,'Historical E4 mean changed')
    summary={'schema':'c_click8000_downstream_v1','test_evaluated':False,'training_performed':False,
        'model_inference_performed':False,'posthoc_team_decision':True,'n_objects':55,'n_targets':460,
        'segmentation':tables,'paired_segmentation':pairs,'edits':{key:edit_stats(v) for key,v in edits.items()},
        'gt_controls':{'checks':len(controls),'passed':sum(r['evaluation']['valid'] and r['evaluation']['success'] for r in controls)},
        'runs':run_provenance,'tau_grid':TAUS,'bootstrap_resamples':BOOTSTRAP,'bootstrap_seed':BOOTSTRAP_SEED,
        'source_sha256':frozen,'script_sha256':sha(__file__),
        'posthoc_note':'8000 is a team decision after validation evidence; original stopping-rule outcome and E6 remain unchanged; A owns E7'}
    for key,group in summary['edits'].items():
        for method,oldname in [('raw','raw'),('smooth16','smooth16'),('pointsam_mask','pointsam_mask'),
                               ('small4000','repair_main'),('pointnet2_4000','repair_pointnet2')]:
            old=oldpn_summary['protocols']['click']['edits'][key][oldname]
            for metric in CONT:
                table=group['continuous'][method]
                require(abs(table['mean'][metric]-old['mean'][metric])<1e-12
                        and np.allclose(table['ci'][metric],old['ci'][metric],rtol=0,atol=1e-12),
                        'Historical continuous mean/CI changed: '+method+'/'+key+'/'+metric)
            table=group['sensitivity'][method]
            require(abs(table['mean']['success_0']-old['mean']['success'])<1e-12
                    and np.allclose(table['ci']['success_0'],old['ci']['success'],rtol=0,atol=1e-12),
                    'Historical strict-success mean/CI changed')
    for name,digest in frozen.items():require(sha(name)==digest,'Source changed during evaluation')
    args.output.mkdir(parents=True)
    write(args.output/'status.json',{'status':'rendering','test_evaluated':False})
    write(args.output/'summary.json',summary);write(args.output/'records.json',{'segmentation':segmentation,'edits':edits})
    write(args.output/'input_hashes.json',input_hashes);write(args.output/'gt_edit_controls.json',controls)
    for name,rows in zip(('segmentation','continuous','sensitivity','paired'),flatten(summary)):csv_write(args.output/(name+'.csv'),rows)
    (args.output/'REPORT.md').write_text(markdown(summary));render(summary,args.output)
    write(args.output/'status.json',{'status':'complete','new_models':3,'methods':6,'test_evaluated':False})
    write(args.output/'MANIFEST.json',{'files':{p.name:sha(p) for p in args.output.iterdir() if p.is_file()},'test_evaluated':False})
    print(json.dumps({'status':'complete','output':str(args.output),'new_models':3,'methods':len(METHODS),'test_evaluated':False}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('audit','source','objects','history','output'):p.add_argument('--'+arg,type=Path,required=True)
    run(p.parse_args())
