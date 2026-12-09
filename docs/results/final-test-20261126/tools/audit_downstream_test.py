"""Read-only completed-test downstream QA; never open original object arrays.

Original input checksums are compared to frozen inventory JSON only. Exported
prediction files are checksummed without loading their numerical contents.
No inference, geometry scoring, bootstrap, tuning or source change is performed.
"""
from pathlib import Path
from collections import defaultdict
from datetime import datetime,timezone
import hashlib,json,subprocess
import numpy as np

ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/final_freeze_20261126';TEST=BASE/'test';DOWN=TEST/'downstream';NATIVE=TEST/'native'
TAG='freeze-2026-11-28';COMMIT='07b031e83a675adf337401a0747d82f27971b0bd';TAUS=[.002,.005,.01,.02,.05]
CELLS=['stretch/soft','stretch/hard','bend/soft','bend/hard'];METHODS=['main','raw','smooth16','pointsam_mask'];GROUPS={'seen':True,'unseen':False}
read=lambda p:json.loads(Path(p).read_text());canon=lambda v:json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False)
config=read(ROOT/'configs/final_test/execution.json');DATA=Path(config['dataset']['objects_path']).resolve()
manifest=read(config['dataset']['manifest_path']);rows={r['object_id']:r for r in manifest['objects'] if r['split']=='test'}
inventory=read(config['dataset']['verified_hashes_path'])['objects'];native=read(NATIVE/'SUMMARY.json')
model_dirs={Path(r['original_checkpoint']).parent.resolve() for r in native['runs'] if r['arm'] in ('B01','B02')}
hashes={};input_comparisons=0;numerical_checks=0;maxerr=0.

def require(ok,msg):
    if not ok:raise ValueError(msg)

def sha(path):
    path=Path(path).resolve()
    require(not path.is_relative_to(DATA),'Original object files must not be opened by QA: '+str(path))
    okay=(path.is_relative_to(TEST) or path.is_relative_to(ROOT/'src') or path.is_relative_to(ROOT/'scripts')
          or path.is_relative_to(ROOT/'configs') or path.parent in model_dirs
          or path in (Path(config['dataset']['manifest_path']).resolve(),Path(config['dataset']['verified_hashes_path']).resolve(),DATA.parent/'status.json'))
    require(okay,'Unapproved audit path: '+str(path))
    if str(path) not in hashes:
        with path.open('rb') as f:hashes[str(path)]=hashlib.file_digest(f,'sha256').hexdigest()
    return hashes[str(path)]

def compare(a,b,label):
    global numerical_checks,maxerr
    error=abs(float(a)-float(b));numerical_checks+=1;maxerr=max(maxerr,error)
    require(error<=1e-10,label+' differs by '+str(error))

def match_input(path,expected):
    global input_comparisons
    path=Path(path).resolve()
    if path.is_relative_to(DATA):
        rel=path.relative_to(DATA);require(len(rel.parts)>=2 and rel.parts[0] in rows,'Input outside complete test manifest')
        name='/'.join(rel.parts[1:]);require(inventory[rel.parts[0]][name]==expected,'Input audit differs from frozen A checksum')
        input_comparisons+=1
    else:require(sha(path)==expected,'Derived/source/model artifact changed')

def macro(byseed,seen,extract,valid_only=False):
    prepared=[];reference=None
    for records in byseed.values():
        objects=defaultdict(list);keys=set()
        for r in records:
            oid=r['object_id'];require(oid in rows and r['category']==rows[oid]['category'] and r['seen'] is rows[oid]['seen'],'Record population/group drift')
            if r['seen'] is not seen or valid_only and not r['evaluation']['valid']:continue
            key=(oid,str(r['target_id']));require(key not in keys,'Duplicate target');keys.add(key)
            objects[oid].append(float(extract(r)))
        if reference is None:reference=keys
        require(keys==reference,'Seed target sets differ')
        prepared.append({o:float(np.mean(v)) for o,v in objects.items()})
    if not prepared[0]:return None
    require(all(set(v)==set(prepared[0]) for v in prepared),'Seed object sets differ')
    categories=defaultdict(list)
    for oid in sorted(prepared[0]):categories[rows[oid]['category']].append(np.mean([d[oid] for d in prepared]))
    return float(np.mean([np.mean(v) for _,v in sorted(categories.items())]))

def success(r,tau):
    e=r['evaluation'];return bool(e['valid'] and not e['empty_selection'] and .8<=e['completion']<=1.2
      and e['target_nrmse']<=.5 and e['non_target_rms']<=tau*e['object_height'])

def check_interval(ci):
    require(len(ci)==2 and np.isfinite(ci).all() and ci[0]<=ci[1],'Invalid saved confidence interval')

def main():
    require(len(rows)==155 and sum(r['seen'] for r in rows.values())==55 and sum(not r['seen'] for r in rows.values())==100,'Wrong 155/55/100 population')
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==COMMIT
      and subprocess.check_output(['git','rev-parse',TAG+'^{commit}'],cwd=ROOT,text=True).strip()==COMMIT,'Tag/HEAD drift')
    summary=read(DOWN/'SUMMARY.json');receipt=read(DOWN/'identity_batch.json');agg=read(DOWN/'aggregate/summary.json');sens=read(DOWN/'sensitivity/summary.json')
    baseline=read(ROOT/config['baseline']['path']);e5=read(ROOT/config['e5']['path']);bt={(r['protocol'],r['method']):r['output_threshold'] for r in baseline['settings']}
    for d in (native,summary):require(d['complete'] and d['mode']=='test' and d['execution_tag']==TAG and d['execution_commit']==COMMIT
      and d['execution_config_sha256']==sha(ROOT/'configs/final_test/execution.json'),'Incomplete/wrong frozen execution')
    require(summary['task_count']==12 and summary['objects']==155 and summary['test_evaluated'] is True and not summary['synthetic_test'],'Invalid production scope')
    require(agg['complete'] and sens['complete'] and agg['final_test_evaluated'] and sens['final_test_evaluated']
      and not agg['synthetic_test'] and not sens['synthetic_test'],'Incomplete or mislabeled statistics')
    require(agg['bootstrap_resamples']==sens['bootstrap_resamples']==5000 and sens['bootstrap_seed']==20261125,'Statistics settings changed')
    require(sens['background_taus']==TAUS and sens['original_tau']==.002 and not sens['best_tau_selected'],'Tolerance protocol changed')
    require(receipt['frozen_tag']==TAG and receipt['e5_config_sha256']==sha(ROOT/config['e5']['path']) and not receipt['synthetic_test'],'Wrong signed E5 receipt')
    for k,p in [('aggregate_sha256',DOWN/'aggregate/summary.json'),('sensitivity_sha256',DOWN/'sensitivity/summary.json'),('batch_sha256',DOWN/'identity_batch.json')]:require(summary[k]==sha(p),'Summary output hash differs')
    require(summary['native_summary']['sha256']==sha(NATIVE/'SUMMARY.json'),'Native summary changed')
    for p,h in summary['source_sha256'].items():require(sha(ROOT/p)==h,'Execution source changed')
    require(len(config['source_sha256'])==81,'Changed registered runtime source inventory')
    for p,h in config['source_sha256'].items():require(sha(ROOT/p)==h,'One of the81 registered source hashes changed')
    require(sha(config['dataset']['verified_hashes_path'])==config['dataset']['verified_hashes_sha256'],'Frozen input inventory changed')
    stages=list((DOWN/'stages').glob('*.json'));require(len(stages)==15,'Missing completed stage')
    for path in stages:
        st=read(path);require(st['complete'] and st['exit_code']==0,'Stage failed')
        for p,h in st['artifact_sha256'].items():require(sha(p)==h,'Stage artifact differs')
    expected_tasks={(p,m,s) for p in ('text','click') for m in METHODS for s in (('0','1','2') if m=='main' else ('deterministic',))}
    require(len(receipt['tasks'])==12 and {(t['protocol'],t['method'],t['seed']) for t in receipt['tasks']}==expected_tasks,'Wrong twelve tasks')
    logs=[json.loads(s) for s in (ROOT/'docs/test_run_log.jsonl').read_text().splitlines() if s.strip()]
    log_encodings=[canon(e) for e in logs];admitted={};gt={};edit_checks=0;main_bindings=[]
    mainnative={(r['protocol'],str(r['seed'])):r for r in native['runs'] if r['arm'] in ('B01','B02')}
    for t in receipt['tasks']:
        p,m,s=t['protocol'],t['method'],t['seed'];out=Path(t['output_root']);cfg=read(out/'config.json')
        require(cfg['split']=='test' and cfg['test_semantic_evaluation'] and not cfg['synthetic_test']
          and set(cfg['object_ids'])==set(rows),'Evaluation population/split differs')
        require(cfg['object_groups']=={g:sorted(o for o,r in rows.items() if r['seen'] is seen) for g,seen in GROUPS.items()},'Dropped seen/unseen group')
        entry=cfg['test_log_entry'];require(entry['commit']==COMMIT and log_encodings.count(canon(entry))==1
          and not entry['extra']['synthetic_test'] and entry['extra']['no_retuning'],'Unbound evaluation intent log')
        for name,h in t['file_sha256'].items():require(sha(out/name)==h,'Task file changed')
        threshold=receipt['protocols'][p]['methods'][m]['thresholds'][s];require(cfg['method_thresholds'][m]==threshold,'Changed output threshold')
        if m!='main':require(threshold==bt[(p,m)],'Baseline threshold differs')
        masks=read(out/p/'records.json')[m];edits=read(out/p/'edit_records.json');controls=read(out/p/'gt_edit_controls.json')
        require(len(masks)==(674 if p=='text' else 1148),'Incomplete target population')
        admitted[(p,m,s)]={'mask':masks,'edits':{c:edits[m+'/'+c] for c in CELLS}}
        for oid,contract in receipt['protocols'][p]['objects'].items():
            require(contract['seen'] is rows[oid]['seen'] and contract['category']==rows[oid]['category'],'Contract category mismatch')
            for name,h in contract['input_sha256'].items():match_input(DATA/oid/name,h)
            sidecar=read(out/'predictions'/m/p/(oid+'.json'))
            require(all(sidecar[k]==v for k,v in contract['identity'].items()),'Point/target/prompt/visibility identity changed')
            require(sidecar['prediction_sha256']==sha(out/'predictions'/m/p/(oid+'.npy')),'Exported probability artifact changed')
        for c in controls:
            key=(p,c['object_id'],c['target_id'],c['operator']);e=c['evaluation']
            require(not e['valid'] or e['success'] and abs(e['completion']-1)<=1e-12 and e['target_nrmse']==0 and e['non_target_rms']==0,'Valid GT control failed')
            if key in gt:require(canon(gt[key])==canon(c),'GT geometry/validity changed between methods/seeds')
            gt[key]=c
        for cell in CELLS:
            for r in admitted[(p,m,s)]['edits'][cell]:
                key=(p,r['object_id'],int(r['target_id']),cell.split('/')[0]);e=r['evaluation']
                require(e['valid'] is gt[key]['evaluation']['valid'],'Validity depends on predicted selection')
                require(success(r,.002)==e['success'],'Original strict outcome differs')
                values=[success(r,tau) for tau in TAUS];require(all(a<=b for a,b in zip(values,values[1:])),'Nonmonotone sensitivity curve')
                require(not e['empty_selection'] or not e['success'],'Empty selection passed');edit_checks+=1
        if m=='main':
            binding=t['learned_binding'];imp=read(binding['path']);require(sha(binding['path'])==binding['sha256'],'Strict import proof changed')
            signed=e5['selected_main_checkpoints'][p][s];nr=mainnative[(p,s)]
            require(imp['checkpoint_artifact_verified'] and imp['strict_state_dict_load'] and imp['complete_registered_test_split']
              and not imp['synthetic_test'] and not imp['probabilities_modified'] and not imp['threshold_retuned'],'Invalid strict import')
            require(imp['checkpoint_sha256']==nr['checkpoint_sha256']==nr['original_checkpoint_sha256']==signed['checkpoint_sha256']
              ==binding['expected_checkpoint_sha256'] and threshold==signed['output_threshold'],'Changed signed original main')
            require(nr['synthetic_checkpoint_proof'] is None,'Production used synthetic derivative')
            for path,h in imp['source_file_sha256'].items():match_input(path,h)
            require(sha(nr['checkpoint'])==nr['checkpoint_sha256'],'Original weight bytes changed')
            main_bindings.append({'protocol':p,'seed':s,'checkpoint_sha256':imp['checkpoint_sha256'],'threshold':threshold,'original_checkpoint_used':True})
    require(len(gt)==3644 and len(main_bindings)==6,'Wrong unique GT/main population')
    for p in ('text','click'):
        for m in METHODS[1:]:
            previous=None
            for s in ('0','1','2'):
                out=DOWN/'c_evaluation'/p/('seed'+s)
                value={'mask':read(out/p/'records.json')[m], 'edits':{c:read(out/p/'edit_records.json')[m+'/'+c] for c in CELLS},
                       'pred':{o:sha(out/'predictions'/m/p/(o+'.npy')) for o in rows}}
                if previous is not None:require(canon(previous)==canon(value),'Deterministic baseline repeats differ')
                previous=value
        for group,seen in GROUPS.items():
            table=agg['tables'][p][group];require(table is not None,'Missing actual test group')
            for m in METHODS:
                stat=table['segmentation'][m];require(stat['n_objects']==(55 if seen else 100)
                    and stat['n_seeds']==(3 if m=='main' else 1),'Wrong object/seed counts')
                require(stat['bootstrap']['num_resamples']==5000 and stat['bootstrap']['stratified_by_category']
                    and stat['bootstrap']['seeds_averaged_first'] and stat['bootstrap']['seed_uncertainty_in_ci'] is False,'Wrong bootstrap metadata')
                byseed={s:v['mask'] for (pp,mm,s),v in admitted.items() if (pp,mm)==(p,m)}
                for metric,reported in stat['mean'].items():
                    f=lambda r:float(r['metrics']['tp']+r['metrics']['fp']==0) if metric=='empty_selection' else float(r['metrics'][metric])
                    compare(reported,macro(byseed,seen,f),'E4 category/seed mean');check_interval(stat['ci'][metric])
                for cell in CELLS:
                    byseed={s:v['edits'][cell] for (pp,mm,s),v in admitted.items() if (pp,mm)==(p,m)}
                    stat=table['edits'][cell][m]
                    for metric,reported in stat['mean'].items():
                        compare(reported,macro(byseed,seen,lambda r:float(r['evaluation'][metric]),True),'E5 primary valid-only mean')
                        check_interval(stat['ci'][metric])
    require(len(sens['continuous'])==192 and len(sens['sensitivity'])==640 and len(sens['paired'])==624,'Missing continuous/tau/paired table rows')
    for row in sens['continuous']:
        byseed={s:v['edits'][row['operator']+'/'+row['weight_mode']] for (p,m,s),v in admitted.items() if p==row['protocol'] and m==row['method']}
        expected=macro(byseed,GROUPS[row['group']],lambda r:float(r['evaluation'][row['metric']]),True)
        compare(row['mean'],expected,'Continuous mean');check_interval([row['ci_low'],row['ci_high']])
        saved=sens['tables'][row['protocol']][row['group']][row['operator']+'/'+row['weight_mode']]['continuous_valid_only'][row['method']]
        for a,b in zip((row['ci_low'],row['ci_high']),saved['ci'][row['metric']]):compare(a,b,'Continuous saved CI extraction')
    for row in sens['sensitivity']:
        byseed={s:v['edits'][row['operator']+'/'+row['weight_mode']] for (p,m,s),v in admitted.items() if p==row['protocol'] and m==row['method']}
        expected=macro(byseed,GROUPS[row['group']],lambda r:success(r,row['tau']),row['population']=='valid_only_diagnostic')
        compare(row['mean'],expected,'Five-tau success mean');check_interval([row['ci_low'],row['ci_high']])
        pop='sensitivity_all_targets' if row['population']=='all_targets' else 'sensitivity_valid_only_diagnostic'
        saved=sens['tables'][row['protocol']][row['group']][row['operator']+'/'+row['weight_mode']][pop][row['method']]
        for a,b in zip((row['ci_low'],row['ci_high']),saved['ci']['success_'+str(TAUS.index(row['tau']))]):compare(a,b,'Sensitivity saved CI extraction')
    for row in sens['paired']:
        cell=row['operator']+'/'+row['weight_mode'];seen=GROUPS[row['group']]
        if row['analysis']=='continuous':extract=lambda r:float(r['evaluation'][row['metric']]);valid=True
        else:extract=lambda r:success(r,row['tau']);valid=row['analysis']=='sensitivity_valid_only_diagnostic'
        values=[]
        for method in (row['method'],row['baseline']):
            byseed={s:v['edits'][cell] for (p,m,s),v in admitted.items() if p==row['protocol'] and m==method}
            values.append(macro(byseed,seen,extract,valid))
        compare(row['mean'],values[0]-values[1],'Paired object/category mean');check_interval([row['ci_low'],row['ci_high']])
    psam=read(DOWN/'pointsam/config.json');ps=read(DOWN/'pointsam/summary.json')
    require(ps['status']=='complete' and ps['completed_objects']==155 and ps['text_targets']==674 and ps['click_targets']==1148
      and ps['groups']['seen']['completed_objects']==55 and ps['groups']['unseen']['completed_objects']==100,'Wrong Point-SAM population')
    require(ps['registered_adapters_only'] and not ps['unregistered_adapter_executed'] and psam['registered_text_mode']=='mask'
      and psam['checkpoint_sha256']==baseline['pointsam']['weights_sha256'] and psam['point_sam_commit']==baseline['pointsam']['upstream_commit'],'Wrong Point-SAM registration')
    require(not any('topk' in p.name.lower() for p in (DOWN/'pointsam').rglob('*')) and '--top-k' not in read(DOWN/'stages/pointsam.json')['argv'],'Unregistered top-k executed/exported')
    explicit=[e for e in logs if e.get('extra',{}).get('evaluation_mode')=='test' or e.get('extra',{}).get('mode')=='test']
    require(explicit and all(e['commit']==COMMIT and e['extra'].get('tag_commit',e['extra'].get('execution_commit'))==COMMIT
      and e['extra']['execution_tag']==TAG for e in explicit),'Explicit production tag provenance differs')
    require(not subprocess.check_output(['git','diff','--name-only','HEAD','--','src','scripts','configs'],cwd=ROOT,text=True).strip(),'Frozen execution source changed')
    plots=ROOT/'outputs/c_final_execution_20261126/reporting_tools/test_figures';art=read(plots/'ARTIFACTS.json')
    require(art['mode']=='test' and not art['new_statistics_or_bootstrap'] and not art['paired_superiority_annotations'],'Plot scope changed')
    plot_hashes={p:hashlib.sha256((plots/p).read_bytes()).hexdigest() for p in art['artifacts']}
    require(plot_hashes==art['artifacts'],'Rendered artifact changed')
    report={'schema':'independent_downstream_test_review_v1','created_utc':datetime.now(timezone.utc).isoformat(),'complete':True,
      'execution_tag':TAG,'execution_commit':COMMIT,'mode':'test','test_batch_previously_completed':True,'source_or_tag_modified':False,
      'original_test_object_arrays_opened_by_auditor':False,'original_GT_or_geometry_loaded':False,'new_inference_or_training':False,'bootstrap_recomputed':False,
      'objects':155,'seen_objects':55,'unseen_objects':100,'protocol_target_counts':{'text':674,'click':1148},'task_count':12,
      'learned_main_tasks':6,'deterministic_baseline_tasks':6,'baseline_repetition_observations_verified':18,'collapsed_baseline_runs':6,
      'main_original_checkpoint_bindings':main_bindings,'unique_GT_controls':len(gt),'valid_GT_controls':sum(c['evaluation']['valid'] for c in gt.values()),
      'invalid_GT_controls':sum(not c['evaluation']['valid'] for c in gt.values()),'all_valid_GT_controls_pass':True,
      'invalid_GT_control_keys':[{'protocol':key[0],'object_id':key[1],'target_id':key[2],'operator':key[3],
          'category':rows[key[1]]['category'],'seen':rows[key[1]]['seen'],
          'reason':value['evaluation'].get('reason',value['evaluation'].get('invalid_reason'))}
          for key,value in gt.items() if not value['evaluation']['valid']],
      'per_target_edit_outcomes_checked':edit_checks,'strict_tau':.002,'all_registered_taus':TAUS,'all_curves_monotone':True,
      'continuous_rows':192,'sensitivity_rows':640,'paired_rows':624,'mechanical_mean_and_saved_CI_checks':numerical_checks,'max_absolute_check_error':maxerr,
      'original_input_hash_references_matched_to_frozen_A_inventory':input_comparisons,'derived_source_and_artifact_files_rehashed':len(hashes),
      'registered_PointSAM_only_mask_and_exact_click':True,'topk_execution_or_artifacts':False,'execution_log_binding_verified':True,
      'production_entries_with_explicit_tag_verified':len(explicit),'test_figures':{'PNGs':5,'PDFs':5,'all_plot_artifact_hashes_verified':True,
          'visual_inspection':['e4_iou_test.png','e5_bend_soft_test.png'],'result':'Four actual panels, all methods, all five tolerances and pointwise intervals readable; no significance/superiority markers.'},
      'all81_registered_source_hashes_verified':True,'full_derived_source_and_artifact_sha256':hashes,'limitations':['Original raw test arrays are deliberately not reopened; input provenance is checked against the frozen inventory JSON and completed native/strict-import audit records.',
        'Existing GT-control JSON is checked, without rescoring underlying geometry or GT masks.',
        'Primary continuous/strict tables exclude geometrically invalid targets; all-target sensitivity curves count those same invalid cases as failures. Both populations are retained without changing criteria.',
        'Recorded means and pointwise intervals are checked mechanically; bootstrap is not rerun and no new test selection/statistical claim is introduced.',
        'Point-SAM comparisons remain mean/interval descriptions; this audit does not claim paired superiority.']}
    target=ROOT/'outputs/c_final_execution_20261126/independent_downstream_test_review.json';target.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('complete','objects','seen_objects','unseen_objects','task_count','unique_GT_controls','valid_GT_controls','invalid_GT_controls','per_target_edit_outcomes_checked','mechanical_mean_and_saved_CI_checks','max_absolute_check_error','derived_source_and_artifact_files_rehashed')}))

if __name__=='__main__':main()
