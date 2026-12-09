"""Logged JSON-only E5 continuous/strict outcomes and a fixed five-tau curve.

Requires a signed E5 configuration for production. Candidates are allowed only
for explicitly synthetic receipts. Does not open original arrays or weights,
rerun geometry, fit thresholds, or alter the original 0.002 success criterion.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path

from . import summarize_test_batch as batch_api
from . import stats, run_log
from .predictions import file_sha256

ROOT=Path(__file__).resolve().parents[3]
VALIDATOR=ROOT/'scripts/validate_c_e5_candidate.py'
spec=importlib.util.spec_from_file_location('c_e5_candidate_validator',VALIDATOR)
validator=importlib.util.module_from_spec(spec);spec.loader.exec_module(validator)
require=batch_api.require


def check_thresholds(e,config):
    d=config['metric_defaults'];actual=e['thresholds']
    for key in ('completion_range','max_target_nrmse','max_non_target_rms_ratio','min_target_rms_ratio'):
        require(actual[key]==d[key],'Saved E5 criterion differs: '+key)


def target_pass(e,config):
    lo,hi=config['metric_defaults']['completion_range']
    return bool(e['valid'] and not e['empty_selection'] and lo<=e['completion']<=hi
                and e['target_nrmse']<=config['metric_defaults']['max_target_nrmse'])


def background_failure(e,tau):
    return bool(e['valid'] and e['non_target_rms']>tau*e['object_height'])


def success_at(e,tau,config):
    return target_pass(e,config) and not background_failure(e,tau)


def validate_record(row,config):
    e=row['evaluation'];check_thresholds(e,config)
    require(all(type(e[k]) is bool for k in ('valid','success','empty_selection')),'Missing E5 boolean status')
    if e['valid']:
        names=(*config['reporting']['continuous_metrics'],'non_target_rms','object_height')
        require(all(type(e[k]) in (int,float) and math.isfinite(e[k]) for k in names)
           and e['object_height']>0 and e['target_nrmse']>=0 and e['non_target_rms']>=0,'Nonfinite or invalid valid-target metric')
        require(abs(e['non_target_rms_over_height']-e['non_target_rms']/e['object_height'])<=1e-12,'Background ratio differs')
    original=config['sensitivity']['original_tau']
    require(success_at(e,original,config)==e['success'],'Original tau success differs recordwise')
    require(background_failure(e,original)==e['failed_non_target_rms'],'Original background failure differs')
    curve=[success_at(e,t,config) for t in config['sensitivity']['background_taus']]
    require(all(a<=b for a,b in zip(curve,curve[1:])),'Nonmonotone sensitivity success')


def metric_rows(rows,config,*,continuous=False,valid_only=False):
    result=[]
    for row in rows:
        e=row['evaluation']
        if valid_only and not e['valid']:continue
        values={'targetcriteria_pass':float(target_pass(e,config)),'empty_selection':float(e['empty_selection']),
                'invalid':float(not e['valid'])}
        for i,tau in enumerate(config['sensitivity']['background_taus']):
            values['success_'+str(i)]=float(success_at(e,tau,config))
            values['background_failure_'+str(i)]=float(background_failure(e,tau))
        if continuous:
            require(e['valid'],'Undefined continuous metric cannot be zero-filled')
            values.update({key:float(e[key]) for key in (*config['reporting']['continuous_metrics'],'non_target_rms')})
        result.append({'object_id':row['object_id'],'category':row['category'],'target_id':row['target_id'],'metrics':values})
    return result


def summarize_group(raw_by_method,kinds,comparisons,config,*,bootstrap,seed):
    """Core also supports audited development JSON verification without split relabeling."""
    collapsed={m:batch_api.fold_runs(v,kinds[m]) for m,v in raw_by_method.items()}
    reference=None;validity=None;counts={}
    for method,by_seed in collapsed.items():
        counts[method]={}
        for label,rows in by_seed.items():
            keys={(r['object_id'],r['category'],str(r['target_id'])) for r in rows}
            valid={(r['object_id'],r['category'],str(r['target_id'])) for r in rows if r['evaluation']['valid']}
            require(len(keys)==len(rows),'Duplicate object/target')
            if reference is None:reference,validity=keys,valid
            require(keys==reference and valid==validity,'Target or validity population differs across methods/seeds')
            for row in rows:validate_record(row,config)
            counts[method][str(label)]={'all':len(rows),'valid':len(valid),'invalid':len(rows)-len(valid),
                                     'empty':sum(r['evaluation']['empty_selection'] for r in rows)}
    if not reference:return None
    all_valid=reference==validity
    sensitive={m:{s:metric_rows(rows,config,continuous=all_valid) for s,rows in v.items()} for m,v in collapsed.items()}
    continuous=(sensitive if all_valid else {m:{s:metric_rows(rows,config,continuous=True,valid_only=True)
                                              for s,rows in v.items()} for m,v in collapsed.items()})
    sensitive_tables={m:stats.summarize_runs(v,num_resamples=bootstrap,seed=seed) for m,v in sensitive.items()}
    continuous_tables=(sensitive_tables if all_valid else {m:stats.summarize_runs(v,num_resamples=bootstrap,seed=seed)
        if validity else None for m,v in continuous.items()})
    paired_sensitive=[];paired_continuous=[]
    for pair in comparisons:
        require(pair['method'] in sensitive and pair['baseline'] in sensitive,'Unknown comparison method')
        a,b=pair['method'],pair['baseline']
        sensitive_pair=stats.paired_comparison(sensitive[a],sensitive[b],num_resamples=bootstrap,seed=seed)
        paired_sensitive.append({**pair,**sensitive_pair})
        if validity:
            values=sensitive_pair if all_valid else stats.paired_comparison(continuous[a],continuous[b],num_resamples=bootstrap,seed=seed)
            paired_continuous.append({**pair,**values})
    return {'continuous_valid_only':continuous_tables,'sensitivity_all_targets':sensitive_tables,
      'sensitivity_valid_only_diagnostic':continuous_tables,
      'paired_continuous_valid_only':paired_continuous,'paired_sensitivity_all_targets':paired_sensitive,
      'paired_sensitivity_valid_only_diagnostic':paired_continuous,'counts':counts,'all_targets_valid':all_valid,
      'original_tau_recordwise_exact':True,'invalid_population_policy':config['sensitivity']['curve_population']}


def check_controls(controls,config):
    for row in controls:
        e=row['evaluation'];check_thresholds(e,config)
        require(type(e['valid']) is bool and type(e['success']) is bool,'Bad GT control status')
        if e['valid']:
            require(e['success'] and abs(e['completion']-1)<=1e-12 and e['target_nrmse']==0 and e['non_target_rms']==0,
                    'Valid GT edit control must pass with exact zero error')
        else:require(not e['success'],'Invalid GT control cannot count as success')


def summarize_admitted(receipt,admitted,config,*,bootstrap,seed):
    tables={}
    for protocol,specification in receipt['protocols'].items():
        tables[protocol]={};controls=None
        for task in receipt['tasks']:
            if task['protocol']!=protocol:continue
            entry=admitted[(protocol,task['method'],task['seed'])]
            current=entry['controls'];check_controls(current,config)
            if controls is None:controls=current
            require(batch_api.canonical(current)==batch_api.canonical(controls),'GT controls differ across methods/seeds')
        for group,seen in batch_api.GROUPS:
            tables[protocol][group]={}
            for cell in batch_api.EDIT_CELLS:
                raw={m:{s:[r for r in admitted[(protocol,m,s)]['edits'][cell] if r['seen'] is seen]
                       for s in cfg['seeds']} for m,cfg in specification['methods'].items()}
                tables[protocol][group][cell]=summarize_group(raw,{m:c['kind'] for m,c in specification['methods'].items()},
                    specification['comparisons'],config,bootstrap=bootstrap,seed=seed)
    return tables


def flatten(tables,config):
    continuous=[];sensitivity=[];paired=[]
    for protocol,groups in tables.items():
        for group,cells in groups.items():
            for cell,t in cells.items():
                if t is None:continue
                op,mode=cell.split('/');context={'protocol':protocol,'group':group,'operator':op,'weight_mode':mode}
                for method,table in t['continuous_valid_only'].items():
                    if table is None:continue
                    for metric in config['reporting']['continuous_metrics']:
                        continuous.append({**context,'method':method,'metric':metric,'population':'valid targets only',
                          'mean':table['mean'][metric],'ci_low':table['ci'][metric][0],'ci_high':table['ci'][metric][1],
                          'seed_std':table['seed_std'][metric],**{k:table[k] for k in ('n_objects','n_targets','n_seeds')}})
                for population,key in [('all_targets','sensitivity_all_targets'),('valid_only_diagnostic','sensitivity_valid_only_diagnostic')]:
                    for method,table in t[key].items():
                        if table is None:continue
                        for i,tau in enumerate(config['sensitivity']['background_taus']):
                            metric='success_'+str(i);failure='background_failure_'+str(i)
                            sensitivity.append({**context,'method':method,'population':population,'tau':tau,
                                'mean':table['mean'][metric],'ci_low':table['ci'][metric][0],'ci_high':table['ci'][metric][1],
                                'seed_std':table['seed_std'][metric],**{k:table[k] for k in ('n_objects','n_targets','n_seeds')},
                                'fail_non_target_rate':table['mean'][failure],'targetcriteria_pass_rate':table['mean']['targetcriteria_pass'],
                                'empty_selection_rate':table['mean']['empty_selection'],'invalid_rate':table['mean']['invalid']})
                for analysis,key,metrics in [
                    ('continuous','paired_continuous_valid_only',[(m,None) for m in config['reporting']['continuous_metrics']]),
                    ('sensitivity_all_targets','paired_sensitivity_all_targets',[(f'success_{i}',tau) for i,tau in enumerate(config['sensitivity']['background_taus'])]),
                    ('sensitivity_valid_only_diagnostic','paired_sensitivity_valid_only_diagnostic',[(f'success_{i}',tau) for i,tau in enumerate(config['sensitivity']['background_taus'])])]:
                    for table in t[key]:
                        for metric,tau in metrics:
                            paired.append({**context,'analysis':analysis,'method':table['method'],'baseline':table['baseline'],
                                'metric':metric,'tau':tau,'mean':table['mean'][metric],
                                'ci_low':table['paired_ci'][metric][0],'ci_high':table['paired_ci'][metric][1],
                                **{k:table[k] for k in ('n_objects','n_targets','method_n_seeds','baseline_n_seeds')}})
    return continuous,sensitivity,paired


def check_main_identity(task,binding,base,config):
    """Read hash-bound native JSON config, never checkpoint tensors or arrays."""
    proof_path=Path(binding['path']);proof=batch_api.load(proof_path)
    if task['learned_binding']['kind']=='c_import_metadata':
        native=(Path(proof['source'])/'config.json').resolve()
        expected=proof['source_file_sha256'].get(str(native))
        require(expected is not None and file_sha256(native)==expected,
                'Main native config is not hash-bound by the strict importer')
        document=batch_api.load(native)
    else:
        native=proof_path;expected=binding['sha256'];document=proof
    c=document['config'];wanted=config['scope']['main_configs'][task['protocol']]
    require(all(c[k]==wanted[k] for k in ('backbone','dino','source','representation','head'))
            and c['steps']==wanted['updates'] and c['seed']==int(task['seed']) and c['protocol']==task['protocol']
            and document['checkpoint_sha256']==binding['checkpoint_sha256']
            and c.get('parameter_matched',False) is False and c.get('train_ids') is None,
            'Main config differs from registered backbone/DINO/source/steps/seed/full-train arm')
    return {'path':str(native),'sha256':expected,'checkpoint_sha256':binding['checkpoint_sha256'],
            'config':{k:c[k] for k in ('protocol','backbone','dino','source','representation','head','steps','seed')}}


def check_scope(receipt,config):
    """Bind the generic identity receipt to this complete, fixed E5 study."""
    require(set(receipt['protocols'])==set(config['scope']['protocols']), 'E5 requires both registered protocols')
    baseline_names={'raw','smooth16','pointsam_mask'}
    baseline_doc=batch_api.load(ROOT/config['baseline_candidate'])
    baseline_thresholds={(r['protocol'],r['method']):r['output_threshold'] for r in baseline_doc['settings']}
    require(len(baseline_thresholds)==6,'Six baseline settings required')
    collapsed=0
    for protocol,specification in receipt['protocols'].items():
        methods=specification['methods']
        require(set(methods)==set(config['scope']['method_roles']), 'Task methods differ from E5 candidate scope')
        main=methods['main']
        require(main['kind']=='learned' and set(main['seeds'])=={'0','1','2'},
                'E5 main requires three actual learned seeds')
        require(all(methods[m]['kind']=='deterministic' for m in baseline_names), 'E5 baseline kind changed')
        require({(r['method'],r['baseline']) for r in specification['comparisons']}==
                {('main',m) for m in baseline_names}, 'E5 requires all three registered main-minus-baseline comparisons')
        for method in baseline_names:
            require(all(t==baseline_thresholds[(protocol,method)] for t in methods[method]['thresholds'].values()),
                    'Baseline output threshold differs from hash-bound candidate')
        require(specification['baseline_thresholds']=={m:baseline_thresholds[(protocol,m)] for m in ('raw','smooth16')},
                'Raw/smoothing reference thresholds differ from candidate')
        collapsed+=len(main['seeds'])+len(baseline_names)
    require(collapsed==config['scope']['collapsed_method_seed_tasks'], 'E5 collapsed task count differs')


def run(batch,config_path,output,reason,*,synthetic=False,log_path=None,bootstrap=None):
    batch,config_path,output=map(lambda p:Path(p).resolve(),(batch,config_path,output))
    require(not output.exists(),'Refusing overwrite')
    config=validator.validate(json.loads(config_path.read_text()))
    receipt=batch_api.load(batch);validator.require_execution(config,receipt,file_sha256(config_path),synthetic=synthetic)
    draws=config['statistics']['bootstrap_resamples'] if bootstrap is None else bootstrap
    require(draws>0 and (synthetic or draws==config['statistics']['bootstrap_resamples']),'Production requires registered5000 bootstrap draws')
    require(reason and reason.strip() and (not synthetic or log_path is not None),'Reason and isolated synthetic log required')
    batch_api.check_receipt(receipt,synthetic=synthetic,bootstrap=draws)
    check_scope(receipt,config)
    if not synthetic:
        for task in receipt['tasks']:
            if task['method']!='main':continue
            selected=config['selected_main_checkpoints'][task['protocol']][task['seed']]
            require(task['learned_binding']['expected_checkpoint_sha256']==selected['checkpoint_sha256']
                and receipt['protocols'][task['protocol']]['methods']['main']['thresholds'][task['seed']]==selected['output_threshold'],
                'Receipt main checkpoint/threshold differs from signed selection')
    intent=run_log.log_test_run(reason,{'entry_point':'srepair.eval.summarize_test_sensitivity','batch':str(batch),
      'batch_sha256':file_sha256(batch),'e5_config_sha256':file_sha256(config_path),'output':str(output),'bootstrap':draws},
      extra={'synthetic_test':synthetic,'stage':'e5_sensitivity_statistics_only','no_retuning':True,
             'original_test_arrays_read':False},log_path=log_path)
    batch_api.manifest_contract(receipt,batch.parent)
    admitted={};identities=[];hashes={str(batch):file_sha256(batch),str(config_path):file_sha256(config_path),
        str(ROOT/config['baseline_candidate']):config['baseline_candidate_sha256']}
    for task in receipt['tasks']:
        value=batch_api.read_task(task,receipt,batch.parent)
        for name,expected in value['file_sha256'].items():hashes[str(Path(value['output_root'])/name)]=expected
        for source,expected in config['source_sha256'].items():
            if source in ('src/srepair/eval/evaluate.py','src/srepair/eval/lbs_edit.py'):
                require(value['evaluation_code_sha256'][source.removeprefix('src/srepair/')]==expected,'Recorded evaluator geometry source differs from candidate')
        if task['method']=='main':
            identity=check_main_identity(task,value['learned_binding'],batch.parent,config)
            identities.append(identity);hashes[identity['path']]=identity['sha256']
            hashes[value['learned_binding']['path']]=value['learned_binding']['sha256']
        admitted[(task['protocol'],task['method'],task['seed'])]=value
    tables=summarize_admitted(receipt,admitted,config,bootstrap=draws,seed=config['statistics']['bootstrap_seed'])
    for p,h in hashes.items():require(file_sha256(p)==h,'Source record changed during analysis')
    continuous,sensitivity,paired=flatten(tables,config)
    result={'schema':'srepair_test_sensitivity_v1','complete':True,'synthetic_test':synthetic,'final_test_evaluated':not synthetic,
      'statistics_only':True,'original_test_arrays_read':False,'model_or_geometry_recomputed':False,'training_performed':False,
      'e5_config_sha256':file_sha256(config_path),'configuration_status':config['status'],'frozen_tag':config['frozen_tag'],
      'original_tau':config['sensitivity']['original_tau'],'background_taus':config['sensitivity']['background_taus'],
      'best_tau_selected':False,'original_tau_recordwise_exact':True,'valid_gt_controls_all_pass':True,
      'bootstrap_resamples':draws,'bootstrap_seed':config['statistics']['bootstrap_seed'],'tasks':len(admitted),
      'learned_main_identities':identities,'tables':tables,'continuous':continuous,'sensitivity':sensitivity,'paired':paired,'statistics_log_entry':intent,
      'source_sha256':hashes,'module_sha256':file_sha256(__file__),
      'limitations':['Continuous and primary strict success use valid targets; the five-tau curve uses every target with invalid and empty counted as failures. Valid-only sensitivity is labeled diagnostic.',
        'The grid was explored on validation before registration; no tau is chosen from test and0.002 remains the original criterion.',
        'Object intervals average registered training seeds first and stratify by category; they do not include model-selection or seed uncertainty.',
        'Saved JSON geometry metrics are reused; this is not new inference, independent GT rescoring or proof of mesh/physical quality.']}
    if synthetic:result['limitations'].insert(0,'Synthetic interface smoke only; artificial seen/unseen groups are not test performance.')
    output.mkdir(parents=True)
    (output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for name,rows in [('continuous',continuous),('sensitivity',sensitivity),('paired',paired)]:
        if rows:
            with (output/(name+'.csv')).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (output/'REPORT.md').write_text('# E5 continuous outcomes and registered sensitivity grid\n\n'+
       ('**Synthetic smoke only.**\n\n' if synthetic else 'Frozen test-record statistics.\n\n')+
       f'Verified{len(admitted)} tasks, both groups and all four edit cells; all five background tolerances retained.\n\n'+
       '\n'.join('- '+s for s in result['limitations'])+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('batch','config','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--reason',required=True);p.add_argument('--synthetic-test',action='store_true');p.add_argument('--run-log',type=Path)
    p.add_argument('--bootstrap',type=int);a=p.parse_args()
    r=run(a.batch,a.config,a.output,a.reason,synthetic=a.synthetic_test,log_path=a.run_log,bootstrap=a.bootstrap)
    print(json.dumps({'complete':r['complete'],'synthetic_test':r['synthetic_test'],'tasks':r['tasks'],'original_test_arrays_read':False}))
if __name__=='__main__':main()
