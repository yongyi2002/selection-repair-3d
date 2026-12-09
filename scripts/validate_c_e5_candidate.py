#!/usr/bin/env python3
"""Offline E5 registration validation; never opens object data or runs evaluation."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
SHA=re.compile(r'[0-9a-f]{64}')
SOURCES=('src/srepair/eval/evaluate.py','src/srepair/eval/lbs_edit.py','src/srepair/eval/stats.py',
 'src/srepair/eval/summarize_test_batch.py','src/srepair/eval/test_access.py',
 'scripts/analyze_c_e5_sensitivity.py','src/srepair/eval/summarize_test_sensitivity.py','scripts/validate_c_e5_candidate.py')

def require(ok,message):
    if not ok:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def defaults(path,name):
    f=next(n for n in ast.parse(Path(path).read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return {a.arg:ast.literal_eval(d) for a,d in zip(f.args.kwonlyargs,f.args.kw_defaults) if d is not None}
def constant(path,name):
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):return ast.literal_eval(node.value)
    raise ValueError('Missing source constant '+name)

def validate(config,root=ROOT,*,check_sources=True):
    require(config['schema']=='srepair_c_e5_candidate_v1','Unexpected E5 schema')
    require(config['status'] in ('candidate_awaiting_team_signoff','frozen'),'Unknown candidate state')
    if config['status']=='candidate_awaiting_team_signoff':
        require(config['frozen_tag'] is None and config['team_signoff'] is None and config['test_access_authorized'] is False,
                'A candidate must not imply signoff or test permission')
    require(config['scope']['condition']=='identity' and config['scope']['protocols']==['text','click']
            and config['scope']['groups']==['seen','unseen'],'E5 scope changed')
    require(config['scope']['learned_checkpoint_count']==6 and config['scope']['deterministic_baseline_count']==6
            and config['scope']['collapsed_method_seed_tasks']==12,'E5 scope is current main plus six baselines, not all57')
    require(config['scope']['learned_training_seeds']==[0,1,2],'Require three actual learned seeds')
    require(config['weight_modes']=={'soft':'original serialized float32 probability, no hard threshold',
        'hard':'float(score >= frozen per-method per-seed output threshold)'},'Weight policy changed')
    require(config['threshold_policy']['retune_on_test'] is False and config['threshold_policy']['reuse_seed0_threshold_for_other_seeds'] is False,
            'Threshold retuning or seed substitution prohibited')
    root=Path(root)
    baseline=root/config['baseline_candidate']
    require(sha(baseline)==config['baseline_candidate_sha256'],'Baseline candidate fingerprint changed')
    require(set(config['scope']['method_roles'])=={'main','raw','smooth16','pointsam_mask'},'Unexpected E5 method scope')
    e=defaults(root/'src/srepair/eval/lbs_edit.py','evaluate_edit')
    expected={k:list(v) if isinstance(v,tuple) else v for k,v in e.items()}
    require(config['metric_defaults']==expected,'Metric defaults differ from executed code')
    tree=ast.parse((root/'src/srepair/eval/evaluate.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='edit_transforms')
    calls={n.func.id:n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ('stretch','bend')}
    values=lambda n:{k.arg:ast.literal_eval(k.value) for k in n.keywords if not isinstance(k.value,ast.Name)}
    stretch,bend=values(calls['stretch']),values(calls['bend'])
    op=config['operators'];require(op['stretch']['factor']==stretch['factor'] and op['stretch']['axis']==list(stretch['axis'])
       and op['bend']['angle_degrees']==bend['angle_degrees'] and op['bend']['axis']==list(bend['axis'])
       and op['bend']['bend_axis']==list(bend['bend_axis']),'Operator parameters differ from executed code')
    require(config['geometry']['pivot']=='[(min_x+max_x)/2, min_y, (min_z+max_z)/2]'
       and config['geometry']['span']=='max_y-min_y' and config['geometry']['computed_from']=='all original object points, without GT or predicted masks'
       and config['geometry']['independent_resampling_or_normalization'] is False,'Geometry frame changed')
    old=root/'scripts/analyze_c_e5_sensitivity.py'
    require(config['sensitivity']['background_taus']==list(constant(old,'TAUS'))
       and config['sensitivity']['original_tau']==e['max_non_target_rms_ratio']
       and config['sensitivity']['select_best_tau'] is False,'Sensitivity grid or original criterion changed')
    require(config['statistics']['bootstrap_resamples']==constant(old,'BOOTSTRAP')
       and config['statistics']['bootstrap_seed']==constant(old,'BOOTSTRAP_SEED')
       and config['statistics']['alpha']==.05 and config['statistics']['training_seed_std_ddof']==1,'Statistics changed')
    require(config['reporting']['continuous_metrics']==list(constant(old,'CONTINUOUS'))
       and config['reporting']['primary_success_population']=='valid targets only'
       and config['sensitivity']['curve_population']=='all registered targets; invalid and empty selections are failures',
       'Reporting populations changed')
    require(config['controls']['valid_gt_must_pass'] is True and config['controls']['empty_selection_is_failure'] is True
       and config['controls']['count_and_preserve_invalid_records'] is True,'GT/empty/invalid controls changed')
    if check_sources:
        require(set(config['source_sha256'])==set(SOURCES),'Source fingerprint is incomplete')
        for name,h in config['source_sha256'].items():require(SHA.fullmatch(h) and sha(root/name)==h,'Source changed: '+name)
    return config

def require_execution(config,receipt,config_sha,*,synthetic):
    if synthetic:
        require(receipt.get('synthetic_test') is True,'Synthetic source receipt required')
        return
    require(config['status']=='frozen' and isinstance(config['frozen_tag'],str) and config['frozen_tag'].strip()
       and isinstance(config['team_signoff'],dict) and all(config['team_signoff'].get(k) for k in ('A','B','C'))
       and config['test_access_authorized'] is True,'Candidate E5 config is not authorized for real test statistics')
    selected=config.get('selected_main_checkpoints')
    require(isinstance(selected,dict) and set(selected)=={'text','click'} and
            all(set(selected[p])=={'0','1','2'} for p in selected), 'Six signed main checkpoint bindings required')
    for protocol,by_seed in selected.items():
        for seed,binding in by_seed.items():
            require(SHA.fullmatch(binding.get('checkpoint_sha256','')) is not None and
                    type(binding.get('output_threshold')) in (int,float) and 0<binding['output_threshold']<1,
                    'Invalid signed main checkpoint or threshold')
    require(receipt.get('synthetic_test') is False and receipt.get('frozen_tag')==config['frozen_tag']
       and receipt.get('e5_config_sha256')==config_sha,'Task receipt is not bound to the signed E5 configuration')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);a=p.parse_args()
    c=validate(json.loads(a.config.read_text()));print(json.dumps({'valid':True,'status':c['status'],'test_access_authorized':False,'source_files':len(c['source_sha256'])}))
if __name__=='__main__':main()
