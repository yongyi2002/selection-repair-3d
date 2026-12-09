#!/usr/bin/env python3
"""Read-only, standard-library extraction of completed frozen result summaries.

No original object, GT, prediction array or checkpoint is opened. No fitting,
threshold selection, bootstrap, best-tau search or automatic test discovery.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,re
from datetime import datetime,timezone
from pathlib import Path

METRICS=('iou','precision','recall')
METHODS=('main','raw','smooth16','pointsam_mask')
PROTOCOLS=('text','click');GROUPS=('seen','unseen')
CELLS=('stretch/soft','stretch/hard','bend/soft','bend/hard')
TAUS=(.002,.005,.01,.02,.05)
Q1_ARMS={'text':('B03','B13','B14','B15'),'click':('B16','B17','B18','B19')}
Q1_NAMES=('raw','binary','rank','augment')
E7={'text':(('p025','B09'),('p050','B10'),('p100','B01')),
    'click':(('p025','B11'),('p050','B12'),('p100','B02'))}

def require(ok,message):
 if not ok:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read_complete_summary(path):
 # Frozen writers place schema/complete first. Read that admission prefix before
 # loading any table body, and refuse partial test output rather than discover it.
 prefix=''
 pattern=re.compile(r'^\s*\{\s*"schema"\s*:\s*"[^"\n]+"\s*,\s*"complete"\s*:\s*(true|false)\s*[,}]')
 with Path(path).open() as handle:
  for _ in range(4096):
   char=handle.read(1)
   if not char:break
   prefix+=char
   match=pattern.match(prefix)
   if match:
    require(match.group(1)=='true','Incomplete result: table body is not opened')
    value=read(path);require(value.get('complete') is True,'Completion changed during read');return value
 raise ValueError('Missing frozen completion header; table body is not opened')
def finite(value):return type(value) in (int,float) and math.isfinite(value)
def metric_row(table,metric,**context):
 if table is None:return {**context,'metric':metric,'available':False,'mean':None,'ci_low':None,'ci_high':None,'n_objects':0,'n_targets':0,'n_seeds':0,'seed_std':None}
 value=table['mean'][metric];ci=table['ci'][metric]
 require(finite(value) and len(ci)==2 and all(finite(x) for x in ci) and ci[0]<=ci[1],'Invalid reported metric/CI')
 return {**context,'metric':metric,'available':True,'mean':value,'ci_low':ci[0],'ci_high':ci[1],
         **{key:table[key] for key in ('n_objects','n_targets','n_seeds')},'seed_std':table['seed_std'][metric]}

def pair_row(table,method,baseline,metric,**context):
 """Use an existing frozen pair; sign inversion also reverses interval endpoints."""
 direct=[p for p in table['paired_same_condition'] if p['method']==method and p['baseline']==baseline]
 inverse=[p for p in table['paired_same_condition'] if p['method']==baseline and p['baseline']==method]
 require(len(direct)+len(inverse)==1,'Missing/ambiguous frozen comparison: '+method+'-'+baseline)
 source=(direct or inverse)[0];sign=1 if direct else -1
 ci=source['paired_ci'][metric];mean=sign*source['mean'][metric]
 low,high=(ci if sign==1 else [-ci[1],-ci[0]])
 require(all(finite(x) for x in (mean,low,high)) and low<=high,'Invalid paired summary')
 return {**context,'method':method,'baseline':baseline,'metric':metric,'mean_difference':mean,
         'ci_low':low,'ci_high':high,'n_objects':source['n_objects'],'n_targets':source['n_targets'],
         'method_n_seeds':source['method_n_seeds'] if sign==1 else source['baseline_n_seeds'],
         'baseline_n_seeds':source['baseline_n_seeds'] if sign==1 else source['method_n_seeds'],
         'source_pair':source['method']+'-'+source['baseline'],'source_sign':sign,'unit':'fraction difference'}

def validate_completion(native,downstream,mode):
 require(mode in ('val','test'),'Reporting supports explicit val or completed test only')
 require(native.get('complete') is True and downstream.get('complete') is True,'Incomplete result: reporting refused')
 require(native.get('mode')==downstream.get('mode')==mode,'Wrong source split/mode')
 require(native.get('synthetic_test') is False and downstream.get('synthetic_test') is False,'Synthetic results cannot enter scientific tables')
 require(native['checkpoint_count']==57 and native['condition_cells']==249 and downstream['task_count']==12,'Incomplete registered inventory')
 for key in ('execution_tag','execution_commit','execution_config_sha256'):
  require(native[key]==downstream[key],'Mixed execution provenance: '+key)
 require(native['execution_tag']=='freeze-2026-11-28','Unexpected freeze tag')
 require(native['real_test_arrays_read'] is (mode=='test') and downstream['test_evaluated'] is (mode=='test'),'Mode is not the actual evaluation meaning')
 require(not native['model_training_performed'] and not native['threshold_or_pca_refitted'] and
         not downstream['training_performed'] and not downstream['thresholds_refitted'],'Training/refitting occurred during evaluation')


def extract(native_path,downstream_path,mode):
 native_path,downstream_path=Path(native_path).resolve(),Path(downstream_path).resolve()
 n,d=read_complete_summary(native_path),read_complete_summary(downstream_path)
 validate_completion(n,d,mode)  # Refuse incomplete test before opening subsidiary tables.
 require(Path(d['native_summary']['path']).resolve()==native_path and d['native_summary']['sha256']==sha(native_path),'Downstream references a different native result')
 aggregate_path=downstream_path.parent/'aggregate/summary.json';sensitivity_path=downstream_path.parent/'sensitivity/summary.json'
 require(sha(aggregate_path)==d['aggregate_sha256'] and sha(sensitivity_path)==d['sensitivity_sha256'],'Frozen aggregate or sensitivity changed')
 a,s=read_complete_summary(aggregate_path),read_complete_summary(sensitivity_path)
 require(a.get('complete') is True and s.get('complete') is True,'Incomplete subsidiary statistics')
 require(s['background_taus']==list(TAUS) and s['best_tau_selected'] is False,'Sensitivity grid was altered or selected')
 tables={name:[] for name in ('e4','e4_category_means','e4_paired_raw_smooth','pointsam_mean_differences',
     'q2_dino','q2_text_controls','q2_category_mean_differences','q3_real_minus_sim','e7','e7_subset_minus_p100',
     'q1_all_conditions','q1_same_condition_differences','e5_continuous','e5_strict','e5_sensitivity_all_taus',
     'e5_paired_descriptive','e5_invalid_and_gt_counts')}
 absent=[];run_lookup={(r['arm'],r['seed']):r for r in n['runs']}
 for protocol in PROTOCOLS:
  require(set(a['tables'][protocol])==set(GROUPS),'Missing declared group')
  for group in GROUPS:
   group_table=a['tables'][protocol][group]
   if group_table is None:
    require(mode=='val' and group=='unseen','Missing production/seen result group')
    absent.append({'protocol':protocol,'group':group,'reason':'No unseen categories in validation by design'});continue
   native_table=n['statistics']['tables'][protocol]['identity'][group]
   require(native_table is not None and set(group_table['segmentation'])==set(METHODS),'Missing E4 method/group')
   for method in METHODS:
    table=group_table['segmentation'][method]
    require(table['n_objects']==(55 if group=='seen' else 100),'Wrong seen/unseen population')
    for metric in METRICS:tables['e4'].append(metric_row(table,metric,protocol=protocol,group=group,method=method,unit='fraction'))
    for category,cat in table['categories'].items():
     for metric in METRICS:tables['e4_category_means'].append({'protocol':protocol,'group':group,'method':method,'category':category,'metric':metric,'mean':cat['metrics'][metric],'n_objects':cat['n_objects'],'ci_available':False})
   for metric in METRICS:
    tables['pointsam_mean_differences'].append({'protocol':protocol,'group':group,'metric':metric,
      'main_mean':group_table['segmentation']['main']['mean'][metric],
      'pointsam_mean':group_table['segmentation']['pointsam_mask']['mean'][metric],
      'mean_difference':group_table['segmentation']['main']['mean'][metric]-group_table['segmentation']['pointsam_mask']['mean'][metric],
      'unit':'fraction difference','interpretation':'Mean ordering only; no paired superiority claim'})
   for pair in group_table['paired_segmentation']:
    if pair['baseline']=='pointsam_mask':continue
    for metric in METRICS:tables['e4_paired_raw_smooth'].append({'protocol':protocol,'group':group,'method':pair['method'],'baseline':pair['baseline'],'metric':metric,'mean_difference':pair['mean'][metric],'ci_low':pair['paired_ci'][metric][0],'ci_high':pair['paired_ci'][metric][1],'unit':'fraction difference'})
   main,no_dino=('B01','B03') if protocol=='text' else ('B02','B04')
   for metric in METRICS:
    tables['q2_dino'].append(pair_row(native_table,main,no_dino,metric,protocol=protocol,group=group,
       scope='text small 4000' if protocol=='text' else 'click PointNet++ 8000'))
    real,sim=('B03','B07') if protocol=='text' else ('B04','B08')
    tables['q3_real_minus_sim'].append(pair_row(native_table,real,sim,metric,protocol=protocol,group=group,orientation='real-minus-sim, identity only'))
   cat_main=native_table['methods'][main]['categories'];cat_no=native_table['methods'][no_dino]['categories']
   require(set(cat_main)==set(cat_no),'DINO category populations differ')
   for category in cat_main:
    for metric in METRICS:tables['q2_category_mean_differences'].append({'protocol':protocol,'group':group,'category':category,'metric':metric,'dino_mean':cat_main[category]['metrics'][metric],'no_dino_mean':cat_no[category]['metrics'][metric],'mean_difference':cat_main[category]['metrics'][metric]-cat_no[category]['metrics'][metric],'n_objects':cat_main[category]['n_objects'],'ci_available':False,'interpretation':'Descriptive category means; no new per-category bootstrap'})
   if protocol=='text':
    for control,label in (('B05','parameter-matched no DINO'),('B06','shuffled DINO')):
     for metric in METRICS:tables['q2_text_controls'].append(pair_row(native_table,'B01',control,metric,protocol=protocol,group=group,control=label,scope='Text small network only; not a capacity control for click PointNet++'))
   for level,arm in E7[protocol]:
    counts={r['n_train_objects'] for r in n['runs'] if r['arm']==arm};require(len(counts)==1,'E7 subset count differs across seeds')
    for metric in METRICS:tables['e7'].append(metric_row(native_table['methods'][arm],metric,protocol=protocol,group=group,level=level,arm=arm,n_train_objects=next(iter(counts)),training_steps=run_lookup[(arm,0)]['steps'],unit='fraction'))
    if level!='p100':
     for metric in METRICS:tables['e7_subset_minus_p100'].append(pair_row(native_table,arm,main,metric,protocol=protocol,group=group,level=level,orientation='subset-minus-p100'))
   raw_arm,*other_arms=Q1_ARMS[protocol]
   conditions=run_lookup[(raw_arm,0)]['transforms'];require(len(conditions)==9,'E1 must have all nine frozen conditions')
   for condition in conditions:
    t=n['statistics']['tables'][protocol][condition][group];require(t is not None,'Missing Q1 condition/group')
    for arm,label in zip(Q1_ARMS[protocol],Q1_NAMES):
     for metric in METRICS:tables['q1_all_conditions'].append(metric_row(t['methods'][arm],metric,protocol=protocol,group=group,condition=condition,representation=label,arm=arm,unit='fraction'))
     if arm!=raw_arm:
      for metric in METRICS:tables['q1_same_condition_differences'].append(pair_row(t,arm,raw_arm,metric,protocol=protocol,group=group,condition=condition,representation=label))
   for cell in CELLS:
    operator,weight_mode=cell.split('/');require(cell in group_table['edits'],'Missing E5 cell')
    for method in METHODS:
     for metric in ('success','empty_selection','failed_completion','failed_target_nrmse','failed_non_target_rms'):
      tables['e5_strict'].append(metric_row(group_table['edits'][cell][method],metric,protocol=protocol,group=group,operator=operator,weight_mode=weight_mode,method=method,population='valid targets only',background_tau=.002))
     tables['e5_invalid_and_gt_counts'].append({'protocol':protocol,'group':group,'operator':operator,'weight_mode':weight_mode,'method':method,'invalid_by_seed':group_table['invalid_edit_targets'][cell][method],'gt_control_checks':group_table['gt_controls']['checks'],'valid_gt_controls':group_table['gt_controls']['valid'],'valid_gt_controls_passed':group_table['gt_controls']['valid_passed'],'note':'Preserve seed counts; do not sum duplicated deterministic runs as independent samples'})
 tables['e5_continuous']=[dict(row) for row in s['continuous']]
 tables['e5_sensitivity_all_taus']=[dict(row) for row in s['sensitivity']]
 tables['e5_paired_descriptive']=[{**row,'interpretation':('Descriptive mean/CI only; no Point-SAM superiority claim' if row['baseline']=='pointsam_mask' else 'Frozen paired object-bootstrap contrast')} for row in s['paired']]
 for protocol in PROTOCOLS:
  for group in GROUPS:
   if a['tables'][protocol][group] is None:continue
   for operator,weight_mode in (cell.split('/') for cell in CELLS):
    for method in METHODS:
     for population in ('all_targets','valid_only_diagnostic'):
      rows=[r for r in tables['e5_sensitivity_all_taus'] if r['protocol']==protocol and r['group']==group and r['operator']==operator and r['weight_mode']==weight_mode and r['method']==method and r['population']==population]
      has_valid=a['tables'][protocol][group]['edits'][operator+'/'+weight_mode][method] is not None
      if population=='valid_only_diagnostic' and not has_valid:
       require(not rows,'Undefined valid-only sensitivity must not be zero-filled');continue
      require(len(rows)==5 and sorted(r['tau'] for r in rows)==list(TAUS),'Missing/duplicate E5 sensitivity tolerance')
      rows=sorted(rows,key=lambda r:r['tau'])
      require(all(rows[i]['mean']<=rows[i+1]['mean']+1e-12 for i in range(4)),'Nonmonotone success curve')
     continuous=[r for r in tables['e5_continuous'] if r['protocol']==protocol and r['group']==group and r['operator']==operator and r['weight_mode']==weight_mode and r['method']==method]
     has_valid=a['tables'][protocol][group]['edits'][operator+'/'+weight_mode][method] is not None
     require(({r['metric'] for r in continuous}=={'completion','target_nrmse','non_target_rms_over_height'}) if has_valid else not continuous,'Missing or zero-filled undefined E5 continuous metric')
 return {'schema':'srepair_fixed_reporting_tables_v1','complete':True,'mode':mode,
   'created_utc':datetime.now(timezone.utc).isoformat(),'execution_tag':n['execution_tag'],'execution_commit':n['execution_commit'],'execution_config_sha256':n['execution_config_sha256'],
   'unit_conventions':{'scores':'fractions; Markdown displays percent','differences':'fraction differences; Markdown displays percentage points','E5':'Original frozen units; no rescaling of completion/NRMSE/background-height ratio'},
   'selected_main_configs':{'text':'B01: small + DINO, raw real prompts, 4000 updates','click':'B02: PointNet++ + DINO, raw real prompts, 8000 updates'},
   'absent_groups':absent,'tables':tables,'row_counts':{name:len(rows) for name,rows in tables.items()},
   'source_sha256':{str(p):sha(p) for p in (native_path,downstream_path,aggregate_path,sensitivity_path)},
   'original_object_arrays_read':False,'probability_values_read':False,'bootstrap_recomputed':False,
   'threshold_or_tau_selected':False,
   'notes':['Text Q3 B07-minus-B03 source comparison is inverted, including CI endpoint order, to report real-minus-sim.',
    'E7 uses B same-host text4000/click8000 runs; no AWS4000 supplementary curve is mixed in.',
    'Q1 uses raw-trained B03/B16 under the same one of all nine conditions, not main or untransformed raw prompt.',
    'Point-SAM segmentation comparison is a mean difference only; no paired superiority claim is generated.',
    'Text parameter/shuffled controls do not establish a click PointNet++ capacity control.',
    'Strict success and continuous E5 use valid targets; sensitivity all-target and valid-only diagnostic populations remain distinct.',
    'All five fixed tolerances and all four operator/weight cells are retained; original strict tau0.002 is unchanged.',
    'CIs condition on frozen models/seeds/categories; they do not include model-selection or training-seed uncertainty.']}


def csv_dump(path,rows):
 if not rows:return
 fields=list(dict.fromkeys(key for row in rows for key in row))
 with Path(path).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
  for row in rows:writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})

def display(row,delta=False):
 if not row.get('available',True):return 'not available'
 value=row['mean_difference'] if delta else row['mean'];scale=100
 return f"{value*scale:.2f} [{row['ci_low']*scale:.2f}, {row['ci_high']*scale:.2f}]"

def markdown(result):
 t=result['tables'];lines=['# Fixed frozen-result tables', '',f"Mode: **{result['mode']}**. Tag: `{result['execution_tag']}`; commit `{result['execution_commit']}`.",
  '', 'Text main: small + DINO, 4000 updates. Click main: PointNet++ + DINO, 8000 updates. Text targets all same-name instances; click targets the selected instance.',
  '', 'These tables extract completed frozen JSON only. They do not refit, rescore arrays, recompute bootstrap, select a tolerance or rank cases.',
  '', '## E4: category-macro scores (%) and existing 95% object intervals', '', '| Protocol | Group | Method | IoU | Precision | Recall |', '|---|---|---|---|---|---|']
 for protocol in PROTOCOLS:
  for group in GROUPS:
   for method in METHODS:
    rows={r['metric']:r for r in t['e4'] if (r['protocol'],r['group'],r['method'])==(protocol,group,method)}
    if rows:lines.append('| '+ ' | '.join([protocol,group,method,*[display(rows[m]) for m in METRICS]])+' |')
 lines+=['','## Point-SAM comparison: mean differences only','','| Protocol | Group | Main minus Point-SAM IoU (pp) |','|---|---|---:|']
 for row in t['pointsam_mean_differences']:
  if row['metric']=='iou':lines.append(f"| {row['protocol']} | {row['group']} | {100*row['mean_difference']:.2f} |")
 lines+=['','This is a mean ordering, not a paired superiority claim. Point-SAM uses official pretrained weights and its pretraining-object overlap is unresolved.',
  '', '## Native research contrasts: IoU differences (pp)', '', '| Question | Protocol | Group | Contrast | Mean and frozen CI |','|---|---|---|---|---|']
 for name,question in (('q2_dino','Q2'),('q2_text_controls','Q2 text control'),('q3_real_minus_sim','Q3 real-minus-sim')):
  for row in t[name]:
   if row['metric']=='iou':lines.append(f"| {question} | {row['protocol']} | {row['group']} | {row['method']} − {row['baseline']} | {display(row,True)} |")
 lines+=['','## E7: data fraction; category-macro IoU (%)','','| Protocol | Group | Level | Train objects | Updates | Mean and CI |','|---|---|---|---:|---:|---|']
 for row in t['e7']:
  if row['metric']=='iou':lines.append(f"| {row['protocol']} | {row['group']} | {row['level']} | {row['n_train_objects']} | {row['training_steps']} | {display(row)} |")
 lines+=['','## Complete appendices','','- `q1_all_conditions.csv` and `q1_same_condition_differences.csv`: all nine conditions and both protocols, with each raw-trained same-condition reference.',
  '- `e5_continuous.csv`: completion, target NRMSE, background RMS/height for every method/operator/weight/group.',
  '- `e5_strict.csv`: unchanged original strict success and failure criteria; valid-target population.',
  '- `e5_sensitivity_all_taus.csv`: every tau 0.002/0.005/0.01/0.02/0.05, all-target and valid-only diagnostic populations, without choosing a tau.',
  '- `e5_paired_descriptive.csv`: all source contrasts, clearly marked descriptive for Point-SAM.',
  '- `e5_invalid_and_gt_counts.csv`: original invalid-by-seed and GT control counts; no pooling of seeds as independent examples.',
  '', '## Scope notes','',*['- '+note for note in result['notes']]]
 if result['absent_groups']:lines+=['','Unseen validation groups are absent by design; no unseen validation score is manufactured.']
 return '\n'.join(lines)+'\n'


def run(native,downstream,mode,output):
 output=Path(output).resolve();require(not output.exists(),'Refusing to overwrite extracted evidence')
 result=extract(native,downstream,mode)
 output.mkdir(parents=True)
 result['extractor_sha256']=sha(__file__)
 (output/'TABLES.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 for name,rows in result['tables'].items():csv_dump(output/(name+'.csv'),rows)
 (output/'REPORT.md').write_text(markdown(result))
 (output/'EXTRACTION_RECEIPT.json').write_text(json.dumps({k:v for k,v in result.items() if k!='tables'},indent=2)+'\n')
 return result

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--native',type=Path,required=True);p.add_argument('--downstream',type=Path,required=True)
 p.add_argument('--mode',choices=('val','test'),required=True);p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();r=run(a.native,a.downstream,a.mode,a.output)
 print(json.dumps({'complete':r['complete'],'mode':r['mode'],'row_counts':r['row_counts'],'source_sha256':r['source_sha256']},indent=2))
if __name__=='__main__':main()
