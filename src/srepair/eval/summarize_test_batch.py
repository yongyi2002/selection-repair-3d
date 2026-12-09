"""Aggregate a supplied frozen identity E4/E5 test receipt, without opening arrays.

The caller supplies methods/seeds/comparisons, manifest identity, thresholds,
per-object input/target-order contracts and hashes of completed C evaluations.
This module does not create or approve a production test registry. Non-identity
E1 transformations are intentionally unsupported. Synthetic and production
records cannot be mixed. Only JSON records/sidecars are read, never NPY files.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

from . import run_log
from .main_comparison import EDIT_FIELDS
from .predictions import file_sha256
from .stats import aggregate_target_records, summarize_runs, paired_comparison


GROUPS = (('seen', True), ('unseen', False))
EDIT_CELLS = ('stretch/soft', 'stretch/hard', 'bend/soft', 'bend/hard')
HASH = re.compile(r'[a-f0-9]{64}')
NAME = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*')
IDENTITY_FIELDS = ('format_version', 'object_id', 'protocol', 'split', 'shape', 'points_sha256',
                   'target_order_sha256', 'prompt_version', 'real_prompt_sha256', 'prompt_visibility_sha256')


def require(ok, message):
    if not ok: raise ValueError(message)


def load(path):
    path = Path(path)
    require(path.suffix in ('.json', '.jsonl'), 'Aggregator reads JSON metadata/records only')
    return json.loads(path.read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def resolve(path, base):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def check_receipt(receipt, *, synthetic, bootstrap):
    require(receipt.get('schema') == 'srepair_identity_test_batch_v1', 'Wrong frozen batch schema')
    require(receipt.get('synthetic_test') is synthetic, 'Batch/CLI synthetic marker mismatch')
    require(receipt.get('condition') == 'identity', 'Only identity E4/E5 is supported; E1 transforms require a separate protocol')
    require(bootstrap > 0 and (synthetic or bootstrap == 5000), 'Production aggregation requires exactly 5000 resamples')
    protocols = receipt['protocols']
    require(protocols and set(protocols) <= {'text', 'click'}, 'Invalid protocol declaration')
    expected = set()
    for protocol, specification in protocols.items():
        methods = specification['methods']
        require({'raw', 'smooth16', 'pointsam_mask'} <= set(methods), 'Declare the three common deterministic baselines')
        require(set(specification['baseline_thresholds']) == {'raw', 'smooth16'}, 'Bind the raw/smoothing reference policy')
        for method, config in methods.items():
            require(NAME.fullmatch(method) and config['kind'] in ('learned', 'deterministic'), 'Bad method declaration')
            seeds = config['seeds']
            require(seeds and all(isinstance(s, str) and NAME.fullmatch(s) for s in seeds)
                    and len(seeds) == len(set(seeds)), 'Empty or duplicate declared seeds')
            if config['kind'] == 'learned' and not synthetic:
                require(set(seeds) == {'0', '1', '2'}, 'Production learned methods require all three registered seeds')
            if method in ('raw', 'smooth16', 'pointsam_mask'):
                require(config['kind'] == 'deterministic', 'Common baselines cannot be labeled learned')
            require(set(config['thresholds']) == set(seeds)
                    and all(type(t) in (int, float) and math.isfinite(t) and 0 < t < 1 for t in config['thresholds'].values()),
                    'Freeze one output threshold for each declared method/seed')
            expected |= {(protocol, method, s) for s in seeds}
        comparisons = specification['comparisons']
        require(comparisons and len({(p['method'], p['baseline']) for p in comparisons}) == len(comparisons),
                'Declare nonduplicate comparisons')
        for pair in comparisons:
            require(pair['method'] in methods and pair['baseline'] in methods and pair['method'] != pair['baseline'],
                    'Unknown/self comparison')
    actual = [(t['protocol'], t['method'], t['seed']) for t in receipt['tasks']]
    require(len(actual) == len(set(actual)) and set(actual) == expected,
            'Task list is missing/duplicating declared methods or seeds')
    return expected


def manifest_contract(receipt, base):
    binding = receipt['manifest']; path = resolve(binding['path'], base)
    require(file_sha256(path) == binding['sha256'], 'Frozen manifest changed')
    document = load(path)
    require((document.get('synthetic_test') is True) is receipt['synthetic_test'], 'Manifest synthetic marker mismatch')
    selected = [r for r in document['objects'] if r['split'] == 'test']
    rows = {r['object_id']: r for r in selected}
    require(rows and len(rows) == len(selected), 'Empty/duplicate registered test objects')
    for oid, row in rows.items():
        require(NAME.fullmatch(oid) and type(row['seen']) is bool and isinstance(row['category'],str), 'Invalid manifest identity')
    for protocol, specification in receipt['protocols'].items():
        objects = specification['objects']
        require(set(objects) == set(rows), 'Protocol object contract differs from full test manifest')
        for oid, contract in objects.items():
            require(contract['category'] == rows[oid]['category'] and contract['seen'] is rows[oid]['seen'],
                    'Contract category/seen mismatch')
            identity = contract['identity']
            require(set(identity) == set(IDENTITY_FIELDS) and identity['object_id'] == oid
                    and identity['protocol'] == protocol and identity['split'] == 'test'
                    and identity['format_version'] == 1 and len(identity['shape']) == 2
                    and all(type(n) is int and n > 0 for n in identity['shape']), 'Invalid point/target-order contract')
            files = contract['input_sha256']
            gt = 'gt_mask_set.npy' if protocol == 'text' else 'gt_mask_instance.npy'
            vis = 'feat_vis.npy' if protocol == 'text' else 'prompt_vis_click.npy'
            require(set(files) == {'points.npy','meta.json',gt,vis,f'raw_prompt_{protocol}_logit.npy'}
                    and all(HASH.fullmatch(h) for h in files.values()), 'Incomplete input hash contract')
            require(identity['points_sha256'] == files['points.npy']
                    and identity['real_prompt_sha256'] == files[f'raw_prompt_{protocol}_logit.npy']
                    and identity['prompt_visibility_sha256'] == files[vis]
                    and HASH.fullmatch(identity['target_order_sha256']), 'Input and sidecar identity disagree')
    return rows


def normalized_rows(rows, objects, *, edit=False):
    expected = {(oid, str(i)) for oid,c in objects.items() for i in range(c['identity']['shape'][0])}
    actual = set(); result = []
    for row in rows:
        oid, target = row['object_id'], row['target_id']
        require(isinstance(target, str) and (oid,target) in expected and (oid,target) not in actual,
                'Missing, duplicate or invalid target index')
        actual.add((oid,target)); c = objects[oid]
        require(row['category'] == c['category'] and row['seen'] is c['seen'], 'Record group/category differs from manifest')
        if edit:
            evaluation = row['evaluation']
            require(type(evaluation['valid']) is bool and type(evaluation['success']) is bool,
                    'Invalid edit validity/success markers')
            require(not (evaluation['valid'] and evaluation['empty_selection'] and evaluation['success']),
                    'Empty selection cannot be an edit success')
            if evaluation['valid']:
                require(all(math.isfinite(float(evaluation[k])) for k in EDIT_FIELDS), 'Nonfinite valid edit metric')
        else:
            metrics = row['metrics']
            require(metrics['num_points'] == c['identity']['shape'][1]
                    and all(isinstance(v,(int,float)) and math.isfinite(v) for v in metrics.values()), 'Bad segmentation metrics')
        result.append(row)
    require(actual == expected, 'Per-target records do not cover the complete registered object/target set')
    return sorted(result, key=lambda r:(r['object_id'], int(r['target_id'])))


def prepared(rows, seen, *, edit=False):
    result=[]
    for r in rows:
        if r['seen'] is not seen: continue
        if edit:
            if not r['evaluation']['valid']: continue
            values={k:float(r['evaluation'][k]) for k in EDIT_FIELDS}
        else:
            values=dict(r['metrics']); values['empty_selection']=float(values['tp']+values['fp']==0)
        result.append({'object_id':r['object_id'],'category':r['category'],'target_id':r['target_id'],'metrics':values})
    return result


def fold_runs(records, kind):
    if kind == 'learned': return records
    first=next(iter(records.values()))
    require(all(canonical(value)==canonical(first) for value in records.values()),
            'Deterministic baseline changed across seed observations')
    return {'deterministic':first}


def required_files(task, objects):
    p, m = task['protocol'], task['source_method']
    return {'config.json','status.json','summary.json','input_hashes.json',f'{p}/summary.json',
            f'{p}/records.json',f'{p}/edit_records.json',f'{p}/edit_summary.json',f'{p}/gt_edit_controls.json'} | {
            f'predictions/{m}/{p}/{oid}.json' for oid in objects}


def recorded_log(config, task, base, synthetic):
    entry = config['test_log_entry']
    require(entry['extra']['synthetic_test'] is synthetic and entry['extra']['no_retuning'] is True
            and entry['config']['split']=='test' and entry['config']['entry_point']=='srepair.eval.evaluate'
            and entry['config_sha256']==digest(entry['config']) and entry['reason'].strip(), 'Unbound/invalid evaluation intent log')
    require(entry['config']['method_thresholds']==config['method_thresholds'], 'Logged thresholds differ from evaluation')
    source_log=resolve(task['evaluation_log'],base)
    require(source_log.suffix=='.jsonl', 'Evaluation log must be JSONL')
    matches=[json.loads(line) for line in source_log.read_text().splitlines() if line.strip()]
    require(sum(r==entry for r in matches)==1, 'Evaluation intent is missing or duplicated in the supplied append-only log')
    require(task['log_entry_sha256']==digest(entry), 'Frozen evaluation-log binding changed')


def learned_binding(task, base, synthetic, sidecars, threshold, cfg, manifest_sha256):
    binding=task.get('learned_binding')
    require(binding is not None, 'A learned task needs a checkpoint-bound seed/identity source')
    path=resolve(binding['path'],base)
    require(file_sha256(path)==binding['sha256'], 'Learned provenance changed')
    require(HASH.fullmatch(binding.get('expected_checkpoint_sha256','')),
            'Freeze the expected checkpoint SHA for every learned task')
    doc=load(path)
    if binding['kind']=='b_native_export':
        require(synthetic,'Production batches require the strict C test importer proof')
        seed=doc['config']['seed']
        require(doc['point_order']=='points.npy' and doc['evaluation_source']=='real', 'Unsupported native input contract')
        require(set(doc['objects'])==set(sidecars), 'Native source object set differs')
        for oid, sidecar in sidecars.items():
            require(doc['objects'][oid]['sha256']==sidecar['prediction_sha256']
                    and doc['objects'][oid]['shape']==sidecar['shape'], 'C bundle differs from native learned probabilities')
    elif binding['kind']=='c_import_metadata':
        seed=doc['seed']
        require(doc['synthetic_test'] is synthetic and doc['checkpoint_artifact_verified'] is True
                and doc['strict_state_dict_load'] is True and doc['complete_registered_test_split'] is True
                and doc['probabilities_modified'] is False and doc['threshold_retuned'] is False
                and doc['manifest_sha256']==manifest_sha256 and set(doc['object_ids'])==set(sidecars),
                'Importer identity, completeness or frozen-artifact proof mismatch')
        source_root=Path(cfg['external_predictions'][task['source_method']]).resolve()/task['protocol']
        require(path.parent==source_root,'Learned provenance is not the imported bundle actually supplied to C')
        for oid,sidecar in sidecars.items():
            original=load(path.parent/(oid+'.json'))
            require({k:original[k] for k in IDENTITY_FIELDS}=={k:sidecar[k] for k in IDENTITY_FIELDS}
                    and original['prediction_sha256']==sidecar['prediction_sha256']
                    and original['b_checkpoint_sha256']==binding['expected_checkpoint_sha256']
                    and original['frozen_output_threshold']==threshold and original['synthetic_test'] is synthetic,
                    'Evaluated learned probabilities differ from the strict imported checkpoint bundle')
    else:
        raise ValueError('Unknown learned provenance binding type')
    require(str(seed)==task['seed'] and doc['transform']=='identity' and doc['split']=='test'
            and doc['protocol']==task['protocol'] and doc['output_threshold']==threshold
            and doc['checkpoint_sha256']==binding['expected_checkpoint_sha256'],
            'Learned seed/condition/threshold/checkpoint binding mismatch')
    return {'path':str(path),'sha256':binding['sha256'],'checkpoint_sha256':doc['checkpoint_sha256'],'seed':seed}


def read_task(task, receipt, base):
    protocol, method, label=task['protocol'],task['method'],task['source_method']
    require(NAME.fullmatch(label), 'Unsafe source method label')
    specification=receipt['protocols'][protocol]; objects=specification['objects']
    root=resolve(task['output_root'],base)
    hashes=task['file_sha256']
    require(set(hashes)==required_files(task,objects), 'Receipt must bind every evaluation record and prediction sidecar JSON')
    documents={}
    for relative,expected in hashes.items():
        path=(root/relative).resolve()
        require(root in path.parents and path.suffix=='.json' and HASH.fullmatch(expected), 'Unsafe record binding')
        require(file_sha256(path)==expected, 'Frozen evaluation artifact changed: '+relative)
        documents[relative]=load(path)
    cfg,status=documents['config.json'],documents['status.json']; synthetic=receipt['synthetic_test']
    require(cfg['split']=='test' and cfg['synthetic_test'] is synthetic and cfg['test_semantic_evaluation'] is (not synthetic)
            and cfg['training_performed'] is False and cfg['edits'] is True and cfg['threshold_rule']=='>='
            and protocol in cfg['protocols'] and set(cfg['object_ids'])==set(objects)
            and status.get('complete') is True and status.get('test_split_executed') is True
            and status.get('synthetic_test') is synthetic and status.get('test_evaluated') is (not synthetic),
            'Evaluation is incomplete, wrong-split, or mixes synthetic/production results')
    expected_groups={g:sorted(o for o,c in objects.items() if c['seen'] is seen) for g,seen in GROUPS}
    require(cfg['object_groups']==expected_groups, 'Evaluation dropped or changed a seen/unseen group')
    threshold=specification['methods'][method]['thresholds'][task['seed']]
    require(cfg['method_thresholds'].get(label)==threshold
            and all(cfg['method_thresholds'].get(m)==t for m,t in specification['baseline_thresholds'].items()),
            'Frozen method/raw-reference thresholds differ from the evaluation')
    require(task['summary_sha256']==hashes[f'{protocol}/summary.json'], 'Explicit summary hash mismatch')
    require(documents['summary.json'][protocol]==documents[f'{protocol}/summary.json'], 'Top-level and protocol summaries differ')
    recorded_log(cfg,task,base,synthetic)
    sidecars={}
    for oid,contract in objects.items():
        require(documents['input_hashes.json'][oid][protocol]==contract['input_sha256'], 'Evaluation source input hashes differ')
        sidecar=documents[f'predictions/{label}/{protocol}/{oid}.json']
        require({k:sidecar[k] for k in IDENTITY_FIELDS}==contract['identity']
                and HASH.fullmatch(sidecar['prediction_sha256']), 'Prediction point/target order differs from frozen contract')
        sidecars[oid]=sidecar
    mask=normalized_rows(documents[f'{protocol}/records.json'][label],objects)
    edits={cell:normalized_rows(documents[f'{protocol}/edit_records.json'][label+'/'+cell],objects,edit=True) for cell in EDIT_CELLS}
    for group,seen in GROUPS:
        selected=prepared(mask,seen)
        saved_group=documents[f'{protocol}/summary.json'][group]
        if selected:
            actual=aggregate_target_records(selected); saved=saved_group[label]
            require(saved['n_objects']==actual['n_objects'] and saved['n_targets']==actual['n_targets']
                    and all(abs(actual['category_macro'][m]-saved['mean'][m])<=1e-12 for m in saved['mean']),
                    'Stored segmentation summary differs from hashed per-target records')
        else: require(saved_group is None,'Absent group is not explicitly null')
        for cell,rows in edits.items():
            selected=prepared(rows,seen,edit=True)
            group_rows=[r for r in rows if r['seen'] is seen]
            if not group_rows: continue
            saved=documents[f'{protocol}/edit_summary.json'][group][label+'/'+cell]
            require(saved['valid_targets']==len(selected) and saved['invalid_targets']==len(group_rows)-len(selected), 'Invalid edit denominator changed')
            if selected:
                actual=aggregate_target_records(selected)
                require(all(abs(actual['category_macro'][m]-saved['summary']['mean'][m])<=1e-12 for m in EDIT_FIELDS), 'Stored edit summary differs from records')
            else: require(saved['summary'] is None,'Empty valid edit set should have null summary')
    binding=None
    if specification['methods'][method]['kind']=='learned':
        binding=learned_binding(task,base,synthetic,sidecars,threshold,cfg,receipt['manifest']['sha256'])
    controls=documents[f'{protocol}/gt_edit_controls.json']
    expected_controls={(oid,i,op) for oid,c in objects.items() for i in range(c['identity']['shape'][0]) for op in ('stretch','bend')}
    actual_controls={(c['object_id'],c['target_id'],c['operator']) for c in controls}
    require(actual_controls==expected_controls and len(controls)==len(expected_controls)
        and all(c['seen'] is objects[c['object_id']]['seen']
        and (not c['evaluation']['valid'] or c['evaluation']['success']) for c in controls), 'GT edit controls are incomplete or failed')
    validity={(c['object_id'],str(c['target_id']),c['operator']):c['evaluation']['valid'] for c in controls}
    for cell,rows in edits.items():
        require(all(r['evaluation']['valid'] is validity[(r['object_id'],r['target_id'],cell.split('/')[0])] for r in rows),
                'Predicted-mask edit validity differs from the common GT geometry control')
    return {'mask':mask,'edits':edits,'controls':controls,'learned_binding':binding,
            'output_root':str(root),'file_sha256':hashes,'threshold':threshold,
            'evaluation_code_sha256':cfg['evaluation_code_sha256']}


def aggregate(receipt, admitted, *, bootstrap, seed):
    tables={}
    for protocol,spec in receipt['protocols'].items():
        methods=spec['methods']; tables[protocol]={}
        controls=None
        for task in receipt['tasks']:
            if task['protocol']!=protocol:continue
            current=admitted[(protocol,task['method'],task['seed'])]['controls']
            if controls is None:controls=current
            require(canonical(current)==canonical(controls),'GT edit controls differ across methods/seeds')
        for group,seen in GROUPS:
            masks={}; edit_data={cell:{} for cell in EDIT_CELLS}; invalid={cell:{} for cell in EDIT_CELLS}
            for method,setting in methods.items():
                entries={s:admitted[(protocol,method,s)] for s in setting['seeds']}
                masks[method]=fold_runs({s:prepared(v['mask'],seen) for s,v in entries.items()},setting['kind'])
                for cell in EDIT_CELLS:
                    # Compare original validity/empty records for deterministic runs too.
                    fold_runs({s:[r for r in v['edits'][cell] if r['seen'] is seen] for s,v in entries.items()},setting['kind'])
                    edit_data[cell][method]=fold_runs({s:prepared(v['edits'][cell],seen,edit=True) for s,v in entries.items()},setting['kind'])
                    invalid[cell][method]={s:sum(r['seen'] is seen and not r['evaluation']['valid'] for r in v['edits'][cell]) for s,v in entries.items()}
            if not next(iter(next(iter(masks.values())).values())):
                tables[protocol][group]=None;continue
            table={'segmentation':{m:summarize_runs(d,num_resamples=bootstrap,seed=seed) for m,d in masks.items()},
                   'paired_segmentation':[],'edits':{},'paired_edits':{},'invalid_edit_targets':invalid}
            for pair in spec['comparisons']:
                table['paired_segmentation'].append({**pair,**paired_comparison(masks[pair['method']],masks[pair['baseline']],num_resamples=bootstrap,seed=seed)})
            for cell,method_data in edit_data.items():
                signatures=[{(r['object_id'],r['target_id']) for r in rows} for d in method_data.values() for rows in d.values()]
                require(all(s==signatures[0] for s in signatures),'Valid edit target populations differ across methods/seeds')
                table['edits'][cell]={m:summarize_runs(d,num_resamples=bootstrap,seed=seed) if signatures[0] else None for m,d in method_data.items()}
                table['paired_edits'][cell]=[{**pair,**paired_comparison(method_data[pair['method']],method_data[pair['baseline']],num_resamples=bootstrap,seed=seed)}
                    for pair in spec['comparisons']] if signatures[0] else []
            table['gt_controls']={'checks':sum(c['seen'] is seen for c in controls),
                'valid':sum(c['seen'] is seen and c['evaluation']['valid'] for c in controls),
                'valid_passed':sum(c['seen'] is seen and c['evaluation']['valid'] and c['evaluation']['success'] for c in controls)}
            tables[protocol][group]=table
    return tables


def run(batch, output, reason, *, log_path=None, synthetic=False, bootstrap=5000, seed=20261126):
    batch,output=Path(batch).resolve(),Path(output).resolve(); base=batch.parent
    require(not output.exists(),'Refusing to overwrite a batch summary')
    require(isinstance(reason,str) and reason.strip(),'A descriptive --reason is required')
    require(not synthetic or log_path is not None,'Synthetic statistics require an isolated --run-log')
    receipt=load(batch);check_receipt(receipt,synthetic=synthetic,bootstrap=bootstrap)
    # Log intent before reading the referenced manifest/evaluation records.
    entry=run_log.log_test_run(reason,{'entry_point':'srepair.eval.summarize_test_batch',
        'batch':str(batch),'batch_sha256':file_sha256(batch),'output':str(output),'condition':'identity',
        'bootstrap':bootstrap,'bootstrap_seed':seed},extra={'synthetic_test':synthetic,
        'stage':'statistics_only','test_arrays_read':False,'no_retuning':True},log_path=log_path)
    manifest_contract(receipt,base)
    admitted={}
    for task in receipt['tasks']:
        key=(task['protocol'],task['method'],task['seed']);admitted[key]=read_task(task,receipt,base)
    tables=aggregate(receipt,admitted,bootstrap=bootstrap,seed=seed)
    summary={'schema':'srepair_identity_test_summary_v1','complete':True,'condition':'identity',
        'created_utc':datetime.now(timezone.utc).isoformat(),'synthetic_test':synthetic,
        'final_test_evaluated':not synthetic,'statistics_only':True,'test_arrays_read':False,
        'bootstrap_resamples':bootstrap,'smoke_only':synthetic,'batch_sha256':file_sha256(batch),
        'manifest_sha256':receipt['manifest']['sha256'],'log_entry':entry,'tables':tables,
        'tasks':[{'protocol':p,'method':m,'seed':s,**{k:v for k,v in a.items() if k not in ('mask','edits','controls')}} for (p,m,s),a in admitted.items()],
        'source_sha256':{str(p.name):file_sha256(p) for p in (Path(__file__),Path(__file__).with_name('stats.py'))},
        'limitations':['Only the supplied identity E4/E5 methods/seeds are covered; this does not rehearse all E1 transforms or the full 78/81-configuration registry.',
            'Per-target JSON and sidecar provenance are verified; original input/prediction arrays are not reopened or independently rescored here.',
            'Target means are formed per object, training seeds averaged before within-category object bootstrap, then categories weighted equally.',
            'Deterministic baseline repetitions are verified equal and folded to one run; seed uncertainty is reported separately from object CIs.',
            'Point-SAM pretraining object overlap remains unresolved; E5 metrics do not establish mesh topology or physical quality.']}
    if synthetic:summary['limitations'].insert(0,'Synthetic seen/unseen labels are artificial; these numbers must never enter a production test table.')
    output.mkdir(parents=True,exist_ok=False)
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    lines=['# Identity E4/E5 batch statistics','','**Synthetic smoke only; not final-test evidence.**' if synthetic else 'Frozen test evaluation records; statistics-only aggregation.',
           '',f'Completed {len(admitted)} declared method/seed tasks; {bootstrap} bootstrap samples.',
           '', '| Protocol | Group | Method | Seeds after collapse | IoU | 95% object CI |', '|---|---|---|---:|---:|---|']
    for protocol,groups in tables.items():
        for group,table in groups.items():
            if table is None:continue
            for method,stats in table['segmentation'].items():
                lines.append(f"| {protocol} | {group} | {method} | {stats['n_seeds']} | {stats['mean']['iou']:.6f} | {stats['ci']['iou']} |")
    lines+=['',*['- '+line for line in summary['limitations']]]
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=Path,required=True,help='Externally supplied frozen identity task receipt')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reason',required=True)
    parser.add_argument('--run-log',type=Path)
    parser.add_argument('--synthetic-test',action='store_true')
    parser.add_argument('--bootstrap',type=int,default=5000)
    parser.add_argument('--seed',type=int,default=20261126)
    args=parser.parse_args(argv)
    result=run(args.batch,args.output,args.reason,log_path=args.run_log,synthetic=args.synthetic_test,bootstrap=args.bootstrap,seed=args.seed)
    print(json.dumps({'complete':result['complete'],'synthetic_test':result['synthetic_test'],
                      'tasks':len(result['tasks']),'output':str(args.output)},indent=2))


if __name__=='__main__': main()
