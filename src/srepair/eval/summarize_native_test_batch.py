"""Audit native B test exports for every checkpoint-registered transform.

No original test object file or GT array is reopened. Probability NPY files are
checksummed and their headers inspected, not loaded as values. IoU/P/R come from
hash-bound B per-target records: their aggregation, not their GT scoring, is
independently recomputed. Checkpoint metadata is read with weights_only=True;
there is no forward pass, training, threshold selection or checkpoint mutation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import torch

from . import run_log
from .predictions import file_sha256
from .stats import aggregate_target_records, summarize_runs, paired_comparison

METRICS = ('iou', 'precision', 'recall')
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')
SHA = re.compile(r'[a-f0-9]{64}')


def require(value, message):
    if not value: raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def resolve(path, base):
    path=Path(path)
    return path.resolve() if path.is_absolute() else (base/path).resolve()


def validate_receipt(receipt, synthetic, bootstrap):
    require(receipt.get('schema')=='srepair_native_test_batch_v1'
            and receipt.get('synthetic_test') is synthetic, 'Wrong schema or synthetic marker')
    require(bootstrap>0 and (synthetic or bootstrap==5000), 'Production requires 5000 resamples')
    expected=set()
    require(receipt['protocols'] and set(receipt['protocols'])<={'text','click'}, 'Invalid protocol registry')
    for protocol,spec in receipt['protocols'].items():
        require(spec['methods'], 'Empty method registry')
        for method,m in spec['methods'].items():
            require(NAME.fullmatch(method) and m['seeds'] and len(set(m['seeds']))==len(m['seeds'])
                    and all(isinstance(s,str) and s.isdigit() for s in m['seeds']), 'Bad method/seed registry')
            require(synthetic or set(m['seeds'])=={'0','1','2'}, 'Production requires all three learned seeds')
            conditions=m['conditions']
            require(conditions and conditions[0]=='identity' and len(set(conditions))==len(conditions)
                    and all(NAME.fullmatch(c) for c in conditions), 'Conditions must be safe, unique, and start with identity')
            require(m['representation'] in ('raw','binary','rank','augment'), 'Unexpected input representation')
            expected|={(protocol,method,s) for s in m['seeds']}
        pairs=spec['comparisons']
        require(len({(p['method'],p['baseline']) for p in pairs})==len(pairs),'Duplicate pairwise comparison')
        for p in pairs:
            require(p['method'] in spec['methods'] and p['baseline'] in spec['methods']
                    and p['method']!=p['baseline'], 'Unknown/self comparison')
            require(spec['methods'][p['baseline']]['representation']=='raw', 'Baseline must be a raw-trained repair model, not raw prompt/smoothing')
            require(set(spec['methods'][p['method']]['conditions'])<=set(spec['methods'][p['baseline']]['conditions']),
                    'Raw-trained baseline lacks a required matched condition')
    actual=[(r['protocol'],r['method'],r['seed']) for r in receipt['runs']]
    require(len(actual)==len(set(actual)) and set(actual)==expected, 'Missing/duplicate declared checkpoint runs')


def manifest_objects(receipt, base):
    path=resolve(receipt['manifest']['path'],base)
    require(file_sha256(path)==receipt['manifest']['sha256'],'Manifest hash changed')
    document=read(path)
    require((document.get('synthetic_test') is True) is receipt['synthetic_test'],'Manifest synthetic mismatch')
    selected=[r for r in document['objects'] if r['split']=='test']; rows={r['object_id']:r for r in selected}
    require(rows and len(rows)==len(selected),'Empty/duplicate test registration')
    for protocol,spec in receipt['protocols'].items():
        require(set(spec['objects'])==set(rows),'Protocol contract does not cover the complete manifest')
        for oid,contract in spec['objects'].items():
            require(NAME.fullmatch(oid) and type(rows[oid]['seen']) is bool
                    and contract['category']==rows[oid]['category'] and contract['seen'] is rows[oid]['seen']
                    and contract['targets'] and contract['shape']==[len(contract['targets']),contract['shape'][1]]
                    and type(contract['shape'][1]) is int and contract['shape'][1]>0,'Bad object/target contract')
        hashes=spec['input_sha256']
        require(hashes and all(SHA.fullmatch(h) for h in hashes.values()),'Invalid input hash receipt')
        for name in hashes:
            parts=Path(name).parts
            require(name=='../status.json' or (len(parts)==2 and parts[0] in rows and parts[1] not in ('.','..')),
                    'Input receipt contains an unregistered path')
    return rows


def probability_header(path, shape, expected_sha):
    """Read only an exported prediction header and checksum its serialized bytes."""
    require(Path(path).is_file() and not Path(path).is_symlink(),'Prediction must be a regular exported file')
    require(file_sha256(path)==expected_sha,'Probability file hash differs from native export')
    with Path(path).open('rb') as f:
        version=np.lib.format.read_magic(f)
        if version==(1,0): actual,fortran,dtype=np.lib.format.read_array_header_1_0(f)
        elif version==(2,0): actual,fortran,dtype=np.lib.format.read_array_header_2_0(f)
        else: raise ValueError('Unsupported prediction NPY version')
        expected_bytes=f.tell()+int(np.prod(actual))*dtype.itemsize
    require(list(actual)==shape and dtype==np.dtype('float32') and not fortran
            and Path(path).stat().st_size==expected_bytes,'Prediction header/shape/dtype/size mismatch')
    return {'sha256':expected_sha,'shape':shape,'dtype':'float32','values_loaded':False}


def metric_records(metrics, objects):
    expected={(oid,i) for oid,c in objects.items() for i in range(len(c['targets']))}
    actual=set(); rows=[]
    for r in metrics['targets']:
        key=(r['object_id'],r['target_index'])
        require(type(key[1]) is int and key in expected and key not in actual,'Duplicate, missing, or invalid target index')
        actual.add(key); c=objects[key[0]]
        require(r['category']==c['category'] and r['seen'] is c['seen'],'Target seen/category mismatch')
        values={m:r[m] for m in METRICS}
        require(all(type(v) in (float,int) and math.isfinite(v) and 0<=v<=1 for v in values.values()),'Invalid target metric')
        coverage=r['raw_prompt_target_coverage_at_0.5']
        require(type(coverage) in (int,float) and math.isfinite(coverage) and 0<=coverage<=1,'Invalid raw-prompt coverage')
        rows.append({'object_id':key[0],'target_id':key[1],'category':c['category'],'seen':c['seen'],
                     'coverage':coverage,'metrics':values})
    require(actual==expected,'Native metrics do not cover every registered object/target')
    return sorted(rows,key=lambda r:(r['object_id'],r['target_id']))


def verify_saved_aggregation(rows, saved):
    if not rows:
        require(saved=={'objects':{},'categories':{},'category_macro':None,'n_objects':0,'n_targets':0},
                'Absent native group must be explicitly empty')
        return
    actual=aggregate_target_records(rows)
    require(saved['n_objects']==actual['n_objects'] and saved['n_targets']==actual['n_targets']
            and set(saved['objects'])==set(actual['objects']) and set(saved['categories'])==set(actual['categories']),
            'Native aggregate population mismatch')
    require(all(abs(saved['category_macro'][m]-actual['category_macro'][m])<=1e-12 for m in METRICS),
            'Native category macro differs from independently aggregated targets')
    for oid,obj in actual['objects'].items():
        original=saved['objects'][oid]
        require(original['category']==obj['category'] and original['n_targets']==obj['n_targets']
                and original['seen'] is next(r['seen'] for r in rows if r['object_id']==oid)
                and all(abs(original[m]-obj['metrics'][m])<=1e-12 for m in METRICS),'Native object mean mismatch')
    for category,obj in actual['categories'].items():
        require(saved['categories'][category]['n_objects']==obj['n_objects']
                and all(abs(saved['categories'][category][m]-obj['metrics'][m])<=1e-12 for m in METRICS),
                'Native category mean mismatch')


def audit_run(item, receipt, base):
    protocol,method,seed=item['protocol'],item['method'],item['seed']; spec=receipt['protocols'][protocol]
    declaration=spec['methods'][method]; source=resolve(item['source_root'],base); cp=resolve(item['checkpoint'],base)
    expected=item['expected_checkpoint_sha256']
    require(SHA.fullmatch(expected) and file_sha256(cp)==expected,'Checkpoint differs from registered original SHA')
    state=torch.load(cp,map_location='cpu',weights_only=True)
    cfg=state['config']; conditions=cfg['transforms']; threshold=state['output_threshold']
    require(state.get('format_version')==1 and str(cfg['seed'])==seed and cfg['protocol']==protocol
            and cfg['representation']==declaration['representation'] and conditions==declaration['conditions']
            and cfg['steps']==state['steps_completed']==item['expected_updates']
            and digest(cfg)==item['checkpoint_config_sha256'],'Checkpoint seed/config/updates/complete condition list mismatch')
    require(state['manifest_sha256']==receipt['manifest']['sha256']
            and threshold==item['output_threshold'] and threshold in cfg['output_thresholds'],
            'Checkpoint manifest or frozen output threshold mismatch')
    require(all(o['shape'][1]==cfg['points'] for o in spec['objects'].values()),'Point-count contract differs from checkpoint')
    require(file_sha256(source/'audit.json')==item['audit_sha256']
            and file_sha256(source/'results.json')==item['results_sha256'],'Native audit/results changed')
    audit,results=read(source/'audit.json'),read(source/'results.json')
    require(audit['split']=='test' and audit['checkpoint_sha256']==expected
            and audit['threshold_refitted'] is False and audit['pca_refitted'] is False
            and audit['dino_feature_scale']==state.get('dino_feature_scale'),'Native inference audit mismatch')
    entry=audit['test_log_entry']
    require(entry['reason'].strip() and digest(entry['config'])==entry['config_sha256']
            and digest(entry)==item['source_log_entry_sha256']
            and entry['extra']['checkpoint_sha256']==expected and entry['extra']['manifest_sha256']==receipt['manifest']['sha256']
            and entry['extra']['output_threshold']==threshold and entry['extra']['no_retuning'] is True
            and (entry['extra'].get('synthetic_test') is True) is receipt['synthetic_test'], 'Native source log binding mismatch')
    source_log=resolve(item['source_log_path'],base)
    require(sum(json.loads(line)==entry for line in source_log.read_text().splitlines() if line.strip())==1,
            'Original native inference intent is missing/duplicated in shared log')
    inputs=audit['files_sha256']; required={'meta.json','points.npy','feat_vis.npy',f'raw_prompt_{protocol}_logit.npy',
      'gt_mask_set.npy' if protocol=='text' else 'gt_mask_instance.npy'}
    if protocol=='click':required.add('prompt_vis_click.npy')
    if cfg['dino']!='none':required.add('dino_feat.npy')
    expected_paths={oid+'/'+name for oid in spec['objects'] for name in required}
    require(set(inputs) in (expected_paths,expected_paths|{'../status.json'})
            and all(spec['input_sha256'].get(path)==h for path,h in inputs.items()),'Native input audit differs from registered metadata receipt')
    if cfg['dino']!='none':
        pca=cp.parent/'pca.npz'; metadata=read(cp.parent/'pca.json')
        require(file_sha256(pca)==state['pca_sha256']==metadata['pca_sha256']
                and metadata['train_ids_sha256']==state['train_ids_sha256']
                and metadata['feature_scale']==state['dino_feature_scale'],'Frozen PCA/scale differs')
    require(set(results)==set(conditions)
            and {p.name for p in (source/'test').iterdir() if p.is_dir()}==set(conditions),
            'Missing/extra checkpoint-registered transform outputs')
    required_json={f'test/{c}/{n}.json' for c in conditions for n in ('config','metrics')}
    require(set(item['export_json_sha256'])==required_json,'Every registered transform JSON must be hash-bound')
    records={}; evidence={}
    for condition in conditions:
        folder=source/'test'/condition
        for filename in ('config.json','metrics.json'):
            require(file_sha256(folder/filename)==item['export_json_sha256'][f'test/{condition}/{filename}'],
                    'Native per-condition metadata changed')
        exported,metrics=read(folder/'config.json'),read(folder/'metrics.json')
        require(exported['format_version']==1 and exported['split']=='test' and exported['transform']==condition
                and exported['protocol']==protocol and exported['evaluation_source']=='real'
                and exported['point_order']=='points.npy' and exported['dtype']=='float32'
                and exported['row_order']=='meta.json/'+('set_targets' if protocol=='text' else 'instance_targets')
                and exported['checkpoint_sha256']==expected and exported['output_threshold']==threshold
                and exported['threshold_selection']=='identity seen val only; frozen for all transforms/splits',
                'Native export protocol/condition/threshold mismatch')
        relocation={'objects','manifest','output','device'}
        require({k:v for k,v in exported['config'].items() if k not in relocation}=={k:v for k,v in cfg.items() if k not in relocation}
                and exported['config']==entry['config'],'Native inference modified checkpoint semantics or logged config')
        require(set(exported['objects'])==set(spec['objects'])=={p.stem for p in folder.glob('*.npy')},
                'Condition does not include all registered objects exactly once')
        arrays={}
        for oid,contract in spec['objects'].items():
            meta=exported['objects'][oid]
            require(all(meta[k]==contract[k] for k in ('category','seen','targets','shape'))
                    and type(meta['seen']) is bool,'Native point/target order or seen metadata mismatch')
            arrays[oid]=probability_header(folder/(oid+'.npy'),contract['shape'],meta['sha256'])
        rows=metric_records(metrics,spec['objects'])
        for group,filtered in [('all',rows),('seen',[r for r in rows if r['seen']]),
              ('unseen',[r for r in rows if not r['seen']]),('low_coverage',[r for r in rows if r['coverage']<=cfg['coverage_threshold']])]:
            verify_saved_aggregation(filtered,metrics[group])
            require(results[condition][group]==metrics[group],'Top-level result differs from per-condition metrics')
        records[condition]=rows
        evidence[condition]={'objects':len(arrays),'targets':len(rows),'probability_headers_and_sha256':arrays,
                             'metrics_sha256':item['export_json_sha256'][f'test/{condition}/metrics.json']}
    return records,{'protocol':protocol,'method':method,'seed':seed,'checkpoint':str(cp),'checkpoint_sha256':expected,
        'checkpoint_config_sha256':digest(cfg),'config':cfg,'updates':cfg['steps'],'output_threshold':threshold,
        'training_ids_sha256':state.get('train_ids_sha256'),'pca_sha256':state.get('pca_sha256'),
        'dino_feature_scale':state.get('dino_feature_scale'),
        'registered_conditions':conditions,'conditions':evidence,'native_source_root':str(source),
        'checkpoint_metadata_loaded':True,'forward_inference_performed':False,'original_test_arrays_read':False,
        'probability_values_loaded':False,'metrics_recomputed_from_gt':False,'per_target_aggregation_verified':True,
        'input_contract_scope':'Native input-audit hashes compared with approved receipt; original object files not reopened'}


def summarize(receipt, data, *, bootstrap, seed):
    tables={}
    for protocol,spec in receipt['protocols'].items():
        tables[protocol]={}
        conditions=list(dict.fromkeys(c for m in spec['methods'].values() for c in m['conditions']))
        for condition in conditions:
            tables[protocol][condition]={}
            methods={m:cfg for m,cfg in spec['methods'].items() if condition in cfg['conditions']}
            for group,seen in (('seen',True),('unseen',False)):
                runs={m:{s:[r for r in data[(protocol,m,s)][condition] if r['seen'] is seen] for s in cfg['seeds']}
                      for m,cfg in methods.items()}
                nonempty=[bool(rows) for by_seed in runs.values() for rows in by_seed.values()]
                require(all(nonempty) or not any(nonempty),'Condition/group population differs across methods or seeds')
                if not any(nonempty):tables[protocol][condition][group]=None;continue
                model_stats={m:summarize_runs(records,num_resamples=bootstrap,seed=seed) for m,records in runs.items()}
                pairs=[{**p,**paired_comparison(runs[p['method']],runs[p['baseline']],num_resamples=bootstrap,seed=seed)}
                       for p in spec['comparisons'] if p['method'] in methods]
                tables[protocol][condition][group]={'methods':model_stats,'paired_same_condition':pairs}
    return tables


def run(batch, output, reason, *, synthetic=False, log_path=None, bootstrap=5000, seed=20261126):
    batch,output=Path(batch).resolve(),Path(output).resolve();receipt=read(batch)
    require(not output.exists(),'Do not overwrite existing native batch evidence')
    require(isinstance(reason,str) and reason.strip(),'A descriptive statistics reason is required')
    require(not synthetic or log_path is not None,'Synthetic statistics require an isolated run log')
    validate_receipt(receipt,synthetic,bootstrap)
    log=run_log.log_test_run(reason,{'entry_point':'srepair.eval.summarize_native_test_batch',
        'batch':str(batch),'batch_sha256':file_sha256(batch),'output':str(output),'bootstrap':bootstrap,
        'bootstrap_seed':seed},extra={'synthetic_test':synthetic,'stage':'native_export_audit_and_statistics',
        'original_test_arrays_read':False,'no_retuning':True},log_path=log_path)
    manifest_objects(receipt,batch.parent);data={};audits=[]
    for item in receipt['runs']:
        records,evidence=audit_run(item,receipt,batch.parent)
        data[(item['protocol'],item['method'],item['seed'])]=records;audits.append(evidence)
    tables=summarize(receipt,data,bootstrap=bootstrap,seed=seed)
    differences=[]
    lookup={(r['protocol'],r['method'],r['seed']):r for r in audits}
    for protocol,spec in receipt['protocols'].items():
        for pair in spec['comparisons']:
            for s in sorted(set(spec['methods'][pair['method']]['seeds'])&set(spec['methods'][pair['baseline']]['seeds'])):
                ar,br=lookup[(protocol,pair['method'],s)],lookup[(protocol,pair['baseline'],s)]
                a,b=ar['config'],br['config']
                differences.append({'protocol':protocol,**pair,'seed':s,'config_differences':{
                    k:{'method':a.get(k),'baseline':b.get(k)} for k in set(a)|set(b)
                    if k not in ('manifest','objects','output','pca','train_ids') and a.get(k)!=b.get(k)},
                    'training_data_feature_differences':{k:{'method':ar[k],'baseline':br[k]}
                      for k in ('training_ids_sha256','pca_sha256','dino_feature_scale') if ar[k]!=br[k]}})
    result={'schema':'srepair_native_test_summary_v1','complete':True,'synthetic_test':synthetic,
        'created_utc':datetime.now(timezone.utc).isoformat(),'final_test_evidence':not synthetic,
        'original_test_arrays_read':False,'probability_values_loaded':False,'metrics_recomputed_from_gt':False,
        'per_target_aggregation_verified':True,'forward_inference_performed':False,'training_performed':False,
        'bootstrap_resamples':bootstrap,'batch_sha256':file_sha256(batch),'manifest_sha256':receipt['manifest']['sha256'],
        'statistics_log_entry':log,'runs':audits,'comparison_configuration_differences':differences,'tables':tables,
        'registered_checkpoint_runs':len(audits),'verified_checkpoint_condition_cells':sum(len(r['conditions']) for r in audits),
        'module_sha256':file_sha256(Path(__file__)),'stats_sha256':file_sha256(Path(__file__).with_name('stats.py')),
        'limitations':['Only the externally declared checkpoints/conditions are covered; missing weights or conditions are not invented.',
          'IoU/precision/recall are B-recorded target metrics. Their object/category/seed aggregation is independently verified; without GT this is not independent probability-to-GT rescoring.',
          'Each checkpoint keeps its original output threshold across all conditions; binary input thresholds remain bound in checkpoint config.',
          'Comparisons use the same condition of a raw-trained repair model, never untransformed raw/smoothing/Point-SAM substitutes.',
          'Object intervals average the fixed training seeds first and stratify by category; seed spread and method-selection uncertainty are separate.',
          'Checkpoint metadata loading is not a new forward replay. Configuration differences between compared methods are disclosed.']}
    if synthetic:result['limitations'].insert(0,'Synthetic seen/unseen labels are artificial and all displayed values are smoke evidence only, not production results.')
    output.mkdir(parents=True,exist_ok=False)
    (output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    lines=['# Native B test-export audit and statistics','','**Synthetic smoke only.**' if synthetic else 'Frozen native test-export audit.',
           '',f"Verified {len(audits)} declared checkpoint runs and {result['verified_checkpoint_condition_cells']} registered condition cells.",
           '', '| Protocol | Condition | Group | Method | Seeds | IoU | 95% object CI |','|---|---|---|---|---:|---:|---|']
    for protocol,conditions in tables.items():
        for condition,groups in conditions.items():
            for group,table in groups.items():
                if table is None:continue
                for method,value in table['methods'].items():
                    lines.append(f"| {protocol} | {condition} | {group} | {method} | {value['n_seeds']} | {value['mean']['iou']:.6f} | {value['ci']['iou']} |")
    lines+=['',*['- '+v for v in result['limitations']]]
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reason',required=True);p.add_argument('--run-log',type=Path)
    p.add_argument('--synthetic-test',action='store_true');p.add_argument('--bootstrap',type=int,default=5000)
    p.add_argument('--seed',type=int,default=20261126)
    a=p.parse_args(argv);result=run(a.batch,a.output,a.reason,synthetic=a.synthetic_test,log_path=a.run_log,bootstrap=a.bootstrap,seed=a.seed)
    print(json.dumps({'complete':True,'synthetic_test':result['synthetic_test'],'runs':result['registered_checkpoint_runs'],
                      'condition_cells':result['verified_checkpoint_condition_cells'],'output':str(a.output)},indent=2))


if __name__=='__main__':main()
