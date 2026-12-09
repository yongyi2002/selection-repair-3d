#!/usr/bin/env python3
"""Run frozen checkpoint CLIs on two relabeled seen-val COPIES, never real test.

An explicit registry binds every original path/SHA/config/implementation. Only
manifest_sha256 in temporary checkpoint copies changes. All original transforms,
weights, PCA/scale and input/output thresholds stay unchanged. This is interface
rehearsal, not generalization evidence or a production test registration.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'src'))
import run_synthetic_test_rehearsal as base
from srepair.eval import summarize_native_test_batch as native

NAME=re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')
require=base.require
sha=base.sha
read=base.load
write=base.write


def inspect_item(item, manifest_sha):
    for field in ('id','method'):
        require(NAME.fullmatch(item[field]),'Unsafe '+field)
    require(item['protocol'] in ('text','click') and isinstance(item['seed'],str) and item['seed'].isdigit(),
            'Invalid protocol/seed')
    checkpoint=Path(item['checkpoint']).resolve()
    require(checkpoint.is_file() and not Path(item['checkpoint']).is_symlink(),'Missing/link checkpoint')
    require(sha(checkpoint)==item['expected_original_sha256'],'Original checkpoint hash differs')
    audit_path=Path(item['training_audit']).resolve()
    require(sha(audit_path)==item['training_audit_sha256'],'Training audit hash differs')
    audit=read(audit_path)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    cfg=state['config']; conditions=cfg['transforms']
    require(state.get('format_version')==1 and str(cfg['seed'])==item['seed']
            and cfg['protocol']==item['protocol'] and cfg['steps']==state['steps_completed']==item['expected_updates']
            and native.digest(cfg)==item['expected_config_sha256'],'Checkpoint identity/config/updates differs')
    require(conditions==item['expected_transforms'] and conditions and conditions[0]=='identity'
            and len(set(conditions))==len(conditions) and all(NAME.fullmatch(c) for c in conditions),'Original transform list differs')
    require(state['manifest_sha256']==audit['manifest_sha256']==manifest_sha,'Original manifest mismatch')
    require(audit['updates']==item['expected_updates'] and audit.get('test_arrays_read') is False,'Training audit mismatch')
    require(cfg['threads']==4 and state['output_threshold'] in cfg['output_thresholds'],'Frozen threads/threshold unsupported')
    impl=Path(item['implementation_root']).resolve(); code={}
    require(audit['model_code_sha256'],'Missing original model source audit')
    for name,expected in audit['model_code_sha256'].items():
        require(Path(name).name==name,'Unsafe model source name')
        path=impl/'src/srepair/model'/name
        require(sha(path)==expected,'Frozen model source differs: '+str(path))
        code[str(path)]=expected
    sources={str(checkpoint):sha(checkpoint),str(audit_path):sha(audit_path)}
    if cfg['dino']!='none':
        metadata=read(checkpoint.parent/'pca.json')
        for name in ('pca.npz','pca.json'):
            path=checkpoint.parent/name; sources[str(path)]=sha(path)
        require(sources[str(checkpoint.parent/'pca.npz')]==state['pca_sha256']==metadata['pca_sha256']
                and metadata['train_ids_sha256']==state['train_ids_sha256']
                and metadata['feature_scale']==state['dino_feature_scale'],'Original PCA/scale binding differs')
    return {'id':item['id'],'status':'ready','protocol':item['protocol'],'method':item['method'],'seed':item['seed'],
            'checkpoint':str(checkpoint),'original_checkpoint_sha256':sources[str(checkpoint)],
            'implementation_root':str(impl),'source_sha256':sources,'model_code_sha256':code,
            'config':cfg,'threshold':state['output_threshold'],'transforms':conditions}


def preflight(registry, manifest_sha):
    require(registry.get('schema')=='srepair_checkpoint_rehearsal_v1','Wrong registry schema')
    require(registry['source_manifest_sha256']==manifest_sha,'Registry source manifest differs')
    items=registry['runs']; require(items,'Empty registry')
    require(len({r['id'] for r in items})==len(items),'Duplicate run ID')
    require(len({(r['protocol'],r['method'],r['seed']) for r in items})==len(items),'Duplicate protocol/method/seed')
    require(len({str(Path(r['checkpoint']).resolve()) for r in items})==len(items),'Duplicate source checkpoint path')
    results=[]
    for item in items:
        try: results.append(inspect_item(item,manifest_sha))
        except Exception as exc:
            results.append({'id':item.get('id'),'status':'blocked','error':type(exc).__name__+': '+str(exc)})
    return results


def assert_unchanged(hashes, production_logs):
    for path,expected in hashes.items(): require(sha(path)==expected,'Original source changed: '+path)
    for path,expected in production_logs.items():
        actual=sha(path) if Path(path).exists() else None
        require(actual==expected,'Production test log changed: '+path)


def execute(item, derived, manifest, output, launcher, run_log, proof):
    pred=output/'predictions'/item['id']
    context=output/'contexts'/(item['id']+'.json')
    reason='SYNTHETIC ONLY: two seen-val copies, artificial seen/unseen; '+item['id']+'; not final-test evidence'
    argv=['--checkpoint',str(derived),'--output',str(pred),'--split','test','--objects',str(manifest.parent/'objects'),
          '--manifest',str(manifest),'--device','cpu','--test-reason',reason]
    write(context,{'argv':argv,'run_log':str(run_log),'synthetic_extra':{
        'synthetic_test':True,'synthetic_source_split':'val','real_test_arrays_read':False,
        'source_checkpoint_sha256':proof['source_checkpoint_sha256'],
        'derived_checkpoint_sha256':proof['derived_checkpoint_sha256'],
        'manifest_binding_modified_for_synthetic_rehearsal':True,'rehearsal_run_id':item['id']}})
    env=os.environ.copy();env['PYTHONPATH']=str(Path(item['implementation_root'])/'src')
    start=time.monotonic()
    command=[sys.executable,str(launcher),str(context)]
    with (output/'logs'/(item['id']+'.stdout.log')).open('w') as stdout, (output/'logs'/(item['id']+'.stderr.log')).open('w') as stderr:
        p=subprocess.run(command,cwd=item['implementation_root'],env=env,text=True,stdout=stdout,stderr=stderr)
    receipt={'argv':command,'cwd':item['implementation_root'],'exit_code':p.returncode,
             'wall_seconds':time.monotonic()-start,'synthetic_test':True,'registered_conditions':item['expected_transforms']}
    write(output/'logs'/(item['id']+'.command.json'),receipt)
    require(p.returncode==0,'B CLI failed: '+item['id']+'; see stderr log')
    return pred,receipt


def build_receipt(registry, inventory, output, manifest, rows, run_log):
    result={'schema':'srepair_native_test_batch_v1','synthetic_test':True,
      'purpose':'Full available checkpoint/path rehearsal; synthetic only; original cfg.transforms unchanged',
      'manifest':{'path':str(manifest),'sha256':sha(manifest)},'protocols':{},'runs':[]}
    for protocol in sorted({r['protocol'] for r in registry['runs']}):
        objects={}
        for row in rows:
            meta=read(manifest.parent/'objects'/row['object_id']/'meta.json')
            targets=meta['set_targets' if protocol=='text' else 'instance_targets']
            objects[row['object_id']]={'category':row['category'],'seen':row['seen'],
                                      'targets':targets,'shape':[len(targets),2048]}
        result['protocols'][protocol]={'objects':objects,'input_sha256':{},'methods':{},
            'comparisons':registry.get('comparisons',{}).get(protocol,[])}
    for item,evidence in zip(registry['runs'],inventory):
        protocol=item['protocol'];spec=result['protocols'][protocol]
        declaration={'seeds':[],'conditions':item['expected_transforms'],'representation':evidence['config']['representation']}
        method=spec['methods'].setdefault(item['method'],declaration)
        require(method['conditions']==declaration['conditions'] and method['representation']==declaration['representation'],
                'Within-method original configuration differs across seeds')
        method['seeds'].append(item['seed'])
        folder=output/'predictions'/item['id'];audit=read(folder/'audit.json')
        for name,h in audit['files_sha256'].items():
            require(name not in spec['input_sha256'] or spec['input_sha256'][name]==h,'Synthetic input bytes differ across models')
            spec['input_sha256'][name]=h
        cp=output/'checkpoints'/item['id']/'checkpoint.pt'
        result['runs'].append({'protocol':protocol,'method':item['method'],'seed':item['seed'],
            'checkpoint':str(cp),'expected_checkpoint_sha256':sha(cp),'expected_updates':item['expected_updates'],
            'checkpoint_config_sha256':item['expected_config_sha256'],'output_threshold':evidence['threshold'],
            'source_root':str(folder),'audit_sha256':sha(folder/'audit.json'),'results_sha256':sha(folder/'results.json'),
            'source_log_path':str(run_log),'source_log_entry_sha256':native.digest(audit['test_log_entry']),
            'export_json_sha256':{f'test/{c}/{n}.json':sha(folder/'test'/c/(n+'.json'))
                 for c in item['expected_transforms'] for n in ('config','metrics')}})
    native.validate_receipt(result,True,20)
    return result


def run(registry_path, source_objects, source_manifest, output, *, preflight_only=False):
    registry_path,source_objects,source_manifest,output=map(lambda p:Path(p).resolve(),
        (registry_path,source_objects,source_manifest,output))
    require(not output.exists(),'Do not overwrite existing rehearsal evidence')
    registry=read(registry_path);inventory=preflight(registry,sha(source_manifest))
    output.mkdir(parents=True,exist_ok=False)
    write(output/'registry.json',registry)
    write(output/'preflight.json',{'registry_sha256':sha(registry_path),'items':inventory,
                                 'all_ready':all(i['status']=='ready' for i in inventory)})
    require(all(i['status']=='ready' for i in inventory),'Preflight blocked; every requested path was checked; see preflight.json')
    if preflight_only:return {'status':'preflight_only','ready':len(inventory)}
    originals={str(registry_path):sha(registry_path)};production_logs={}
    for row in inventory:
        originals.update(row['source_sha256']);originals.update(row['model_code_sha256'])
        path=Path(row['implementation_root'])/'docs/test_run_log.jsonl'
        production_logs[str(path)]=sha(path) if path.exists() else None
    originals[str(Path(base.__file__).resolve())]=sha(base.__file__)
    originals[str(Path(native.__file__).resolve())]=sha(native.__file__)
    originals[str(Path(__file__).resolve())]=sha(__file__)
    for folder in ('logs','contexts'): (output/folder).mkdir()
    launcher=output/'b_cli_launcher.py';launcher.write_text(base.B_LAUNCHER)
    log=output/'synthetic_test_run_log.jsonl';outcomes=[]
    try:
        manifest,rows,input_hashes,changes=base.prepare_data(source_objects,source_manifest,output/'synthetic_data')
        originals.update(input_hashes)
        for index,item in enumerate(registry['runs']):
            cp=output/'checkpoints'/item['id']/'checkpoint.pt'
            proof=base.derive_checkpoint(item['checkpoint'],cp,sha(manifest))
            pred,command=execute(item,cp,manifest,output,launcher,log,proof)
            result=read(pred/'results.json')
            require(set(result)==set(item['expected_transforms']),'Native CLI did not execute exactly registered conditions')
            require(all(r['seen']['n_objects']==r['unseen']['n_objects']==1 for r in result.values()),'Synthetic grouping dropped objects')
            outcomes.append({'id':item['id'],'status':'complete','conditions':item['expected_transforms'],
                             'checkpoint_proof':proof,'execution':command})
            write(output/'progress.json',{'completed':len(outcomes),'requested':len(inventory),'runs':outcomes})
            print(json.dumps({'completed':len(outcomes),'total':len(inventory),'id':item['id'],
                              'seconds':round(command['wall_seconds'],2)}),flush=True)
        receipt=build_receipt(registry,inventory,output,manifest,rows,log)
        write(output/'native_batch.json',receipt)
        aggregate=native.run(output/'native_batch.json',output/'aggregate',
            'SYNTHETIC ONLY: audit all actual checkpoint-registered conditions; not real test performance',
            synthetic=True,log_path=log,bootstrap=20)
        assert_unchanged(originals,production_logs)
        result={'schema':'srepair_checkpoint_rehearsal_result_v1','complete':True,'synthetic_test':True,
            'created_utc':datetime.now(timezone.utc).isoformat(),'requested_checkpoints':len(inventory),
            'completed_checkpoints':len(outcomes),'checkpoint_condition_cells':aggregate['verified_checkpoint_condition_cells'],
            'forward_inference_performed':True,'strict_state_dict_load_by_original_B_CLI':True,
            'real_test_arrays_read':False,'training_performed':False,'all_original_sources_unchanged':True,
            'original_production_logs_unchanged':True,'original_sha256':originals,'production_log_sha256':production_logs,
            'synthetic_data_changes':changes,'original_registry_sha256':sha(registry_path),
            'registered_pending_coverage':registry.get('pending_coverage',[]),'runs':outcomes,
            'scope':'Only listed checkpoints and their original cfg.transforms; two copied val objects, artificial seen/unseen, 20-resample smoke. No production metrics or official test registry frozen.',
            'aggregation_summary_sha256':sha(output/'aggregate/summary.json')}
        write(output/'SUMMARY.json',result)
        lines=['# Full available-checkpoint synthetic rehearsal','','**Not real held-out test evaluation.**',
          f"Executed {len(outcomes)} strict checkpoint loads through unmodified B CLIs and {result['checkpoint_condition_cells']} registered condition cells.",
          'Every original transform, input/output threshold, model tensor, PCA and scale remained unchanged. Only manifest binding changed in clearly marked temporary checkpoint copies.',
          'The two source objects were seen-val examples. One synthetic unseen flag is artificial; these outputs establish interface coverage, not unseen-category performance.',
          'Statistics use 20 resamples only. Source prediction scores are B-computed; native aggregation verifies saved per-target/object/category results without reloading original test arrays.',
          '', '## Remaining declared coverage',*['- '+v for v in result['registered_pending_coverage']],
          '', 'See registry.json / preflight.json for every source path and SHA, SUMMARY.json for forward execution and immutability evidence, and aggregate/summary.json for all conditions.']
        (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
        return result
    except Exception as exc:
        write(output/'FAILED.json',{'error':type(exc).__name__+': '+str(exc),'completed_runs':outcomes,
                                   'synthetic_test':True,'real_test_arrays_read':False})
        raise
    finally:
        assert_unchanged(originals,production_logs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry',type=Path,required=True);p.add_argument('--objects',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    r=run(a.registry,a.objects,a.manifest,a.output,preflight_only=a.preflight_only)
    print(json.dumps({k:v for k,v in r.items() if k in ('status','ready','complete','completed_checkpoints','checkpoint_condition_cells')},indent=2))

if __name__=='__main__':main()
