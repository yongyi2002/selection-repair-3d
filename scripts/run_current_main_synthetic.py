#!/usr/bin/env python3
"""Current-main strict import -> C identity/E5 -> 12-task synthetic smoke.

Reuses already-forwarded text small+DINO4000 and click PN+++DINO8000
seeds0/1/2 plus audited Point-SAM predictions on byte-identical seen-val copies.
Never reruns B inference, trains, reads real-test objects, or modifies old proofs.
"""
from __future__ import annotations
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from srepair.eval import summarize_test_batch as aggregation
from srepair.eval import run_log


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def require(ok,message):
    if not ok:raise ValueError(message)


def command(argv,label,output):
    start=time.monotonic();env=os.environ.copy();env['PYTHONPATH']=str(ROOT/'src')
    with (output/'logs'/(label+'.log')).open('w') as f:
        p=subprocess.run(argv,cwd=ROOT,env=env,text=True,stdout=f,stderr=subprocess.STDOUT)
    receipt={'argv':argv,'cwd':str(ROOT),'exit_code':p.returncode,'seconds':time.monotonic()-start}
    write(output/'logs'/(label+'.command.json'),receipt)
    require(p.returncode==0,label+' failed; see log')
    return receipt


def function_ast(path,name):
    tree=ast.parse(Path(path).read_text())
    return ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)


def run(native_batch,source_registry,pointsam_root,template_path,output):
    native_batch,source_registry,pointsam_root,template_path,output=map(lambda p:Path(p).resolve(),
        (native_batch,source_registry,pointsam_root,template_path,output))
    require(not output.exists(),'Refusing overwrite')
    native=read(native_batch);registry=read(source_registry);template=read(template_path)
    require(native['synthetic_test'] is True and template['synthetic_test'] is True,'Synthetic sources required')
    protocol_methods={'text':'e6_small_b_dino_4000','click':'pn8000_main_dino'}
    selected=[r for r in native['runs'] if r['method']==protocol_methods.get(r['protocol'])]
    require(len(selected)==6 and {(r['protocol'],r['seed']) for r in selected}=={(p,str(s)) for p in ('text','click') for s in (0,1,2)},'Require six real distinct training seeds')
    originals={str(p):sha(p) for p in (native_batch,source_registry,template_path,Path(__file__))}
    model_bindings=[]
    for item in selected:
        cp=Path(item['checkpoint']);require(sha(cp)==item['expected_checkpoint_sha256'],'Synthetic checkpoint changed')
        state=torch.load(cp,map_location='cpu',weights_only=True);cfg=state['config'];protocol=item['protocol']
        require(cfg['seed']==int(item['seed']) and cfg['protocol']==protocol and cfg['representation']=='raw'
           and cfg['dino']=='pca64' and cfg['source']=='real' and cfg['backbone']==('small' if protocol=='text' else 'pointnet2')
           and cfg['steps']==(4000 if protocol=='text' else 8000) and state['steps_completed']==cfg['steps'],'Current-main identity differs')
        source=next(r for r in registry['runs'] if (r['protocol'],r['method'],r['seed'])==(protocol,item['method'],item['seed']))
        proof=read(cp.parent/'SYNTHETIC_CHECKPOINT_PROVENANCE.json')
        require(proof['source_checkpoint_sha256']==source['expected_original_sha256'] and proof['model_tensors_equal']
            and sha(source['checkpoint'])==source['expected_original_sha256'],'Original training checkpoint is not bound')
        for p in (cp,Path(source['checkpoint']),Path(source['training_audit']),cp.parent/'pca.npz',cp.parent/'pca.json',cp.parent/'SYNTHETIC_CHECKPOINT_PROVENANCE.json'):
            originals[str(p)]=sha(p)
        # B8000 changed training/runtime code; the exact builder and model-definition files used by C must match.
        implementation=Path(source['implementation_root'])
        require(function_ast(ROOT/'src/srepair/model/experiment.py','build_model')==function_ast(implementation/'src/srepair/model/experiment.py','build_model'),'C model builder differs from frozen implementation')
        for name in ('configuration.py','networks.py','pointnet2.py'):
            require(sha(ROOT/'src/srepair/model'/name)==sha(implementation/'src/srepair/model'/name),'C model definition differs: '+name)
        model_bindings.append({'protocol':protocol,'seed':item['seed'],'original_checkpoint':source['checkpoint'],
            'original_checkpoint_sha256':source['expected_original_sha256'],'synthetic_checkpoint':str(cp),
            'synthetic_checkpoint_sha256':item['expected_checkpoint_sha256'],'steps':cfg['steps'],'backbone':cfg['backbone'],
            'output_threshold':state['output_threshold'],'model_builder_AST_equal':True})
    require(len({r['original_checkpoint_sha256'] for r in model_bindings})==6,'Training checkpoint reused under another seed')
    ps=read(pointsam_root/'SUMMARY.json')
    require(ps['official_checkpoint_strictly_loaded'] is True and ps['synthetic_test'] is True
            and ps['inference']['status']=='complete' and ps['real_test_arrays_read'] is False,'No actual Point-SAM backend proof')
    manifest=pointsam_root/'synthetic_data/manifest.json';objects=manifest.parent/'objects'
    require(sha(manifest)==native['manifest']['sha256']==template['manifest']['sha256'],'Synthetic manifest mismatch')
    production_log=ROOT/'docs/test_run_log.jsonl';production_before=sha(production_log) if production_log.exists() else None
    output.mkdir(parents=True);(output/'logs').mkdir();log=output/'synthetic_test_run_log.jsonl'
    run_log.log_test_run('SYNTHETIC current-main three-seed C/E5 interface rehearsal; copied seen-val only',
        {'entry_point':'run_current_main_synthetic','output':str(output),'native_batch_sha256':sha(native_batch)},
        extra={'synthetic_test':True,'stage':'rehearsal_orchestration','real_test_arrays_read':False,'no_retuning':True},log_path=log)
    pointsam_binding={}
    for protocol,spec in template['protocols'].items():
        pointsam_binding[protocol]={}
        for oid,contract in spec['objects'].items():
            meta=read(objects/oid/'meta.json')
            require(meta['synthetic_test'] is True and meta['synthetic_source_split']=='val','Objects are not seen-val synthetic copies')
            for name,h in contract['input_sha256'].items():
                require(sha(objects/oid/name)==h,'Point-SAM/C source input differs')
                originals[str(objects/oid/name)]=h
            sidecar=read(pointsam_root/'pointsam/predictions/mask'/protocol/(oid+'.json'))
            require({k:sidecar[k] for k in aggregation.IDENTITY_FIELDS}==contract['identity'],'Point-SAM point/prompt/visibility/target identity differs')
            probability=pointsam_root/'pointsam/predictions/mask'/protocol/(oid+'.npy')
            require(sha(probability)==sidecar['prediction_sha256'],'Point-SAM probabilities changed')
            for p in (probability,probability.with_suffix('.json')):originals[str(p)]=sha(p)
            pointsam_binding[protocol][oid]={'prediction_sha256':sha(probability),'identity':contract['identity'],
                                            'input_sha256':contract['input_sha256']}
    # Confirm each actual B source audited the same object bytes, including DINO and GT.
    for item in selected:
        source=Path(item['source_root']);audit=read(source/'audit.json')
        for name,h in audit['files_sha256'].items():
            p=objects.parent/'status.json' if name=='../status.json' else objects/name
            require(sha(p)==h,'Native inference and Point-SAM/C object bytes differ: '+name);originals[str(p)]=h
        for p in (source/'audit.json',source/'test/identity/config.json',source/'test/identity/metrics.json'):
            originals[str(p)]=sha(p)
    write(output/'SELECTED_CHECKPOINTS.json',model_bindings)
    write(output/'POINTSAM_REUSE_PROOF.json',{'official_backend_forward_previously_executed':True,'new_pointsam_forward':False,
      'prior_summary_sha256':sha(pointsam_root/'SUMMARY.json'),'prior_checkpoint_sha256':ps['checkpoint_sha256'],
      'manifest_sha256':sha(manifest),'all_point_target_prompt_visibility_hashes_equal':True,'objects':pointsam_binding})
    old_summary_sha=sha(native_batch.parent/'SUMMARY.json')
    executions={};thresholds={p:{} for p in ('text','click')}
    reason='SYNTHETIC current-main three-seed identity/E4/E5 smoke; no real test; frozen thresholds'
    for item in selected:
        protocol,seed=item['protocol'],item['seed'];name=protocol+'_seed'+seed
        bundle=output/'imported'/protocol/('seed'+seed);evalout=output/'c_evaluation'/protocol/('seed'+seed)
        argv=[sys.executable,'-m','srepair.eval.import_test_predictions','--source',str(Path(item['source_root'])/'test/identity'),
            '--objects',str(objects),'--manifest',str(manifest),'--output',str(bundle),'--checkpoint',item['checkpoint'],
            '--expected-checkpoint-sha',item['expected_checkpoint_sha256'],'--test-reason',reason,'--run-log',str(log),'--synthetic-test']
        imported=command(argv,'import_'+name,output);meta=read(bundle/protocol/'import_metadata.json')
        require(str(meta['seed'])==seed and meta['checkpoint_sha256']==item['expected_checkpoint_sha256']
                and meta['strict_state_dict_load'] is True,'Importer seed/strict-load proof mismatch')
        thresholds[protocol][seed]=meta['output_threshold']
        baselines={'raw':.5,'smooth16':.5,'pointsam_mask':.5} if protocol=='text' else {'raw':.1,'smooth16':.3,'pointsam_mask':.7}
        argv=[sys.executable,'-m','srepair.eval.evaluate','--objects',str(objects),'--output',str(evalout),
            '--split','test','--synthetic-test','--run-log',str(log),'--test-reason',reason,'--protocol',protocol,
            '--edits','--bootstrap','20','--prediction','main='+str(bundle),'--prediction',
            'pointsam_mask='+str(pointsam_root/'pointsam/predictions/mask')]
        for method,t in {**baselines,'main':meta['output_threshold']}.items():argv+=['--method-threshold',method+'='+str(t)]
        evaluated=command(argv,'evaluate_'+name,output)
        executions[name]={'import':imported,'evaluate':evaluated}
        print(json.dumps({'complete':name,'threshold':meta['output_threshold']}),flush=True)
    repetitions={}
    for protocol in ('text','click'):
        repetitions[protocol]={}
        for method in ('raw','smooth16','pointsam_mask'):
            masks={};edits={c:{} for c in aggregation.EDIT_CELLS};probabilities={}
            for seed in ('0','1','2'):
                root=output/'c_evaluation'/protocol/('seed'+seed)
                masks[seed]=read(root/protocol/'records.json')[method]
                for cell in edits:edits[cell][seed]=read(root/protocol/'edit_records.json')[method+'/'+cell]
                probabilities[seed]={oid:sha(root/'predictions'/method/protocol/(oid+'.npy')) for oid in template['protocols'][protocol]['objects']}
            aggregation.fold_runs(masks,'deterministic')
            for cell,records in edits.items():aggregation.fold_runs(records,'deterministic')
            require(all(value==probabilities['0'] for value in probabilities.values()),'Baseline probability bytes differ across seed evaluations')
            repetitions[protocol][method]={'all_three_repetitions_equal':True,'collapsed_reference_seed':'0',
                'mask_records_sha256':{s:aggregation.digest(v) for s,v in masks.items()},
                'edit_records_sha256':{c:{s:aggregation.digest(v) for s,v in byseed.items()} for c,byseed in edits.items()},
                'probability_sha256_by_seed':probabilities}
    write(output/'BASELINE_REPETITION_AUDIT.json',repetitions)
    receipt=copy.deepcopy(template);receipt['purpose']='Current-main actual seeds0/1/2 + six verified deterministic baselines; synthetic only'
    receipt['manifest']={'path':str(manifest),'sha256':sha(manifest)};receipt['tasks']=[]
    receipt['baseline_repetition_audit_sha256']=sha(output/'BASELINE_REPETITION_AUDIT.json')
    for protocol,spec in receipt['protocols'].items():
        spec['methods']['main']={'kind':'learned','seeds':['0','1','2'],'thresholds':thresholds[protocol]}
        for method,setting in spec['methods'].items():
            for seed in setting['seeds']:
                eval_seed='0' if setting['kind']=='deterministic' else seed
                root=output/'c_evaluation'/protocol/('seed'+eval_seed);cfg=read(root/'config.json')
                task={'protocol':protocol,'method':method,'seed':seed,'source_method':method,'output_root':str(root),
                    'evaluation_log':str(log),'log_entry_sha256':aggregation.digest(cfg['test_log_entry'])}
                task['file_sha256']={n:sha(root/n) for n in sorted(aggregation.required_files(task,spec['objects']))}
                task['summary_sha256']=task['file_sha256'][protocol+'/summary.json']
                if setting['kind']=='learned':
                    path=output/'imported'/protocol/('seed'+seed)/protocol/'import_metadata.json'
                    task['learned_binding']={'kind':'c_import_metadata','path':str(path),'sha256':sha(path),
                        'expected_checkpoint_sha256':read(path)['checkpoint_sha256']}
                receipt['tasks'].append(task)
    require(len(receipt['tasks'])==12,'Expected12 collapsed tasks')
    write(output/'synthetic_batch.json',receipt)
    summary=aggregation.run(output/'synthetic_batch.json',output/'aggregate',reason,log_path=log,synthetic=True,bootstrap=20)
    for protocol,groups in summary['tables'].items():
        for group,t in groups.items():
            require(t['segmentation']['main']['n_seeds']==3 and all(t['segmentation'][m]['n_seeds']==1 for m in ('raw','smooth16','pointsam_mask')),'Wrong seed collapse')
            require(set(t['edits'])==set(aggregation.EDIT_CELLS),'E5 cells missing')
    for path,h in originals.items():require(sha(path)==h,'Original artifact changed: '+path)
    require((sha(production_log) if production_log.exists() else None)==production_before,'Production test log changed')
    require(sha(native_batch.parent/'SUMMARY.json')==old_summary_sha,'Old81 execution proof changed')
    sourcecode={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),ROOT/'src/srepair/eval/import_test_predictions.py',
        ROOT/'src/srepair/eval/evaluate.py',ROOT/'src/srepair/eval/summarize_test_batch.py')}
    result={'schema':'srepair_current_main_synthetic_v1','complete':True,'synthetic_test':True,'learned_checkpoint_count':6,
      'strict_import_loads':6,'text_small_dino4000_seeds':[0,1,2],'click_pointnet2_dino8000_seeds':[0,1,2],
      'c_evaluations_with_edits':6,'deterministic_baseline_observations_verified':18,'deterministic_baselines_after_collapse':6,
      'aggregated_tasks':12,'groups':['seen','unseen'],'edit_cells':list(aggregation.EDIT_CELLS),
      'all_original_sources_unchanged':True,'production_log_unchanged':True,'new_B_forward_inference':False,
      'new_PointSAM_forward_inference':False,'PointSAM_prior_actual_backend_reused_after_hash_verification':True,
      'real_test_arrays_read':False,'training_performed':False,'thresholds_retuned':False,'bootstrap_resamples':20,
      'summary_sha256':sha(output/'aggregate/summary.json'),'input_provenance_sha256':originals,'source_sha256':sourcecode,
      'executions':executions,'scope':'Synthetic current-main interface coverage only; two copied seen-val objects, artificial seen/unseen. No final-test evidence or official registry freeze.'}
    write(output/'SUMMARY.json',result)
    (output/'REPORT.md').write_text('''# Current-main three-seed identity and E5 interface rehearsal

**Synthetic smoke only, not final-test performance.** The two objects are copied seen-validation examples; their seen/unseen labels are artificial.

The actual current-main checkpoints are text small+DINO at4000 updates, seeds0/1/2, and click PointNet+++DINO at8000 updates, seeds0/1/2. All six were already genuinely forwarded in the native checkpoint rehearsal. This new stage loads each distinct checkpoint strictly in the C importer, verifies its original seed and frozen output threshold, runs the common C test evaluator with E5, and aggregates12 tasks.

Raw, smooth16 and Point-SAM are evaluated in every seed run. Their prediction bytes, complete E4 records and all stretch/bend × soft/hard E5 records must agree across the three repetitions before collapsing to one deterministic baseline per protocol. Point-SAM probabilities are reused from the prior actual official-backend execution only after point order, target order, prompt, visibility and object input hashes match exactly.

The six learned seed observations remain separate and are then averaged per object before category-stratified bootstrap; deterministic baseline repeats collapse to six tasks. The resulting12 tasks cover both artificial groups and all four E5 operator/mode cells. Empty selections remain failures and validity uses the existing shared geometry controls.

There was no new B or Point-SAM inference, no training, no threshold/PCA retuning and no real-test access. Earlier81/87/93 and old8-task evidence remains unchanged. Only20 bootstrap resamples are used, and each artificial group contains one object, so the intervals have no generalization interpretation. Official test registration remains a separate team decision.

See `SELECTED_CHECKPOINTS.json`, `POINTSAM_REUSE_PROOF.json`, `BASELINE_REPETITION_AUDIT.json`, `synthetic_batch.json`, `SUMMARY.json` and `aggregate/summary.json` for exact identities, hashes, thresholds, logs and outcomes.
''')
    write(output/'ARTIFACT_MANIFEST.json',{str(p.relative_to(output)):sha(p) for p in sorted(output.rglob('*')) if p.is_file() and p.name!='ARTIFACT_MANIFEST.json'})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('native-batch','source-registry','pointsam-root','template','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=run(a.native_batch,a.source_registry,a.pointsam_root,a.template,a.output)
    print(json.dumps({k:r[k] for k in ('complete','learned_checkpoint_count','aggregated_tasks','real_test_arrays_read')},indent=2))
if __name__=='__main__':main()
