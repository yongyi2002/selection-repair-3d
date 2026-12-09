#!/usr/bin/env python3
"""Package a COMPLETE independently audited/replayed E7 study, locally only.

No model loading, training, inference, dataset access, AWS, or publication.
Explicit allowlists produce models.zip, evidence.zip, MANIFEST.json and
SHA256SUMS. Original data, B references, benchmark weights/predictions and
private cloud-control records are never copied. Existing outputs are refused.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import zipfile


IDS=[f'click__{subset}__pointnet2__seed{seed}' for seed in range(3)
     for subset in ('p025','p050','p100')]
RUN_FILES=('checkpoint.pt','pca.npz','pca.json','config.json','audit.json','results.json',
           'val/identity/config.json','val/identity/metrics.json')
SECRET=re.compile(r'(?i)(x-amz-(?:signature|credential|security-token|algorithm)=|'
    r'aws_(?:secret_access_key|session_token|access_key_id)\s*[=:]|'
    r'"(?:secret_access_key|session_token|aws_access_key_id|aws_secret_access_key|'
    r'accesskeyid|secretaccesskey|sessiontoken|initial_url|private_lease)"\s*:|'
    r'-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b)')


def require(condition,message):
    if not condition:raise ValueError(message)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def load(path):return json.loads(Path(path).read_text())
def json_bytes(value):return (json.dumps(value,indent=2,allow_nan=False)+'\n').encode()


def checked(root,relative):
    path=Path(relative)
    require(not path.is_absolute() and '..' not in path.parts and '\\' not in relative,'Unsafe source member')
    candidate=root/path
    require(candidate.is_file() and not candidate.is_symlink(),'Missing or linked source: '+relative)
    require(candidate.resolve().is_relative_to(root),'Source escapes its admitted root')
    for parent in candidate.parents:
        if parent==root:break
        require(not parent.is_symlink(),'Linked source directory')
    return candidate


def scan_text(path):
    if path.suffix in ('.json','.jsonl','.md','.txt','.csv','.log','.sh'):
        require(SECRET.search(path.read_text(errors='replace')) is None,
                'Potential private cloud capability or credential in '+path.name+'; refused')


def public_receipt(path):
    """Build a new public subset; never copy the original cloud state/receipt."""
    value=load(path)
    allowed=('project','job_id','instance_id','launch_utc','deadline','budget_usd','phase')
    result={key:value[key] for key in allowed if key in value}
    plan=value.get('plan',{})
    fields=('region','compute','instance_type','ami','image_name','ami_owner','root_volume_gb',
            'required_vcpus','hourly_compute_usd','gp3_gb_month_usd','storage_reserve_hours',
            'other_cost_allowance_usd','estimated_run_and_24h_storage_usd',
            'shutdown_timer_minutes_from_bootstrap','training_budget_seconds','software')
    result['plan']={key:plan[key] for key in fields if key in plan}
    if 'software' in result['plan']:
        result['plan']['software']={key:plan['software'][key] for key in
            ('torch','numpy','scipy','python','threads') if key in plan['software']}
    result['bundle']={key:value.get('bundle',{})[key] for key in
                      ('sha256','bytes','e7_plan_sha256','registered_runs') if key in value.get('bundle',{})}
    require(result.get('project')=='SelectionRepairC-E7'
            and re.fullmatch(r'i-[0-9a-f]+',result.get('instance_id','')) is not None
            and re.fullmatch(r'[0-9a-f]{32}',result.get('job_id','')) is not None,
            'Require the actual E7 launch receipt/state, not another project')
    result.update(sanitized=True,original_receipt_sha256=sha(path),
                  omitted='Bucket/key details, credentials, lease capabilities, signed URLs, and unapproved fields',
                  cost_scope='Recorded admission estimate, not a final AWS invoice')
    require(SECRET.search(json_bytes(result).decode()) is None,'Unsafe value in allowed receipt field')
    return result


def collect(results_root,audit_root,receipt):
    root=Path(results_root).resolve();review=Path(audit_root).resolve()
    runtime=root/'outputs/c_e7_aws' if (root/'outputs/c_e7_aws/plan.json').is_file() else root
    require(runtime.is_relative_to(root),'Runtime root escaped results root')
    summary_path=checked(review,'summary.json');summary=load(summary_path)
    require(summary.get('schema')=='c_e7_independent_audit_v1'
            and summary.get('study_complete') is True and summary.get('completed_full_runs')==9
            and summary.get('expected_full_runs')==9 and summary.get('benchmark_excluded') is True
            and summary.get('all_nine_checkpoints_replayed') is True
            and summary.get('test_arrays_read') is False and summary.get('training_repeated') is False,
            'Require the complete nine-run independent audit and checkpoint replay')
    provenance=summary['provenance']
    require(provenance.get('metrics_recomputed_from_gt') is True
            and provenance.get('threshold_grids_independently_recomputed')==9
            and provenance.get('strict_checkpoint_loads')==9
            and provenance.get('replayed_probability_arrays')==495,'Incomplete independent verification')
    runs=summary.get('runs',[]);replays=summary.get('replays',[])
    require([r.get('run_id') for r in runs]==IDS and [r.get('run_id') for r in replays]==IDS,
            'Missing, duplicate, or reordered E7 registry')
    require(all(r.get('strict_checkpoint_load_and_inference') is True and r.get('objects')==55
                and r.get('threshold_refitted') is False and r.get('pca_refitted') is False for r in replays),
            'Not all nine checkpoints were replayed under frozen settings')
    plan_path,status_path=checked(runtime,'plan.json'),checked(runtime,'status.json')
    plan,status=load(plan_path),load(status_path)
    require(sha(plan_path)==provenance['runtime_plan_sha256']
            and sha(status_path)==provenance['status_sha256'],'Runtime artifacts changed since audit')
    require(status.get('status')=='complete' and status.get('completed')==IDS
            and status.get('completed_count')==9 and not status.get('unfinished_runs')
            and status.get('test_evaluated') is False and status.get('same_instance') is True,'Incomplete runtime study')
    development=[r for r in plan['runs'] if r['stage']=='development']
    require([r['name'] for r in development]==IDS,'Unexpected runtime full-run registry')
    models,evidence,registry={},{},[]
    summary_sha=sha(summary_path)
    for row,item in zip(runs,development):
        name=row['run_id'];subset=name.split('__')[1];seed=int(name[-1])
        folder=runtime/'development'/name
        cfg,audit,result=[load(checked(folder,n)) for n in ('config.json','audit.json','results.json')]
        require(cfg==item['config'] and cfg['steps']==audit['updates']==row['updates']==4000
                and cfg['protocol']=='click' and cfg['backbone']=='pointnet2' and cfg['source']=='real'
                and cfg['dino']=='pca64' and cfg['representation']=='raw' and cfg['seed']==seed
                and cfg['train_ids']['key']==subset and cfg['device']=='cpu' and cfg['threads']==4
                and audit['test_arrays_read'] is False and result['status']=='complete',
                'Run no longer satisfies the audited E7 protocol: '+name)
        require(audit['model_code_sha256']==provenance['model_code_sha256'],'Model source differs')
        for relative,expected in row['file_sha256'].items():
            require(relative in RUN_FILES and sha(checked(folder,relative))==expected,'Audited product changed: '+name)
        export=load(checked(folder,'val/identity/config.json'))
        prediction_hashes=row['prediction_sha256']
        require(len(prediction_hashes)==55 and set(prediction_hashes)==set(export['objects'])==set(audit['val_ids']),
                'Wrong validation object inventory')
        checkpoint_sha=sha(checked(folder,'checkpoint.pt'))
        pca=load(checked(folder,'pca.json'))
        require(checkpoint_sha==row['checkpoint_state']['checkpoint_sha256']==export['checkpoint_sha256']
                and sha(checked(folder,'pca.npz'))==row['checkpoint_state']['pca_sha256']==pca['pca_sha256']
                and pca==audit['pca'],'Checkpoint or PCA binding changed')
        prefix=f'E7_pointnet2/click/{subset}/seed{seed}'
        for relative in RUN_FILES:models[prefix+'/'+relative]=checked(folder,relative)
        for oid,expected in sorted(prediction_hashes.items()):
            require(Path(oid).name==oid and oid not in ('.','..'),'Unsafe object ID')
            relative=f'val/identity/{oid}.npy';path=checked(folder,relative)
            require(sha(path)==expected==export['objects'][oid]['sha256'],'Native prediction changed')
            models[prefix+'/'+relative]=path
        registry.append({'run_id':name,'subset':subset,'seed':seed,'updates':4000,'archive_directory':prefix,
            'checkpoint_sha256':checkpoint_sha,'pca_sha256':pca['pca_sha256'],'feature_scale':pca['feature_scale'],
            'output_threshold':result['output_threshold'],'parameters':audit['parameters'],
            'train_ids_sha256':audit['train_ids_sha256'],'probability_arrays':55,
            'evaluation_split':'seen validation','role':'E7-only p100 control; does not replace E6' if subset=='p100' else 'E7 learning-curve model'})
        for relative in (f'configs/{name}.json',f'logs/{name}.log',f'logs/{name}.runtime.json'):
            evidence['runtime/'+relative]=checked(runtime,relative)
        require(sha(evidence[f'runtime/configs/{name}.json'])==item['config_sha256'],'Runtime config changed')
        require(load(evidence[f'runtime/logs/{name}.runtime.json'])['steps']==4000,'Not a full-run timing record')
        for relative in ('audit.json','val/identity/config.json','val/identity/metrics.json',
                         'independent_replay_comparison.json','independent_target_deltas.json'):
            evidence[f'audit/replay/{name}/'+relative]=checked(review,f'replay/{name}/'+relative)
        replay_doc=load(evidence[f'audit/replay/{name}/independent_replay_comparison.json'])
        require(replay_doc==replays[IDS.index(name)],'Replay evidence changed since summary')
        for relative in (f'logs/{name}.log',f'logs/{name}.command.json'):
            evidence['audit/'+relative]=checked(review,relative)
    for relative in ('plan.json','status.json'):evidence['runtime/'+relative]=checked(runtime,relative)
    for relative in ('summary.json','preflight.json','records.json','curve.csv','per_run.csv','paired.csv','REPORT.md'):
        evidence['audit/'+relative]=checked(review,relative)
    # These are explicit runtime artifacts, never private_lease.json/initial.json.
    if runtime!=root:
        for name in ('hardware.json','terminal.json','progress.json','runner.log'):
            if (root/'runtime'/name).is_file():evidence['transport/'+name]=checked(root,'runtime/'+name)
    sanitized=public_receipt(receipt)
    require(sanitized['bundle'].get('e7_plan_sha256')==provenance['frozen_plan_sha256'],
            'Launch receipt is not bound to this frozen E7 plan')
    for path in set(models.values())|set(evidence.values()):scan_text(path)
    delivery={'schema':'c_e7_delivery_v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'source_summary_sha256':summary_sha,'full_runs':9,'prediction_arrays':495,'runs':registry,
        'original_data_included':False,'b_references_included':False,'benchmark_model_included':False,
        'replayed_arrays_duplicated':False,'test_arrays_read':False,'packager_performed_inference':False,
        'e7_p100_replaces_e6':False,'model_code_sha256':provenance['model_code_sha256'],
        'current_role':'Supplementary 4000-update controls; the later B 8000-update handoff is the current click main/E7 candidate',
        'original_input_files_read_by_packager':False}
    common={'REGISTRY.json':json_bytes(delivery)}
    model_text=('# E7 models and native validation predictions\n\n'
        'Nine fresh 4,000-update click / real raw / DINO PCA64 / PointNet++ models: '
        'p025, p050 and p100, each with seeds 0–2. Each run includes its checkpoint, '
        'subset-specific PCA, original config/audit/results and 55 native validation probability arrays. '
        'The E7 p100 runs are dedicated same-instance controls and never replace historical E6.\n\n'
        'The team subsequently supplied a separate 8000-update B batch for the click main model and E7. '
        'This completed 4000-update AWS batch is retained as supplementary development evidence, '
        'not a substitute for that newer batch.\n\n'
        'Use each saved output_threshold; do not substitute 0.5. Prediction rows follow '
        'meta.json/instance_targets and columns preserve the original 2048-point order. '
        'Original cloud paths are provenance; inference requires the matching project code and dataset. '
        'No original dataset or B reference checkpoint is included. The 100-step benchmark is excluded.\n\n'
        'These are development/seen-validation results with validation-selected thresholds, not final-test claims. '
        'MANIFEST.json lists every other member and its SHA-256. The external SHA256SUMS binds both ZIPs.\n')
    evidence_text=('# E7 execution and independent verification evidence\n\n'
        'This archive contains the original runtime plan/status, nine full-run logs/configs, '
        'an explicitly sanitized launch receipt, independent GT rescoring and actual checkpoint-replay evidence. '
        'The runtime plan retains the excluded timing-benchmark entry for provenance; benchmark models '
        'and probability arrays are absent. Replay probability arrays are not duplicated here: '
        'their hashes and measured differences remain in the replay evidence, while models.zip stores native predictions.\n\n'
        'No lease files, private URLs, credentials, raw dataset, or B reference files are copied. '
        'Packaging rehashes the audited native artifacts but does not repeat inference or read original dataset arrays. '
        'Reported cloud costs are admission estimates unless separately identified as final billing.\n')
    return models,{**common,'README.md':model_text.encode()},evidence,{
        **common,'README.md':evidence_text.encode(),'launch_receipt_public.json':json_bytes(sanitized)},delivery


def archive(output,files,generated):
    entries={name:{'sha256':sha(path),'bytes':path.stat().st_size} for name,path in files.items()}
    require(not set(files)&set(generated),'Duplicate archive entries')
    entries.update({name:{'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)} for name,data in generated.items()})
    for name in entries:
        require(not Path(name).is_absolute() and '..' not in Path(name).parts and '\\' not in name,'Unsafe ZIP name')
    manifest={'algorithm':'sha256','self_excluded':True,'files':dict(sorted(entries.items()))}
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED,compresslevel=6,strict_timestamps=False) as z:
        for name in sorted(entries):
            if name in files:z.write(files[name],name)
            else:z.writestr(name,generated[name])
        z.writestr('MANIFEST.json',json_bytes(manifest))
    with zipfile.ZipFile(output) as z:
        require(set(z.namelist())==set(entries)|{'MANIFEST.json'} and len(z.namelist())==len(entries)+1,
                'Archive membership changed')
        require(z.testzip() is None,'ZIP CRC failure')
        for name,record in entries.items():
            data=z.read(name)
            require(len(data)==record['bytes'] and hashlib.sha256(data).hexdigest()==record['sha256'],
                    'Archived bytes differ: '+name)
    return {'file':output.name,'sha256':sha(output),'bytes':output.stat().st_size,'members':len(entries)+1}


def package(results_root,audit_root,receipt,output):
    output=Path(output).resolve()
    require(not output.exists(),'Refusing to overwrite an existing delivery directory')
    models,mg,evidence,eg,delivery=collect(results_root,audit_root,receipt)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.e7_delivery_',dir=output.parent) as tmp:
        stage=Path(tmp)
        products=[archive(stage/'models.zip',models,mg),archive(stage/'evidence.zip',evidence,eg)]
        (stage/'MANIFEST.json').write_bytes(json_bytes({**delivery,'archives':products}))
        sums=[f"{p['sha256']}  {p['file']}" for p in products]
        sums.append(sha(stage/'MANIFEST.json')+'  MANIFEST.json')
        (stage/'SHA256SUMS').write_text('\n'.join(sums)+'\n')
        # Create the destination only after both archives and all hashes verify.
        output.mkdir()
        for path in stage.iterdir():os.link(path,output/path.name)
    return {'status':'packaged_locally_not_published','output':str(output),'archives':products,'full_runs':9}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root',type=Path,required=True)
    p.add_argument('--audit-output',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True,help='Original E7 launch state; only an explicit public subset is copied')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(argv)
    print(json.dumps(package(args.results_root,args.audit_output,args.receipt,args.output),indent=2))


if __name__=='__main__':main()
