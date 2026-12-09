#!/usr/bin/env python3
"""Merge completed synthetic checkpoint rehearsals without repeating inference.

This inventory checks retained execution evidence and currently available original
paths. It does not freeze a production test registry or read real test arrays.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def require(ok,message):
    if not ok:raise ValueError(message)


def verify_source_pca(checkpoint, proof):
    hashes={}
    for name, expected in proof['pca_files_copied_unchanged'].items():
        require(name in ('pca.npz','pca.json'), 'Unexpected PCA source file')
        path=Path(checkpoint).parent/name
        require(path.is_file() and not path.is_symlink() and sha(path)==expected, 'Original PCA missing or changed: '+str(path))
        hashes[str(path)]=expected
    require(not hashes or {Path(p).name for p in hashes}=={'pca.npz','pca.json'}, 'Incomplete original PCA proof')
    return hashes


def verify_immutability(summary):
    for path,expected in summary['original_sha256'].items():
        require(Path(path).is_file() and sha(path)==expected, 'Original execution source changed: '+path)
    for path,expected in summary['production_log_sha256'].items():
        actual=sha(path) if Path(path).exists() else None
        require(actual==expected, 'Production test log changed: '+path)


def inspect_batch(root):
    root=Path(root).resolve();summary=read(root/'SUMMARY.json');registry=read(root/'registry.json')
    require(summary['schema']=='srepair_checkpoint_rehearsal_result_v1' and summary['complete'] is True
            and summary['synthetic_test'] is True and summary['forward_inference_performed'] is True
            and summary['strict_state_dict_load_by_original_B_CLI'] is True
            and summary['real_test_arrays_read'] is False and summary['training_performed'] is False,
            'Not a complete synthetic forward execution batch')
    require(summary['all_original_sources_unchanged'] is True and summary['original_production_logs_unchanged'] is True,
            'Source/log immutability was not verified')
    outcomes={r['id']:r for r in summary['runs']}
    require(len(outcomes)==len(summary['runs'])==len(registry['runs'])==summary['completed_checkpoints']
            ==summary['requested_checkpoints'] and set(outcomes)=={r['id'] for r in registry['runs']},'Incomplete/duplicate batch')
    require(sha(root/'aggregate/summary.json')==summary['aggregation_summary_sha256'],'Aggregate evidence changed')
    aggregate=read(root/'aggregate/summary.json')
    require(aggregate['complete'] is True and aggregate['synthetic_test'] is True
            and aggregate['original_test_arrays_read'] is False and aggregate['forward_inference_performed'] is False
            and aggregate['metrics_recomputed_from_gt'] is False, 'Aggregate scope/complete flags differ')
    verify_immutability(summary)
    require(aggregate['registered_checkpoint_runs']==len(outcomes)
            and aggregate['verified_checkpoint_condition_cells']==summary['checkpoint_condition_cells'], 'Condition count differs')
    artifact=read(root/'ARTIFACT_SHA256.json')
    require('SUMMARY.json' in artifact and 'registry.json' in artifact and 'aggregate/summary.json' in artifact,'Incomplete artifact digest')
    for relative,h in artifact.items():
        path=root/relative
        require(path.resolve().is_relative_to(root) and path.is_file() and not path.is_symlink(),'Unsafe/missing artifact path')
        require(sha(path)==h,'Changed batch artifact: '+relative)
    rows=[]
    for item in registry['runs']:
        outcome=outcomes[item['id']];proof=outcome['checkpoint_proof']
        require(outcome['status']=='complete' and outcome['execution']['exit_code']==0
                and outcome['conditions']==item['expected_transforms'],'Incomplete native CLI conditions')
        require(proof['source_checkpoint_sha256']==item['expected_original_sha256']
                and proof['model_tensors_equal'] is True and proof['all_other_checkpoint_fields_equal'] is True
                and set(proof['changed_fields'])=={'manifest_sha256'},'Unapproved checkpoint derivative')
        cp=Path(item['checkpoint']);audit=Path(item['training_audit'])
        require(sha(cp)==item['expected_original_sha256'] and sha(audit)==item['training_audit_sha256'], 'Original checkpoint/audit changed')
        pca_hashes=verify_source_pca(cp,proof)
        code=read(audit)['model_code_sha256']
        for name,h in code.items():
            require(Path(name).name==name and sha(Path(item['implementation_root'])/'src/srepair/model'/name)==h,
                    'Implementation source changed')
        rows.append({'id':item['id'],'protocol':item['protocol'],'method':item['method'],'seed':item['seed'],
            'updates':item['expected_updates'],'original_checkpoint':str(cp),'original_checkpoint_sha256':item['expected_original_sha256'],
            'checkpoint_config_sha256':item['expected_config_sha256'],'training_audit_sha256':item['training_audit_sha256'],
            'original_pca_source_sha256':pca_hashes,
            'implementation_root':item['implementation_root'],'original_conditions':item['expected_transforms'],
            'condition_count':len(item['expected_transforms']),'frozen_output_threshold':proof['output_threshold'],
            'derived_checkpoint_sha256':proof['derived_checkpoint_sha256'],'rehearsal_batch':str(root),
            'status':'path_verified_and_synthetic_forward_complete','new_inference_in_merge':False})
    return rows,{'root':str(root),'summary_sha256':sha(root/'SUMMARY.json'),'registry_sha256':sha(root/'registry.json'),
                'artifact_manifest_sha256':sha(root/'ARTIFACT_SHA256.json'),'checkpoint_runs':len(rows),
                'condition_cells':summary['checkpoint_condition_cells'],'batch_artifact_files_rehashed':len(artifact),
                'original_execution_sources_rehashed':len(summary['original_sha256']),
                'production_logs_rechecked':len(summary['production_log_sha256'])}


def merge(batches,output,pending_notes,resolved_notes):
    output=Path(output).resolve();require(not output.exists(),'Output exists; no overwriting old evidence')
    rows=[];sources=[]
    for root in batches:
        new,source=inspect_batch(root);rows.extend(new);sources.append(source)
    require(len({r['id'] for r in rows})==len(rows),'Duplicate run across batches')
    require(len({(r['protocol'],r['method'],r['seed']) for r in rows})==len(rows),'Duplicate method/seed across batches')
    require(len({str(Path(r['original_checkpoint']).resolve()) for r in rows})==len(rows),'Checkpoint path repeated across batches')
    require(len({r['original_checkpoint_sha256'] for r in rows})==len(rows),'Original checkpoint SHA repeated across path aliases')
    result={'schema':'srepair_synthetic_checkpoint_readiness_v1','created_utc':datetime.now(timezone.utc).isoformat(),
            'synthetic_only':True,'all_available_registered_paths_verified':True,'production_registry_frozen':False,
            'new_inference_performed':False,'training_performed':False,'real_test_arrays_read':False,
            'checkpoint_count':len(rows),'condition_cells':sum(r['condition_count'] for r in rows),
            'merge_script_sha256':sha(__file__),'input_batches':sources,'resolved_coverage':resolved_notes,'remaining_coverage':pending_notes,'runs':rows,
            'scope':'Append-only merge of separately executed synthetic B CLI batches; not real-test performance or all-model C E5 execution.'}
    output.mkdir(parents=True)
    (output/'readiness.json').write_text(json.dumps(result,indent=2)+'\n')
    with (output/'all_paths.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
        for row in rows:writer.writerow({**row,'original_conditions':'|'.join(row['original_conditions'])})
    lines=['# Available-checkpoint path and interface readiness','',f"Verified **{len(rows)} original checkpoint paths**, with **{result['condition_cells']} executed checkpoint-condition cells** across retained synthetic batches.",
      'No old inference was repeated. Every listed original checkpoint/audit, model source and retained batch artifact was rehashed. All model tensors and original conditions/thresholds remained unchanged in the prior synthetic executions.',
      '**These are synthetic interface results, not formal test scores or an approved production test registry.**',
      '', '## Resolved coverage',*['- '+s for s in resolved_notes],'','## Remaining coverage',*['- '+s for s in pending_notes],
      '', '| ID | Updates | Original conditions | Status |','|---|---:|---:|---|']
    lines.extend(f"| {r['id']} | {r['updates']} | {r['condition_count']} | verified + forward complete |" for r in rows)
    lines+=['','Full original paths, SHA-256, thresholds, implementation roots and source batches are in `all_paths.csv` and `readiness.json`. Each source batch retains its original historical pending notes; this merge records later resolutions without rewriting those notes.']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (output/'SHA256.json').write_text(json.dumps({f.name:sha(f) for f in output.iterdir() if f.is_file()},indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--pending-note',action='append',default=[])
    p.add_argument('--resolved-note',action='append',default=[]);a=p.parse_args()
    r=merge(a.batch,a.output,a.pending_note,a.resolved_note)
    print(json.dumps({'checkpoint_count':r['checkpoint_count'],'condition_cells':r['condition_cells'],'output':str(a.output)},indent=2))
if __name__=='__main__':main()
