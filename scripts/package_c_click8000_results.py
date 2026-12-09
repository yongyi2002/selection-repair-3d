#!/usr/bin/env python3
"""Create the local-only 8000-update audit/E4/E5 evidence asset.

The original B 15-model ZIP is a separate release asset. This script rehashes
that ZIP and all extracted original artifacts, but never copies model weights,
prediction arrays, original datasets or cloud-private records into evidence.zip.
No training, inference, test evaluation or publication is performed.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import tempfile

import package_c_e7_results as common

sha,load,require,checked=common.sha,common.load,common.require,common.checked
SOURCE_COMMIT='b08cbd09833ed12ec82c5657bb9d629949bcf0b7'
ARMS=('main_dino','no_dino','sim_no_dino','e7_p025','e7_p050')
EXPECTED={f'{a}__seed{s}' for a in ARMS for s in range(3)}
DOWNSTREAM_FILES=('REPORT.md','INTERPRETATION.md','summary.json','records.json','segmentation.csv',
    'continuous.csv','sensitivity.csv','paired.csv','e4_segmentation.png','e5_continuous.png',
    'e5_background_tolerance.png','gt_edit_controls.json','input_hashes.json','status.json',
    'evaluation_script_snapshot.py','MANIFEST.json')


def validate_complete(audit,status):
    require(audit.get('schema')=='c_click8000_independent_audit_v1'
        and audit.get('study_complete') is True
        and audit.get('expected_full_runs')==audit.get('completed_full_runs')==15
        and audit.get('all_fifteen_checkpoints_replayed') is True and audit.get('replayed_arrays')==825
        and audit.get('source_commit')==SOURCE_COMMIT and audit.get('test_arrays_read') is False
        and audit.get('final_test_arrays_read') is False and audit.get('training_repeated') is False,
        'Require the complete 15-model / 825-array independent audit')
    require(status.get('study_complete') is True and status.get('completed_full_runs')==15
        and status.get('expected_full_runs')==15 and status.get('test_arrays_read') is False,
        'Independent audit is not terminal-complete')
    rows=audit.get('runs',[])
    require(len(rows)==15 and {r['run_id'] for r in rows}==EXPECTED,'Missing or duplicate model audit')
    for row in rows:
        gt=row.get('independent_gt_recomputation',{});replay=row.get('replay',{})
        require(row['run_id']==f"{row['arm']}__seed{row['seed']}" and row.get('updates')==8000
            and row.get('checkpoint_loaded_weights_only') is True
            and len(row.get('prediction_sha256',{}))==55 and gt.get('verified') is True
            and gt.get('test_arrays_read') is False
            and [r['threshold'] for r in gt.get('threshold_scan',[])]==[.1,.2,.3,.4,.5,.6,.7]
            and replay.get('strict_checkpoint_load_and_inference') is True and replay.get('objects')==55
            and replay.get('threshold_refitted') is False and replay.get('pca_refitted') is False
            and replay.get('inputs_match_original_audit') is True,'Run lacks full frozen-model verification')
    return rows


def collect(audit_dir,downstream,source,model_archive):
    review,downstream,source=map(lambda p:Path(p).resolve(),(audit_dir,downstream,source))
    model_archive=Path(model_archive).resolve()
    audit_path=checked(review,'audit.json');audit=load(audit_path)
    rows=validate_complete(audit,load(checked(review,'status.json')))
    extraction=load(checked(review,'archive_verification.json'))
    require(sha(model_archive)==audit['archive_sha256']==extraction['archive_sha256']
            and extraction.get('archive_code_executed') is False,'Original B model ZIP changed')
    originals=extraction.get('all_file_sha256',{})
    require(bool(originals) and {p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()}==set(originals),
            'Extracted B handoff inventory changed')
    for relative,digest in originals.items():
        require(sha(checked(source,relative))==digest,'Original B artifact changed: '+relative)
    files={}
    for relative in ('REPORT.md','audit.json','runs.csv','status.json','archive_verification.json'):
        files['audit/'+relative]=checked(review,relative)
    if (review/'E5_PEER_REVIEW.md').is_file():
        files['audit/E5_PEER_REVIEW.md']=checked(review,'E5_PEER_REVIEW.md')
    for row in rows:
        name=row['run_id'];folder=source/'runs'/row['arm']/f"seed{row['seed']}"
        require(Path(row['folder']).resolve()==folder.resolve(),'Audit points outside this B delivery')
        require(row['file_sha256']['checkpoint.pt']==row['checkpoint_sha256'],'Checkpoint hash binding mismatch')
        for relative,digest in row['file_sha256'].items():
            require(sha(checked(folder,relative))==digest,'Model artifact changed since audit')
        for oid,digest in row['prediction_sha256'].items():
            require(Path(oid).name==oid and oid not in ('.','..'),'Unsafe prediction ID')
            require(sha(checked(folder,f'val/identity/{oid}.npy'))==digest,'Original prediction changed')
        records=checked(review,f'records/{name}.json')
        require(sha(records)==row['records_sha256'],'Original rescored records changed')
        files[f'audit/records/{name}.json']=records
        for relative in ('audit.json','results.json','independent_replay_comparison.json','independent_target_deltas.json',
                         'val/identity/config.json','val/identity/metrics.json'):
            files[f'audit/replay/{name}/{relative}']=checked(review,f'replay/{name}/{relative}')
        require(load(files[f'audit/replay/{name}/independent_replay_comparison.json'])==row['replay'],
                'Independent replay evidence changed')
        for relative in (f'logs/{name}.log',f'logs/{name}.command.json'):
            files['audit/'+relative]=checked(review,relative)
    downstream_manifest=load(checked(downstream,'MANIFEST.json'))
    require(set(downstream_manifest['files'])==set(DOWNSTREAM_FILES)-{'MANIFEST.json'},'Unexpected downstream evidence inventory')
    for relative,digest in downstream_manifest['files'].items():
        require(sha(checked(downstream,relative))==digest,'Downstream output changed after visual QA')
    summary=load(checked(downstream,'summary.json'));status=load(checked(downstream,'status.json'))
    repo=Path(__file__).resolve().parents[1]
    audit_bindings=[digest for name,digest in summary.get('source_sha256',{}).items()
                    if (Path(name) if Path(name).is_absolute() else repo/name).resolve()==audit_path]
    require(status.get('status')=='complete' and status.get('new_models')==3 and status.get('methods')==6
        and status.get('test_evaluated') is False and summary.get('schema')=='c_click8000_downstream_v1'
        and summary.get('test_evaluated') is False and summary.get('training_performed') is False
        and summary.get('model_inference_performed') is False and summary.get('n_objects')==55
        and summary.get('n_targets')==460 and summary.get('bootstrap_resamples')==5000
        and summary.get('tau_grid')==[.002,.005,.01,.02,.05]
        and audit_bindings==[sha(audit_path)],
        'Downstream evidence incomplete or linked to another model audit')
    require(sha(checked(downstream,'evaluation_script_snapshot.py'))==summary['script_sha256'],
            'Frozen numerical evaluator snapshot changed')
    require(summary['gt_controls']=={'checks':920,'passed':920},'GT controls not complete')
    for relative in DOWNSTREAM_FILES:files['downstream/'+relative]=checked(downstream,relative)
    for path in files.values():
        common.scan_text(path)
        if path.suffix=='.py':
            require(common.SECRET.search(path.read_text()) is None,'Private capability detected in source snapshot')
    registry={'schema':'c_click8000_evidence_delivery_v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'source_commit':SOURCE_COMMIT,'original_model_zip_sha256':sha(model_archive),
        'original_model_zip_bytes':model_archive.stat().st_size,'original_files_rehashed':len(originals),
        'independent_audit_sha256':sha(audit_path),'downstream_manifest_sha256':sha(downstream/'MANIFEST.json'),
        'independent_checkpoint_replays':15,'independent_probability_arrays':825,
        'byte_equal_replay_arrays':sum(r['replay']['byte_equal_arrays'] for r in rows),
        'max_replay_probability_error':max(r['replay']['max_absolute_probability_error'] for r in rows),
        'models_included':False,'native_or_replay_probability_arrays_included':False,
        'original_datasets_included':False,'b_reference_files_included':False,'cloud_private_records_included':False,
        'training_or_inference_performed_by_packager':False,'test_arrays_read':False,
        'model_runs':[{'run_id':r['run_id'],'checkpoint_sha256':r['checkpoint_sha256'],
                       'threshold':r['threshold'],'updates':8000,'subset':r['subset']} for r in rows]}
    readme='''# Click PointNet++ 8000-update verification and downstream evidence

This evidence asset accompanies the separately supplied original B 15-model ZIP.
It does not duplicate checkpoints, PCA arrays or native/replayed probability arrays.
All original archive bytes and extracted artifacts were rehashed before packaging.

B trained the 15 models at source commit b08cbd09833ed12ec82c5657bb9d629949bcf0b7:
main real+DINO, real without DINO, simulated without DINO, E7 p025 and E7 p050,
each with seeds 0, 1 and 2 and 8000 fresh updates on one local CPU host. A owns
E7 design/verification. The independent C audit loaded all 15 checkpoints,
rescored all seven thresholds against 55 seen-validation objects, and replayed
825 arrays. The original delivered probabilities define all reported statistics.

The 8000 budget was a post-hoc team decision after additional validation evidence,
not the output of the earlier stopping rule. Text and the original 4000-versus-
4000 E6 study remain unchanged. Historical 4000 and new 8000 runs used different
hosts; their comparison does not isolate update count or establish saturation.
All simulated-prompt 8000 runs chose 0.1, the lower boundary of the unchanged
seven-candidate threshold grid. This does not establish that thresholds below
0.1 would improve performance; no expanded grid was searched.

The downstream report compares raw, smooth-16, Point-SAM, small/4000,
PointNet++/4000 and main PointNet++/8000. Each retains its frozen threshold.
Mean click IoU is 55.292% versus Point-SAM's 52.244%, but the paired difference
interval [-2.184, 7.687] percentage points crosses zero. It is not a demonstrated
paired win over Point-SAM. Hard selections improve target coverage at greater
background displacement; soft weights show a different trade-off. Strict edit
success remains approximately 6–8%. All five background tolerances are reported
as post-hoc exploratory curves without changing the original 0.002 criterion.

Contents:
- audit/: complete model/GT/threshold audit, per-run records, actual replay
  metadata, replay differences, and command/execution logs; no replay NPYs.
- downstream/: English reports, all CSV/JSON results, three visually checked
  PNG figures, original GT controls/input hashes, and the exact numerical
  evaluator source snapshot. RENDERING.md explains the display-only correction.
- REGISTRY.json: original model ZIP hash and all checkpoint registrations.
- MANIFEST.json: byte count and SHA-256 of every other ZIP member.

The analysis unit remains 55 objects, not 460 click targets or 3 seeds. Object
intervals average seeds first, use 5000 category-stratified resamples, and do
not correct model/threshold selection or multiple comparisons. These are
development results; no final-test arrays were accessed. Point-displacement
metrics do not verify topology, connectivity, collision freedom or naturalness.
Point-SAM's exact checkpoint/object pretraining overlap remains unresolved.

The packager does not rerun training, inference, geometry or bootstrap analysis,
and performs no AWS action, commit, upload or publication. Original cloud/local
paths are retained as provenance; raw datasets and earlier B reference files
are absent. SHA256SUMS outside the ZIP binds the entire evidence asset and
external delivery manifest.
'''
    render=('# Figure rendering provenance\n\n'+summary.get('rendering_revision_note','')+'\n\n'
        +'Numerical evaluator SHA-256: `'+summary['script_sha256']+'`.\n\n'
        +'Final figure renderer SHA-256: `'+summary['render_script_sha256']+'`.\n\n'
        +'The statistics and CSV values were not recomputed during the display-only revision.\n')
    generated={'README.md':readme.encode(),'REGISTRY.json':common.json_bytes(registry),
               'downstream/RENDERING.md':render.encode()}
    return files,generated,registry


def package(audit_dir,downstream,source,model_archive,output):
    output=Path(output).resolve();require(not output.exists(),'Refusing to overwrite evidence delivery')
    files,generated,registry=collect(audit_dir,downstream,source,model_archive)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.click8000_evidence_',dir=output.parent) as temporary:
        stage=Path(temporary);product=common.archive(stage/'evidence.zip',files,generated)
        (stage/'MANIFEST.json').write_bytes(common.json_bytes({**registry,'asset':product}))
        (stage/'SHA256SUMS').write_text(product['sha256']+'  evidence.zip\n'+sha(stage/'MANIFEST.json')+'  MANIFEST.json\n')
        output.mkdir()
        for path in stage.iterdir():os.link(path,output/path.name)
    return {'status':'packaged_locally_not_published','output':str(output),'asset':product,
            'verified_original_files':registry['original_files_rehashed']}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('audit-dir','downstream','source','model-archive','output'):p.add_argument('--'+name,type=Path,required=True)
    print(json.dumps(package(**vars(p.parse_args(argv))),indent=2))


if __name__=='__main__':main()
