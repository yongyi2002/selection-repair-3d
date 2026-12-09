"""Append-only PointNet++ real+DINO E5 follow-up on the existing seen-val protocol.

Only the six PointNet++ prediction runs are newly edited/scored. Previously
completed small-network and deterministic baseline records are reused verbatim.
This script neither selects a main model nor trains, changes thresholds, or
opens final-test targets.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import torch

from srepair.eval.evaluate import discover_objects, edit_transforms, load_protocol
from srepair.eval.import_b import import_predictions
from srepair.eval.lbs_edit import evaluate_edit
from srepair.eval.main_comparison import EDIT_FIELDS, edit_records, seed_records
from srepair.eval.predictions import file_sha256, read_prediction
from srepair.eval.stats import paired_comparison, summarize_runs


PROTOCOLS = ('text', 'click')
SEEDS = (0, 1, 2)
BASELINES = ('raw', 'smooth16', 'pointsam_mask', 'repair_main')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def select_runs(review):
    runs = [r for r in review['runs'] if r.get('arm') == 'b_dino']
    keys = [(r['protocol'], r['seed']) for r in runs]
    require(len(keys) == 6 and set(keys) == {(p, s) for p in PROTOCOLS for s in SEEDS},
            'Expected exactly six distinct real+DINO PointNet++ runs')
    for row in runs:
        require(row['status'] == 'complete_artifacts' and not row.get('errors') and row['updates'] == 4000,
                'Incomplete or unexpected PointNet++ run')
        cfg = read(Path(row['folder'])/'config.json')
        require(cfg['protocol'] == row['protocol'] and cfg['seed'] == row['seed']
                and cfg['backbone'] == 'pointnet2' and cfg['source'] == 'real'
                and cfg['dino'] == 'pca64' and cfg['representation'] == 'raw'
                and cfg['head'] == 'direct' and cfg['steps'] == 4000,
                'Run is not the requested real/raw/DINO/direct PointNet++ setting')
    return sorted(runs, key=lambda r: (PROTOCOLS.index(r['protocol']), r['seed']))


def markdown(summary):
    lines = ['# PointNet++ real+DINO: fixed-protocol E5 follow-up', '',
             'The small-network and raw/smoothing/Point-SAM E5 evaluations were already complete. '
             'This follow-up adds only the six PointNet++ real+DINO runs (text/click, seeds 0/1/2). '
             'It does not designate PointNet++ as the main model. No training, AWS execution or final-test evaluation occurred here.', '',
             'Operators and success criteria are unchanged: stretch 1.2; bend 20 degrees; the original Y-up bbox-bottom pivot and object-height span; '
             'completion [0.8,1.2], target NRMSE <=0.5, background RMS <=0.002 times height. '
             'The same stored 2,048-point order and GT targets are verified against the previous E5 inputs.', '',
             'Hard weights use each run\'s already frozen validation-IoU threshold; soft weights use unchanged probabilities. '
             'No threshold is selected from these edit results. Baseline numbers and records are reused without recomputing baseline geometry.', '',
             '| Protocol | Seed | Frozen PointNet++ threshold |', '|---|---:|---:|']
    for row in summary['runs']:
        lines.append(f"| {row['protocol']} | {row['seed']} | {row['threshold']} |")
    for protocol, table in summary['protocols'].items():
        lines += ['', f'## {protocol}', '']
        for key, methods in table['edits'].items():
            lines += [f'### {key}', '',
                      '| Method | Success (%) | Object CI (%) | Seed SD (pp) | Completion | Target NRMSE | Background RMS/height (%) | Empty (%) | Failed background (%) |',
                      '|---|---:|---|---:|---:|---:|---:|---:|---:|']
            for method, result in methods.items():
                v=result['mean'];ci=result['ci']['success'];sd=result['seed_std']['success']
                spread='n/a' if sd is None else f'{100*sd:.3f}'
                lines.append(f"| {method} | {100*v['success']:.3f} | [{100*ci[0]:.3f},{100*ci[1]:.3f}] | {spread} | {v['completion']:.3f} | {v['target_nrmse']:.3f} | {100*v['non_target_rms_over_height']:.3f} | {100*v['empty_selection']:.3f} | {100*v['failed_non_target_rms']:.3f} |")
            lines += ['', '| PointNet++ minus comparison | Success delta (pp) | Paired object CI (pp) |', '|---|---:|---|']
            for method, result in table['paired_pointnet2_minus'][key].items():
                ci=result['paired_ci']['success']
                lines.append(f"| {method} | {100*result['mean']['success']:.3f} | [{100*ci[0]:.3f},{100*ci[1]:.3f}] |")
            lines += ['', '| Category | PointNet++ success (%) | Small success (%) | Point-SAM success (%) | Objects |', '|---|---:|---:|---:|---:|']
            for category, item in methods['repair_pointnet2']['categories'].items():
                values=[100*methods[m]['categories'][category]['metrics']['success']
                        for m in ('repair_pointnet2','repair_main','pointsam_mask')]
                lines.append(f"| {category} | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} | {item['n_objects']} |")
        lines += ['', '### Descriptive findings', '']
        for mode in ('soft','hard'):
            rates=[table['edits'][f'{op}/{mode}']['repair_pointnet2']['mean']['success']*100 for op in ('stretch','bend')]
            deltas=[table['paired_pointnet2_minus'][f'{op}/{mode}']['repair_main']['mean']['success']*100 for op in ('stretch','bend')]
            lines.append(f"- {mode}: PointNet++ success is {rates[0]:.3f}% for stretch and {rates[1]:.3f}% for bend; differences from the existing small network are {deltas[0]:+.3f} and {deltas[1]:+.3f} percentage points.")
    lines += ['', '## Boundaries', '',
              '- This is a new descriptive validation observation using already tuned models and thresholds, not a final-test result or evidence that the main model has been adopted.',
              '- Targets are averaged within objects, three seeds are averaged per object, then objects within categories and categories equally. Bootstrap resamples paired objects within categories; 3 seeds do not become 165 independent objects.',
              '- Empty predictions remain valid failures. Invalid GT/operator cases are separately counted, not silently relabeled successful.',
              '- Imported PointNet++ weights and PCA are checked for artifact consistency, but this script does not run model inference or reproduce training.',
              '- The previous Point-SAM input/CPU portability and possible pretraining-overlap limitations still apply. Baseline threshold selection and all model development reused this validation set.',
              '- These displacement proxies do not establish mesh connectivity, topology, collision freedom or natural editing. GT success only checks operator/metric correctness.', '',
              f"GT controls: {summary['gt_controls']['passed']}/{summary['gt_controls']['checks']} unique protocol/target/operator checks, exactly matching the existing E5 controls; {summary['n_independent_objects']} independent objects.",
              '', 'Per-target records, per-seed scores, per-category results, full mean/CI tables, input hashes and paired differences are retained in JSON.']
    return '\n'.join(lines)+'\n'


def run(review_path, objects, manifest, previous, output, bootstrap=5000):
    review_path,objects,manifest,previous,output=map(Path,(review_path,objects,manifest,previous,output))
    if output.exists():raise FileExistsError(output)
    review=read(review_path);runs=select_runs(review)
    old_summary=read(previous/'main_summary.json')
    require(old_summary['test_evaluated'] is False, 'Previous table must be development-only')
    old_plan=read(previous/'plan.json')
    selected=discover_objects(objects,'val',old_plan['object_ids'])
    require(len(selected)==55,'Expected the same 55 independent validation objects')
    output.mkdir(parents=True,exist_ok=False)
    plan={'created_utc':datetime.now(timezone.utc).isoformat(),
          'purpose':'Additional PointNet++ real+DINO E5 validation observation; not main-model selection',
          'test_evaluated':False,'training_performed':False,'model_inference_performed':False,
          'main_model_selected':False,'old_baseline_geometry_recomputed':False,
          'review_summary_sha256':file_sha256(review_path),'previous_main_summary_sha256':file_sha256(previous/'main_summary.json'),
          'manifest_sha256':file_sha256(manifest),'previous_output':str(previous.resolve()),
          'object_ids':[m['object_id'] for _,m in selected],
          'hard_threshold_policy':'each run frozen validation-IoU threshold; unchanged',
          'operators':'reuse srepair.eval.evaluate.edit_transforms and srepair.eval.lbs_edit.evaluate_edit without overrides',
          'bootstrap_resamples':bootstrap,'bootstrap_seed':20261125,
          'script_sha256':file_sha256(Path(__file__)),
          'source_files_sha256':{str(p):file_sha256(p) for p in
              (Path(__file__).resolve().parents[1]/'src/srepair/eval/evaluate.py',
               Path(__file__).resolve().parents[1]/'src/srepair/eval/lbs_edit.py',
               Path(__file__).resolve().parents[1]/'src/srepair/eval/stats.py')},
          'runs':[{'run_id':r['run_id'],'protocol':r['protocol'],'seed':r['seed'],'folder':r['folder'],
                   'threshold':r['output_threshold'],'checkpoint_sha256':r['checkpoint_sha256']} for r in runs]}
    write(output/'plan.json',plan)
    write(output/'status.json',{'status':'running','completed':[],'test_evaluated':False})
    torch.set_num_threads(1)
    cache={};input_hashes={};controls={};old_records={}
    for protocol in PROTOCOLS:
        cache[protocol]={};input_hashes[protocol]={}
        reference=previous/'runs/calibrated'/protocol/'seed0'
        old_hashes=read(reference/'input_hashes.json')
        old_controls=read(reference/protocol/'gt_edit_controls.json')
        old_control_index={(r['object_id'],r['target_id'],r['operator']):r for r in old_controls}
        controls[protocol]=[]
        old_records[protocol]={s:read(previous/'runs/calibrated'/protocol/f'seed{s}'/protocol/'edit_records.json') for s in SEEDS}
        for folder,meta in selected:
            points,gt,_,_,hashes=load_protocol(folder,meta,protocol)
            oid=meta['object_id']
            require(hashes==old_hashes[oid][protocol],f'Current inputs differ from previous E5: {protocol}/{oid}')
            transforms,parameters=edit_transforms(points)
            cache[protocol][oid]=(folder,meta,points,gt,transforms)
            input_hashes[protocol][oid]=hashes
            for op,transformed in transforms.items():
                for target,y in enumerate(gt):
                    check={'object_id':oid,'target_id':target,'operator':op,'parameters':parameters,
                           'evaluation':evaluate_edit(points,y.astype(float),y,transformed)}
                    require(check==old_control_index[(oid,target,op)],'GT/operator controls differ from previous E5')
                    require(not check['evaluation']['valid'] or check['evaluation']['success'],'Valid GT check failed')
                    controls[protocol].append(check)
        (output/protocol).mkdir()
        write(output/protocol/'gt_edit_controls.json',controls[protocol])
    write(output/'input_hashes.json',input_hashes)
    records={p:{} for p in PROTOCOLS};completed=[];imported_metadata={}
    for row in runs:
        protocol,seed=row['protocol'],row['seed']
        folder=Path(row['folder']);destination=output/'imported'/f'seed{seed}'/'repair_pointnet2'
        metadata=import_predictions(folder/'val/identity',objects,manifest,destination)
        require(metadata['checkpoint_sha256']==row['checkpoint_sha256'],'Review checkpoint mismatch')
        threshold=metadata['output_threshold']
        require(threshold==row['output_threshold'],'Frozen output threshold changed')
        imported_metadata[row['run_id']]=metadata
        per_run={f'{op}/{mode}':[] for op in ('stretch','bend') for mode in ('soft','hard')}
        for oid,(obj,meta,points,gt,transforms) in cache[protocol].items():
            scores=read_prediction(destination/protocol,obj,protocol)
            require(file_sha256(folder/'val/identity'/f'{oid}.npy')==row['prediction_sha256'][oid],
                    'Source probabilities differ from reviewed arrays')
            for op,transformed in transforms.items():
                for target,y in enumerate(gt):
                    for mode in ('soft','hard'):
                        weights=scores[target] if mode=='soft' else (scores[target]>=threshold).astype(float)
                        result=evaluate_edit(points,weights,y,transformed)
                        result['empty_selection']=not bool(np.any(weights>0))
                        for name,passed in result['checks'].items():
                            result['failed_'+name]=bool(result['valid'] and not passed)
                        require(not (result['valid'] and result['empty_selection'] and result['success']),
                                'Empty selection was incorrectly counted as success')
                        per_run[f'{op}/{mode}'].append({'object_id':oid,'category':meta['category'],
                                                     'target_id':str(target),'evaluation':result})
        records[protocol][seed]=per_run
        (output/protocol/f'seed{seed}').mkdir()
        write(output/protocol/f'seed{seed}'/'edit_records.json',per_run)
        completed.append(row['run_id'])
        write(output/'status.json',{'status':'running','completed':completed,'test_evaluated':False})
        print(json.dumps({'completed_new_edit_run':row['run_id'],'frozen_threshold':threshold}),flush=True)
    summary={'purpose':plan['purpose'],'n_independent_objects':len(selected),'runs':plan['runs'],
             'test_evaluated':False,'main_model_selected':False,'protocols':{},
             'gt_controls':{'checks':sum(len(v) for v in controls.values()),
                            'passed':sum(x['evaluation']['valid'] and x['evaluation']['success'] for v in controls.values() for x in v)},
             'baseline_source':str(previous.resolve()),'baseline_main_summary_sha256':plan['previous_main_summary_sha256']}
    for protocol in PROTOCOLS:
        table={'edits':{},'paired_pointnet2_minus':{},'invalid_target_counts':{}}
        for op in ('stretch','bend'):
            for mode in ('soft','hard'):
                key=f'{op}/{mode}'
                learned={str(seed):edit_records(records[protocol][seed][key]) for seed in SEEDS}
                reused={seed:{m:edit_records(old_records[protocol][seed][f'{m}/{key}']) for m in BASELINES} for seed in SEEDS}
                baseline_runs={m:seed_records(reused,m) for m in BASELINES}
                # Existing summary values are reused, not refit or regenerated.
                table['edits'][key]=dict(old_summary['tables']['calibrated'][protocol]['edits'][key])
                table['edits'][key]['repair_pointnet2']=summarize_runs(learned,num_resamples=bootstrap,seed=20261125)
                table['paired_pointnet2_minus'][key]={m:paired_comparison(learned,b,num_resamples=bootstrap,seed=20261125)
                                                    for m,b in baseline_runs.items()}
                table['invalid_target_counts'][key]={str(s):sum(not x['evaluation']['valid'] for x in records[protocol][s][key]) for s in SEEDS}
                require(table['edits'][key]['repair_pointnet2']['n_objects']==len(selected),
                        'Unexpected valid-object set in new E5')
        summary['protocols'][protocol]=table
    write(output/'import_verification.json',imported_metadata)
    write(output/'summary.json',summary)
    (output/'FINDINGS.md').write_text(markdown(summary))
    write(output/'status.json',{'status':'complete','completed':completed,'test_evaluated':False,
                              'main_model_selected':False,'previous_results_unchanged':True})
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review',dest='review_path',type=Path,required=True)
    for key in ('objects','manifest','previous','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--bootstrap',type=int,default=5000)
    run(**vars(parser.parse_args()))
