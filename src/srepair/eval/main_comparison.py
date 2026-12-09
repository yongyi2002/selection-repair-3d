"""Run and aggregate C's development E4/E5 tables for three imported B seeds."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import json
from pathlib import Path

from .evaluate import main as evaluate
from .predictions import file_sha256
from .stats import summarize_runs, paired_comparison


SEEDS = (0, 1, 2)
PROTOCOLS = ('text', 'click')
CONDITIONS = ('calibrated', 'fixed_0_5')
METHODS = ('raw', 'smooth16', 'pointsam_mask', 'repair_main')
EDIT_FIELDS = ('completion', 'target_nrmse', 'non_target_rms', 'non_target_rms_over_height',
               'success', 'empty_selection', 'failed_completion', 'failed_target_nrmse', 'failed_non_target_rms')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def seed_records(by_seed, method):
    """Deterministic baselines must be identical; do not pretend they have seeds."""
    if method == 'repair_main':
        return {str(seed): rows[method] for seed, rows in by_seed.items()}
    first = by_seed[0][method]
    if any(rows[method] != first for rows in by_seed.values()):
        raise ValueError(f'Deterministic baseline changed between training seeds: {method}')
    return {'deterministic': first}


def edit_records(rows):
    return [{'object_id': row['object_id'], 'category': row['category'], 'target_id': row['target_id'],
             'metrics': {key: float(row['evaluation'][key]) for key in EDIT_FIELDS}}
            for row in rows if row['evaluation']['valid']]


def aggregate(root, bootstrap=5000, bootstrap_seed=20261125):
    root = Path(root)
    plan = read(root/'plan.json')
    summary = {'purpose': plan['purpose'], 'test_evaluated': False,
               'threshold_policy': plan['threshold_policy'], 'runs': plan['runs'],
               'limitations': plan['limitations'], 'tables': {}}
    controls_reference = {}
    for condition in CONDITIONS:
        summary['tables'][condition] = {}
        for protocol in PROTOCOLS:
            folders = {seed: root/'runs'/condition/protocol/f'seed{seed}'/protocol for seed in SEEDS}
            source = {seed: read(folder/'records.json') for seed, folder in folders.items()}
            # Add empty-selection counts to segmentation without changing stored original metrics.
            for rows in source.values():
                for records in rows.values():
                    for row in records:
                        row['metrics']['empty_selection'] = float(row['metrics']['tp'] + row['metrics']['fp'] == 0)
            prepared = {m: seed_records(source, m) for m in METHODS}
            table = {'segmentation': {m: summarize_runs(data, num_resamples=bootstrap, seed=bootstrap_seed)
                                      for m, data in prepared.items()},
                     'paired_segmentation': {m: paired_comparison(prepared['repair_main'], prepared[m],
                                               num_resamples=bootstrap, seed=bootstrap_seed)
                                             for m in METHODS if m != 'repair_main'},
                     'edits': {}, 'paired_edits': {}, 'invalid_edit_records': {}}
            e = {seed: read(folder/'edit_records.json') for seed, folder in folders.items()}
            for op in ('stretch', 'bend'):
                for mode in ('soft', 'hard'):
                    key = f'{op}/{mode}'
                    selected = {seed: {m: edit_records(rows[f'{m}/{key}']) for m in METHODS}
                                for seed, rows in e.items()}
                    edit_prepared = {m: seed_records(selected, m) for m in METHODS}
                    table['edits'][key] = {m: summarize_runs(data, num_resamples=bootstrap, seed=bootstrap_seed)
                                          for m, data in edit_prepared.items()}
                    table['paired_edits'][key] = {m: paired_comparison(edit_prepared['repair_main'], edit_prepared[m],
                                                 num_resamples=bootstrap, seed=bootstrap_seed)
                                                 for m in METHODS if m != 'repair_main'}
                    table['invalid_edit_records'][key] = {
                        m: {str(seed): sum(not row['evaluation']['valid'] for row in e[seed][f'{m}/{key}'])
                            for seed in SEEDS} for m in METHODS}
            controls = read(folders[0]/'gt_edit_controls.json')
            for folder in folders.values():
                if read(folder/'gt_edit_controls.json') != controls:
                    raise ValueError('GT controls changed between seeds')
            if protocol in controls_reference and controls_reference[protocol] != controls:
                raise ValueError('GT controls changed between threshold policies')
            controls_reference[protocol] = controls
            table['gt_controls'] = {'checks': len(controls),
                'valid': sum(r['evaluation']['valid'] for r in controls),
                'passed': sum(r['evaluation']['valid'] and r['evaluation']['success'] for r in controls),
                'note': 'Repeated controls are not additional independent samples.'}
            summary['tables'][condition][protocol] = table
    summary['unique_gt_controls'] = {
        'checks': sum(len(v) for v in controls_reference.values()),
        'passed': sum(r['evaluation']['valid'] and r['evaluation']['success']
                      for v in controls_reference.values() for r in v),
        'n_independent_objects': len(plan['object_ids']),
        'note': 'Same 55 objects in both protocols; targets and operations are not independent objects.'}
    # Soft weights do not depend on threshold; exact values must match for all seeds/methods.
    for protocol in PROTOCOLS:
        for op in ('stretch', 'bend'):
            if (summary['tables']['calibrated'][protocol]['edits'][f'{op}/soft']
                    != summary['tables']['fixed_0_5'][protocol]['edits'][f'{op}/soft']):
                raise ValueError('Soft edit changed between threshold policies')
    write(root/'main_summary.json', summary)
    write_markdown(root, summary)
    return summary


def write_markdown(root, summary):
    lines = ['# C main-model development comparison', '',
             'These are repeatedly tuned **seen-validation results**, not final-test generalization. '
             'All methods share the same seven threshold candidates. The calibrated table uses each selected threshold; '
             'the fixed-0.5 table is supplementary. Three training seeds remain 55 independent objects.', '',
             '## Run and threshold table', '', '| Policy | Protocol | Seed | Raw | Smooth | Point-SAM | Main | Parameters | Updates |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary['runs']:
        t=r['thresholds']
        lines.append(f"| {r['condition']} | {r['protocol']} | {r['seed']} | {t['raw']} | {t['smooth16']} | {t['pointsam_mask']} | {t['repair_main']} | {r['reported_parameters']} | {r['reported_updates']} |")
    for condition in CONDITIONS:
        for protocol in PROTOCOLS:
            t=summary['tables'][condition][protocol]
            lines += ['',f'## {condition} / {protocol}', '', '| Method | IoU (%) | Object CI (%) | Seed SD (pp) | Precision (%) | Recall (%) | Background FPR (%) | Empty selection (%) |',
                      '|---|---:|---|---:|---:|---:|---:|---:|']
            for method,item in t['segmentation'].items():
                m=item['mean'];ci=item['ci']['iou'];sd=item['seed_std']['iou']
                spread='n/a' if sd is None else f'{100*sd:.3f}'
                lines.append(f"| {method} | {100*m['iou']:.3f} | [{100*ci[0]:.3f}, {100*ci[1]:.3f}] | {spread} | {100*m['precision']:.3f} | {100*m['recall']:.3f} | {100*m['background_fpr']:.3f} | {100*m['empty_selection']:.3f} |")
            lines += ['', 'Main model seed IoUs: ' + ', '.join(f"{s}: {100*v['iou']:.3f}%" for s,v in t['segmentation']['repair_main']['seed_scores'].items())+'.',
                      '', '| Main minus baseline | IoU delta (pp) | Paired object CI (pp) |', '|---|---:|---|']
            for name,item in t['paired_segmentation'].items():
                ci=item['paired_ci']['iou']
                lines.append(f"| {name} | {100*item['mean']['iou']:.3f} | [{100*ci[0]:.3f}, {100*ci[1]:.3f}] |")
            lines += ['', '| Category | Raw IoU | Smooth IoU | Point-SAM IoU | Main IoU | Objects |', '|---|---:|---:|---:|---:|---:|']
            categories=t['segmentation']['repair_main']['categories']
            for cat,row in categories.items():
                values=[100*t['segmentation'][m]['categories'][cat]['metrics']['iou'] for m in METHODS]
                lines.append(f"| {cat} | " + ' | '.join(f'{v:.3f}' for v in values) + f" | {row['n_objects']} |")
            for key,methods in t['edits'].items():
                lines += ['',f'### Edit: {key}', '', '| Method | Success (%) | Object CI (%) | Completion | Target NRMSE | Background RMS / height (%) | Empty (%) | Failed completion (%) | Failed background (%) |',
                          '|---|---:|---|---:|---:|---:|---:|---:|---:|']
                for method,item in methods.items():
                    m=item['mean'];ci=item['ci']['success']
                    lines.append(f"| {method} | {100*m['success']:.3f} | [{100*ci[0]:.3f}, {100*ci[1]:.3f}] | {m['completion']:.3f} | {m['target_nrmse']:.3f} | {100*m['non_target_rms_over_height']:.3f} | {100*m['empty_selection']:.3f} | {100*m['failed_completion']:.3f} | {100*m['failed_non_target_rms']:.3f} |")
    lines += ['', '## Interpretation limits', ''] + ['- '+x for x in summary['limitations']]
    lines += ['', '## Main findings and boundaries', '',
              'The calibrated main model improves over smoothing in the category-macro development comparison in both protocols. '
              'However, much of this average gain comes from Mug; Lamp regresses and several other categories change only slightly. '
              'Do not describe the improvement as uniform across categories.', '',
              'In the click task, calibrated Point-SAM has the higher mean IoU; the paired main-minus-Point-SAM interval crosses zero. '
              'The text and click tasks therefore support different conclusions.', '',
              'Controlled edit success remains low even when segmentation IoU improves. The threshold selected for IoU is not selected '
              'for edit success; the supplementary fixed-0.5 edit table must not be retroactively used to change the declared primary threshold policy.']
    if 'additional_artifact_verification' in summary:
        v=summary['additional_artifact_verification']
        lines += ['', '## Subsequently supplied checkpoint verification', '',
                  f"An independent CPU replay of the later checkpoint-bound package reproduced {v['replayed_arrays']} probability arrays exactly "
                  f"(maximum absolute error {v['max_absolute_error']}). Its {v['previous_main_dino_arrays_identical']} main-model arrays are "
                  'byte-identical to the original main handoff evaluated here, so these metrics need no replacement. '
                  'The original predictions-only import metadata remains unchanged. This verifies validation inference, not the historical training execution. '
                  'See additional_weight_verification.json for the audit reference and hash.']
    controls=summary['unique_gt_controls']
    lines += ['',f"GT controls: {controls['passed']}/{controls['checks']} unique protocol/target/operator checks; these remain {controls['n_independent_objects']} independent objects.",
              '', 'All per-target records, per-object results, per-seed scores, confidence intervals, paired category differences and input hashes are retained in JSON.']
    (root/'summary.md').write_text('\n'.join(lines)+'\n')


def run(objects, imports, pointsam, calibration, output, *, bootstrap=5000):
    objects,imports,pointsam,calibration,output=map(Path,(objects,imports,pointsam,calibration,output))
    if output.exists():
        raise FileExistsError(output)
    selected=read(calibration)
    jobs=[];object_ids=None
    for condition in CONDITIONS:
        for protocol in PROTOCOLS:
            for seed in SEEDS:
                method=imports/f'seed{seed}'/'repair_main'
                meta=read(method/protocol/'import_metadata.json')
                if meta['protocol']!=protocol or meta['seed']!=seed or meta['split']!='val' or meta['test_evaluated']:
                    raise ValueError('B import metadata mismatch')
                if object_ids is None:object_ids=meta['object_ids']
                if meta['object_ids']!=object_ids:raise ValueError('Object sets differ between runs')
                source=Path(meta['source'])
                b_config=read(source/'config.json')['config']
                b_audit=read(source.parents[1]/'audit.json')
                thresholds={m: selected[protocol][m]['threshold'] for m in METHODS[:-1]}
                thresholds['repair_main']=meta['output_threshold']
                if condition=='fixed_0_5':thresholds={m:.5 for m in METHODS}
                jobs.append({'condition':condition,'protocol':protocol,'seed':seed,'thresholds':thresholds,
                             'method_root':str(method.resolve()),'import_metadata':meta,
                             'b_model_configuration':b_config,'reported_parameters':b_audit['parameters'],
                             'reported_updates':b_audit['updates'],
                             'output':str((output/'runs'/condition/protocol/f'seed{seed}').resolve())})
    output.mkdir(parents=True,exist_ok=False)
    (output/'logs').mkdir()
    protocol_doc=Path(__file__).resolve().parents[3]/'docs/c_e5_protocol_20261125.md'
    plan={'created_utc':datetime.now(timezone.utc).isoformat(),'purpose':'Descriptive E4/E5 on repeatedly tuned seen-val only',
          'test_evaluated':False,'object_ids':object_ids,'n_independent_objects':len(object_ids),'runs':jobs,
          'calibration_sha256':file_sha256(calibration),'c_e5_protocol_sha256':file_sha256(protocol_doc),
          'threshold_policy':'Same candidates .1,.2,.3,.4,.5,.6,.7 and B exact IoU/tie rule; fixed .5 supplementary',
          'limitations':['Methods and thresholds were repeatedly selected on these validation objects; scores are not held-out generalization.',
                         'Object bootstrap conditions on selected settings and does not account for selection optimism; seed SD is separate.',
                         'B probabilities and reported training metadata are evaluated; artifact replay and training provenance are separate audit claims.',
                         'Point-SAM is official pretrained, no project fine-tuning; possible PartNet/ShapeNet pretraining overlap prevents strict unseen-object claims.',
                         'Point-SAM uses the prior portable CPU path, 512/64 grouping, official train/eval RGB normalization; CUDA parity is unverified.',
                         'Point-SAM receives the same exact positive clicks; text uses the fixed mask adapter and unknown points become negative mask evidence.',
                         'Fixed soft/hard LBS metrics do not guarantee mesh connectivity, topology, collisions or natural deformation. Empty predictions remain failures.']}
    write(output/'plan.json',plan)
    write(output/'status.json',{'status':'running','completed':[],'test_evaluated':False})
    done=[]
    for job in jobs:
        label=f"{job['condition']}__{job['protocol']}__seed{job['seed']}"
        args=['--objects',str(objects),'--output',job['output'],'--protocol',job['protocol'],
              '--bootstrap',str(bootstrap),'--edits',
              '--prediction',f'pointsam_mask={pointsam}', '--prediction',f"repair_main={job['method_root']}"]
        for method,threshold in job['thresholds'].items():args+=['--method-threshold',f'{method}={threshold}']
        print(json.dumps({'starting':label}),flush=True)
        with (output/'logs'/f'{label}.log').open('x') as stream,redirect_stdout(stream),redirect_stderr(stream):
            evaluate(args)
        done.append(label)
        write(output/'status.json',{'status':'running','completed':done,'test_evaluated':False})
    result=aggregate(output,bootstrap=bootstrap)
    write(output/'status.json',{'status':'complete','completed':done,'test_evaluated':False})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('objects','imports','pointsam','calibration','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--bootstrap',type=int,default=5000)
    args=parser.parse_args()
    run(**vars(args))


if __name__=='__main__':
    main()
