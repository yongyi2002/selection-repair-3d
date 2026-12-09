#!/usr/bin/env python3
"""Strict nine-run E7 artifact/GT audit and actual frozen-checkpoint CPU replay.

Only admitted train/seen-val paths are read. Original configurations, probability
files, checkpoints, and historical E6 evidence remain unchanged. Partial studies
cannot produce the formal three-point curve. Nothing trains or selects a new
threshold; the saved seven-threshold table is independently verified.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_c_e6_comparison as metrics_audit
from srepair.eval.e7_development import registered_ids, validate_plan, validate_product
from srepair.eval.replay_b_reference import compare_arrays
from srepair.eval.stats import summarize_runs, paired_comparison, aggregate_target_records
from srepair.model.data import read_manifest
from srepair.preprocess.e7_subsets import train_ids_sha256

load, sha, require = metrics_audit.load, metrics_audit.sha, metrics_audit.require
SUBSETS = ('p025', 'p050', 'p100')
COUNTS = {'p025': 74, 'p050': 145, 'p100': 290}
METRICS = ('iou', 'precision', 'recall')
BOOTSTRAP = 5000
BOOTSTRAP_SEED = 20261126


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def check_registry(runtime, status, frozen):
    """A timing benchmark or a partial/duplicated registry is never a full run."""
    expected = registered_ids()
    require(status.get('status') == 'complete' and status.get('completed') == expected
            and status.get('completed_count') == 9 and not status.get('unfinished_runs')
            and status.get('test_evaluated') is False and status.get('same_instance') is True,
            'Require all nine complete same-instance development runs')
    items = runtime.get('runs', [])
    development = [r for r in items if r.get('stage') == 'development']
    benchmark = [r for r in items if r.get('stage') == 'benchmark']
    require([r['name'] for r in development] == expected
            and len(benchmark) == 1 and len(items) == 10
            and benchmark[0]['name'] == 'benchmark_p100_seed0'
            and benchmark[0]['config']['steps'] == 100,
            'Runtime plan must contain nine full runs plus one excluded 100-step benchmark')
    for key, value in frozen.items():
        if key != 'runs':
            require(runtime.get(key) == value, 'Frozen/runtime plan mismatch: ' + key)
    return development


def bind_config(actual, planned):
    """Validate original cloud paths by suffix; do not rewrite saved provenance."""
    normalized = dict(actual)
    for key in ('objects', 'manifest', 'output', 'pca'):
        require(Path(actual[key]).parts[-len(Path(planned[key]).parts):] == Path(planned[key]).parts,
                'Unexpected original config path: ' + key)
        normalized[key] = planned[key]
    require(set(actual['train_ids']) == {'file', 'key'}, 'Unexpected training subset config')
    relative = Path(planned['train_ids']['file'])
    require(Path(actual['train_ids']['file']).parts[-len(relative.parts):] == relative.parts,
            'Unexpected original subset path')
    normalized['train_ids'] = {'file': planned['train_ids']['file'], 'key': actual['train_ids']['key']}
    require(normalized == planned, 'Training settings differ from the frozen E7 plan')


def locate_results(root):
    root = Path(root).resolve()
    candidates = [root] if (root / 'plan.json').is_file() else [p.parent for p in root.rglob('plan.json')]
    candidates = [p for p in candidates if (p / 'status.json').is_file()
                  and load(p / 'plan.json').get('schema') == 'c_e7_same_instance_v1']
    require(len(candidates) == 1, 'Provide a root containing exactly one E7 runtime plan')
    return candidates[0]


def checked_path(objects, relative, admitted):
    if relative == '../status.json':
        return objects.parent / 'status.json'
    parts = Path(relative).parts
    require(len(parts) == 2 and parts[0] in admitted and parts[1] not in ('.', '..'),
            'Input hash path is outside the admitted train/val population')
    path = (objects / relative).resolve()
    require(objects in path.parents, 'Input escapes object root')
    return path


def input_hashes(audit, plan, subset, objects, manifest_rows, cache):
    evidence = {}
    for split, expected_ids in (('train', plan['subsets'][subset]['train_ids']), ('val', plan['val_ids'])):
        require(audit[split + '_ids'] == expected_ids, 'Audit split/order mismatch')
        for oid in expected_ids:
            require(oid in manifest_rows and manifest_rows[oid]['split'] == split
                    and manifest_rows[oid]['seen'] is True, 'Nontrain/nonvalidation input requested')
        mapping = audit[split + '_files_sha256']
        expected_names = {'meta.json', 'points.npy', 'feat_vis.npy', 'dino_feat.npy',
                          'gt_mask_instance.npy', 'raw_prompt_click_logit.npy', 'prompt_vis_click.npy'}
        require(set(mapping) == {'../status.json'} | {oid + '/' + n for oid in expected_ids for n in expected_names},
                'Incomplete or extra recorded training/validation input hashes')
        for relative, digest in mapping.items():
            path = checked_path(objects, relative, set(expected_ids))
            key = str(path)
            if key not in cache:
                cache[key] = sha(path)
            require(cache[key] == digest, 'Local original input differs: ' + relative)
            packaged = 'data/status.json' if relative == '../status.json' else 'data/objects/' + relative
            require(plan['input_sha256'].get(packaged) == digest, 'Audit input differs from frozen payload')
            evidence[relative] = digest
    return evidence


def sample_schedule(seed, train_ids, objects, steps=4000, batch_size=4):
    """Independently reconstruct object/target draws from the recorded fresh seed."""
    targets = {}
    for oid in train_ids:
        meta = load(objects / oid / 'meta.json')
        require(meta['split'] == 'train' and meta['seen'] is True, 'Nontrain schedule metadata')
        targets[oid] = list(range(len(meta['instance_targets'])))
    rng, digest = random.Random(seed), hashlib.sha256()
    for _ in range(steps):
        keys = []
        for _ in range(batch_size):
            oid = rng.choice(train_ids)
            keys.append([oid, rng.choice(targets[oid])])
        digest.update(json.dumps(keys, separators=(',', ':')).encode())
    return digest.hexdigest()


def load_click_gt(objects, rows, expected):
    selected = [r for r in rows if r['split'] == 'val' and r['seen'] is True]
    require([r['object_id'] for r in selected] == expected and len(selected) == 55, 'Not the fixed 55 seen-val objects')
    values = {}
    for row in selected:
        oid = row['object_id']; folder = objects / oid; meta = load(folder / 'meta.json')
        require(all(meta[k] == row[k] for k in ('object_id', 'category', 'split', 'seen')), 'Validation metadata mismatch')
        points = np.load(folder / 'points.npy', allow_pickle=False)
        labels = np.load(folder / 'gt_mask_instance.npy', allow_pickle=False)
        require(points.shape == (2048, 3) and np.isfinite(points).all()
                and labels.shape == (len(meta['instance_targets']), 2048)
                and np.isin(labels, [0, 1]).all(), 'Bad validation arrays')
        values[oid] = {'category': meta['category'], 'targets': meta['instance_targets'],
                      'mask': labels.astype(bool), 'filename': 'gt_mask_instance.npy',
                      'gt_sha256': sha(folder / 'gt_mask_instance.npy'),
                      'meta_sha256': sha(folder / 'meta.json'), 'points_sha256': sha(folder / 'points.npy')}
    require(sum(len(x['targets']) for x in values.values()) == 460, 'Unexpected click target count')
    return {'protocol': 'click', 'objects': values}


def checkpoint_state(folder, cfg, audit, result, plan, subset):
    """Actual torch deserialization; original checkpoint fields stay unmodified."""
    state = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True)
    pca = load(folder / 'pca.json'); expected = plan['subsets'][subset]
    require(state.get('format_version') == 1 and state.get('config') == cfg
            and state.get('steps_completed') == 4000
            and state.get('manifest_sha256') == plan['manifest_sha256']
            and state.get('train_ids_sha256') == expected['train_ids_sha256']
            and state.get('output_threshold') == result['output_threshold']
            and state.get('pca_sha256') == expected['pca_sha256'] == sha(folder / 'pca.npz')
            and state.get('dino_feature_scale') == pca.get('feature_scale'), 'Checkpoint/provenance mismatch')
    require(audit['pca'] == pca and pca['train_ids'] == expected['train_ids']
            and pca['train_ids_sha256'] == expected['train_ids_sha256']
            and pca['manifest_sha256'] == plan['manifest_sha256']
            and pca['pca_sha256'] == expected['pca_sha256']
            and pca.get('source_pca_sha256') == expected['pca_sha256']
            and pca['centered'] is True and pca['whiten'] is False
            and pca['feature_scale_visible_train_points'] == expected['visible_train_points']
            and math.isclose(pca['feature_scale'], expected['feature_scale'], rel_tol=1e-6),
            'Wrong subset-specific PCA or feature scale')
    with np.load(folder / 'pca.npz', allow_pickle=False) as arrays:
        require(arrays['mean'].shape == (384,) and arrays['components'].shape == (64, 384)
                and np.isfinite(arrays['mean']).all() and np.isfinite(arrays['components']).all(), 'Bad PCA arrays')
    return {'checkpoint_sha256': sha(folder / 'checkpoint.pt'), 'torch_load_weights_only': True,
            'state_tensor_count': len(state['model']), 'pca_sha256': state['pca_sha256'],
            'feature_scale': state['dino_feature_scale'],
            'feature_scale_minus_prelaunch': pca['feature_scale'] - expected['feature_scale']}


def audit_run(folder, item, plan, objects, manifest_rows, ground_truth, cache, runtime_root):
    name = item['name']; _, subset, _, seed_label = name.split('__'); seed = int(seed_label[4:])
    cfg, audit, result = [load(folder / p) for p in ('config.json', 'audit.json', 'results.json')]
    planned = next(r['config'] for r in plan['runs'] if r['name'] == name)
    bind_config(cfg, planned)
    require(cfg == item['config'], 'Saved config differs from runtime plan')
    config_path = runtime_root / 'configs' / (name + '.json')
    require(load(config_path) == cfg and sha(config_path) == item['config_sha256'], 'Runtime config hash mismatch')
    validate_product(folder, cfg, plan, subset)
    require(audit['subset_file_sha256'] == plan['input_sha256']['data/splits/e7_subsets.json']
            and audit['train_ids_sha256'] == train_ids_sha256(plan['subsets'][subset]['train_ids'])
            and audit['train_ids_sha256'] == plan['subsets'][subset]['train_ids_sha256'], 'Subset ID hash mismatch')
    require(audit['torch_version'] == '2.5.1+cpu' and audit['numpy_version'] == '1.26.4', 'Training environment differs from frozen host')
    verified = input_hashes(audit, plan, subset, objects, manifest_rows, cache)
    schedule = sample_schedule(seed, audit['train_ids'], objects)
    require(schedule == audit['sample_schedule_sha256'], 'Training object/target schedule differs from fresh seed')
    state = checkpoint_state(folder, cfg, audit, result, plan, subset)
    records, _, evidence = metrics_audit.read_run(folder, 'click', 'b_dino', 'pointnet2', seed, ground_truth=ground_truth)
    timing_path = runtime_root / 'logs' / (name + '.runtime.json')
    timing = load(timing_path)
    require(timing['steps'] == 4000 and math.isfinite(timing['wall_seconds']) and timing['wall_seconds'] > 0,
            'Missing/invalid full-run wall time')
    require([r['step'] for r in result['trace']] == [1000, 2000, 3000, 4000]
            and all(math.isfinite(r['loss']) and r['elapsed_seconds'] > 0 for r in result['trace']), 'Unexpected training trace')
    evidence.update(run_id=name, subset=subset, train_objects=COUNTS[subset], actual_train_fraction=COUNTS[subset]/290,
                    process_wall_seconds=timing['wall_seconds'], sample_schedule_sha256=schedule,
                    input_hashes_verified=len(verified), checkpoint_state=state,
                    initialization_evidence='Frozen trainer constructs fresh model/optimizer per subprocess; no resume API or input repair weights',
                    independent_training_repeated=False)
    return records, evidence


def replay_run(folder, name, objects, manifest, gt, original_records, output):
    """Invoke B's unchanged real prediction CLI, with only supported path overrides."""
    destination = output / 'replay' / name
    command = [sys.executable, '-m', 'srepair.model.predict', '--checkpoint', str(folder / 'checkpoint.pt'),
               '--output', str(destination), '--split', 'val', '--objects', str(objects),
               '--manifest', str(manifest), '--device', 'cpu']
    import os
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'))
    write(output / 'logs' / (name + '.command.json'), {'argv': command, 'cwd': str(ROOT),
          'original_config_unchanged': True, 'path_overrides': ['objects', 'manifest', 'output'], 'threads': 4})
    started = time.perf_counter()
    with (output / 'logs' / (name + '.log')).open('x') as log:
        code = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    require(code == 0, 'Checkpoint replay failed: ' + name)
    audit = load(destination / 'audit.json'); old_audit = load(folder / 'audit.json')
    require(audit['split'] == 'val' and audit['test_log_entry'] is None
            and audit['files_sha256'] == old_audit['val_files_sha256']
            and audit['threshold_refitted'] is False and audit['pca_refitted'] is False,
            'Replay changed inputs, threshold or PCA')
    old = load(folder / 'val/identity/config.json'); new = load(destination / 'val/identity/config.json')
    require(new['checkpoint_sha256'] == old['checkpoint_sha256'] == sha(folder / 'checkpoint.pt')
            and new['output_threshold'] == old['output_threshold']
            and set(new['objects']) == set(old['objects']) == set(gt['objects']), 'Replay export binding mismatch')
    threshold = old['output_threshold']; arrays = []; replay_records = []
    for oid in sorted(gt['objects']):
        first, second = folder / 'val/identity' / (oid + '.npy'), destination / 'val/identity' / (oid + '.npy')
        p, q = np.load(first, allow_pickle=False), np.load(second, allow_pickle=False)
        require(new['objects'][oid]['targets'] == old['objects'][oid]['targets'] == gt['objects'][oid]['targets']
                and sha(second) == new['objects'][oid]['sha256'], 'Replay point/target order or hash mismatch')
        row = {'object_id': oid, **compare_arrays(p, q, threshold),
               'original_sha256': sha(first), 'replay_sha256': sha(second),
               'file_bytes_equal': sha(first) == sha(second)}
        arrays.append(row)
        for i, scores in enumerate(metrics_audit.numpy_binary_metrics(q, gt['objects'][oid]['mask'], threshold)):
            replay_records.append({'object_id': oid, 'category': gt['objects'][oid]['category'], 'target_id': i,
                                   'metrics': dict(zip(METRICS, scores.tolist()))})
    original = {(r['object_id'], r['target_id']): r['metrics'] for r in original_records}
    target_diff = [{**r, 'delta': {m: r['metrics'][m] - original[(r['object_id'], r['target_id'])][m] for m in METRICS}}
                   for r in replay_records]
    before, after = aggregate_target_records(original_records), aggregate_target_records(replay_records)
    result = {'run_id': name, 'strict_checkpoint_load_and_inference': True, 'objects': len(arrays),
              'threads': 4, 'seconds': time.perf_counter()-started,
              'max_absolute_probability_error': max(a['max_absolute_error'] for a in arrays),
              'mean_absolute_probability_error': sum(a['sum_absolute_error'] for a in arrays)/sum(a['values'] for a in arrays),
              'byte_equal_arrays': sum(a['file_bytes_equal'] for a in arrays),
              'frozen_threshold_mask_changes': sum(a['frozen_threshold_mask_differences'] for a in arrays),
              'category_macro_delta': {m: after['category_macro'][m]-before['category_macro'][m] for m in METRICS},
              'per_target_max_absolute_metric_delta': {m: max(abs(r['delta'][m]) for r in target_diff) for m in METRICS},
              'inputs_match_original_audit': True, 'threshold_refitted': False, 'pca_refitted': False,
              'arrays': arrays}
    write(destination / 'independent_target_deltas.json', target_diff)
    write(destination / 'independent_replay_comparison.json', result)
    return result


def aggregate_curve(data, plan, *, resamples=BOOTSTRAP):
    require(set(data) == set(SUBSETS) and all(set(data[s]) == {'0','1','2'} for s in SUBSETS),
            'Formal curve requires three complete seeds in every subset')
    groups = {s: summarize_runs(data[s], num_resamples=resamples, seed=BOOTSTRAP_SEED) for s in SUBSETS}
    pairs = []
    for high, low in (('p050','p025'), ('p100','p050'), ('p100','p025')):
        pairs.append({'method': high, 'baseline': low,
                      **paired_comparison(data[high], data[low], num_resamples=resamples, seed=BOOTSTRAP_SEED)})
    curve = []
    for subset in SUBSETS:
        g = groups[subset]
        row = {'subset': subset, 'train_objects': len(plan['subsets'][subset]['train_ids']),
               'actual_fraction': len(plan['subsets'][subset]['train_ids'])/290, 'seeds': 3,
               'validation_objects': g['n_objects'], 'validation_targets': g['n_targets']}
        for metric in METRICS:
            row.update({metric+'_mean': g['mean'][metric], metric+'_ci_low': g['ci'][metric][0],
                        metric+'_ci_high': g['ci'][metric][1], metric+'_seed_std': g['seed_std'][metric]})
        curve.append(row)
    return groups, pairs, curve


def csv_file(path, rows):
    with Path(path).open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def run(args):
    plan_path, objects, manifest = args.plan.resolve(), args.objects.resolve(), args.manifest.resolve()
    plan = load(plan_path); validate_plan(plan, ROOT, verify_files=False)
    require(plan.get('pretrained_weights_included') is False,
            'Frozen E7 package must not contain pretrained repair weights')
    require(sha(manifest) == plan['manifest_sha256'], 'Local manifest differs from frozen plan')
    rows = read_manifest(manifest); index = {r['object_id']:r for r in rows}
    for s in SUBSETS:
        ids = plan['subsets'][s]['train_ids']
        require(len(ids) == COUNTS[s] and ids == sorted(set(ids)), 'Subset count/order mismatch')
    require(set(plan['subsets']['p025']['train_ids']) < set(plan['subsets']['p050']['train_ids'])
            < set(plan['subsets']['p100']['train_ids']), 'Subsets must be strictly nested')
    model_hashes = {p.name: sha(p) for p in (ROOT / 'src/srepair/model').glob('*.py')}
    require(model_hashes == plan['model_code_sha256'], 'Frozen model code differs')
    runtime_root = locate_results(args.results_root); runtime = load(runtime_root/'plan.json'); status=load(runtime_root/'status.json')
    items = check_registry(runtime, status, plan)
    gt = load_click_gt(objects, rows, plan['val_ids']); gt['manifest_sha256'] = sha(manifest)
    data = {s:{} for s in SUBSETS}; runs=[]; cache={}
    for item in items:
        folder = runtime_root/'development'/item['name']
        records, evidence = audit_run(folder, item, plan, objects, index, gt, cache, runtime_root)
        data[evidence['subset']][str(evidence['seed'])] = records
        runs.append(evidence)
    out=args.output.resolve(); out.mkdir(parents=True, exist_ok=False); (out/'logs').mkdir()
    write(out/'preflight.json', {'complete_full_runs':9, 'frozen_plan_sha256':sha(plan_path),
          'runtime_plan_sha256':sha(runtime_root/'plan.json'), 'runs':runs, 'test_arrays_read':False})
    replays=[]
    for evidence in runs:
        name=evidence['run_id']; print('Replaying '+name,flush=True)
        replays.append(replay_run(runtime_root/'development'/name,name,objects,manifest,gt,
                                 data[evidence['subset']][str(evidence['seed'])],out))
    groups,pairs,curve=aggregate_curve(data,plan)
    history=None
    if args.historical_comparison:
        doc=load(args.historical_comparison)
        selected=[r for r in doc['runs'] if r['protocol']=='click' and r['arm']=='b_dino' and r['backbone']=='pointnet2']
        require(len(selected)==3 and {r['seed'] for r in selected}=={0,1,2},'Historical p100 context incomplete')
        history={'source_sha256':sha(args.historical_comparison),'scope':'Historical E6 context only; different job/host; not reused in E7 curve',
                 'per_seed_category_macro':{str(r['seed']):r['category_macro'] for r in selected}}
    sources={str(Path(__file__).resolve().relative_to(ROOT)):sha(Path(__file__)),
             'scripts/analyze_c_e6_comparison.py':sha(ROOT/'scripts/analyze_c_e6_comparison.py'),
             'src/srepair/eval/stats.py':sha(ROOT/'src/srepair/eval/stats.py')}
    summary={'schema':'c_e7_independent_audit_v1','study_complete':True,'expected_full_runs':9,'completed_full_runs':9,
             'created_utc':datetime.now(timezone.utc).isoformat(),'protocol':'click','backbone':'pointnet2',
             'source':'real','representation':'raw','dino':'pca64','test_arrays_read':False,'training_repeated':False,
             'benchmark_excluded':True,'all_nine_checkpoints_replayed':True,'runs':runs,'groups':groups,
             'comparisons':pairs,'curve':curve,'replays':replays,'historical_e6_context':history,
             'provenance':{'frozen_plan_sha256':sha(plan_path),'runtime_plan_sha256':sha(runtime_root/'plan.json'),
               'status_sha256':sha(runtime_root/'status.json'),'model_code_sha256':model_hashes,
               'source_sha256':sources,'verified_actual_input_files':len(cache),'metrics_recomputed_from_gt':True,
               'threshold_grids_independently_recomputed':9,'strict_checkpoint_loads':9,'replayed_probability_arrays':495,
               'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__},
               'subset_pca':plan['subsets'],'original_paths_preserved':True},
             'limitations':['Seen-validation development results, not final test; thresholds selected on these same objects.',
               'Fixed 4000 updates, not fixed epochs; each subset uses its own training-only PCA and scale.',
               'New p100 is the E7 same-job control; historical E6 is unchanged and excluded from the curve.',
               'Object CIs average the three fixed seeds first and do not include seed/model-selection uncertainty.',
               'Replay environment differs from the training host; all floating-point and mask differences are retained.']}
    # Check source artifacts remained bound after replay; never rewrite cloud config/audit paths.
    for r in runs:
        folder=Path(r['folder'])
        for rel,digest in r['file_sha256'].items(): require(sha(folder/rel)==digest,'Original product changed during replay')
        for oid,digest in r['prediction_sha256'].items(): require(sha(folder/'val/identity'/f'{oid}.npy')==digest,'Original probability changed')
    require({p.name:sha(p) for p in (ROOT/'src/srepair/model').glob('*.py')}==model_hashes,'Model source changed during audit')
    write(out/'summary.json',summary);write(out/'records.json',data)
    csv_file(out/'curve.csv',curve)
    csv_file(out/'per_run.csv',[{'run_id':r['run_id'],'subset':r['subset'],'seed':r['seed'],'train_objects':r['train_objects'],
       'threshold':r['output_threshold'],**r['category_macro'],'training_seconds':r['elapsed_seconds'],
       'process_wall_seconds':r['process_wall_seconds'],'pca_sha256':r['checkpoint_state']['pca_sha256']} for r in runs])
    csv_file(out/'paired.csv',[{'method':p['method'],'baseline':p['baseline'],'metric':m,'delta':p['mean'][m],
       'ci_low':p['paired_ci'][m][0],'ci_high':p['paired_ci'][m][1]} for p in pairs for m in METRICS])
    lines=['# E7: independently audited validation learning curve','','All nine registered models completed 4,000 fresh updates. '
      'The 100-step benchmark is excluded. Saved probabilities were independently rescored from the 55 seen-validation '
      'objects and all nine checkpoints were strictly loaded and replayed with the unchanged B prediction CLI.','',
      '| Subset | Training objects | IoU mean | 95% object CI | Seed SD |','|---|---:|---:|---:|---:|']
    for r in curve: lines.append(f"| {r['subset']} | {r['train_objects']} | {r['iou_mean']:.6f} | [{r['iou_ci_low']:.6f}, {r['iou_ci_high']:.6f}] | {r['iou_seed_std']:.6f} |")
    lines+=['','CIs use 5,000 within-category paired/object bootstrap samples, averaging target scores within each object '
      'and then the three seeds before resampling. Categories have equal weight. No new threshold was selected during replay.','',
      f"Replay maximum absolute probability error: {max(r['max_absolute_probability_error'] for r in replays):.9g}; "
      f"frozen-threshold mask changes: {sum(r['frozen_threshold_mask_changes'] for r in replays)}.",'',
      *['- '+v for v in summary['limitations']],'',
      'Artifacts: `summary.json`, `curve.csv`, `per_run.csv`, `paired.csv`, `records.json`, and per-run replay outputs/logs. '
      'Original cloud paths remain provenance; local paths were supplied only through supported inference overrides.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'study_complete':True,'full_runs':9,'replayed_checkpoints':9,'output':str(out)},indent=2))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root',type=Path,required=True)
    p.add_argument('--plan',type=Path,default=ROOT/'outputs/c_e7_planning_20261126/e7_plan.json')
    p.add_argument('--objects',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--historical-comparison',type=Path)
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args(argv))


if __name__=='__main__': main()
