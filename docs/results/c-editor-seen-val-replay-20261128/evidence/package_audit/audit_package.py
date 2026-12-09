#!/usr/bin/env python3
"""Independent, read-only archive/weight-metadata audit; never runs a model.

Only package_audit/ outputs are written. Original inputs, predictions and source
are not modified. No production module is imported and no data NPY/NPZ is read.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone

import torch

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / 'outputs/c_editor_replay_20261128'
PACKAGE = ROOT / 'extracted/edit_runs'
OUT = ROOT / 'package_audit'
SOURCE = '1a6454542c22208984288db32b73d6579edff4f5'
ARCHIVE_SHA = '56144385588dfb979b93d6c47f517ced4f621b83641359fc7acc4e1debcabb38'
FREEZE_SHA = 'e66e32f2795c139fc0c5c03b7d720034226ca0192b0071ea7a7c8bd6e53ae382'
HELDOUT_SHA = 'fad4e6ce5232a58fda63024fb15e0bfbef593d6338bac9b9f3b558e0421e8b4c'
PCA_SHA = '4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def source_path(name):
    return 'src/srepair/' + name if name.startswith('model/') else 'src/srepair/edit/' + name


def code_bindings(bindings):
    out = {}
    for name, expected in bindings.items():
        path = source_path(name)
        blob = subprocess.check_output(['git', 'show', f'{SOURCE}:{path}'], cwd=REPO)
        actual = hashlib.sha256(blob).hexdigest()
        require(actual == expected, f'Git code hash mismatch: {path}')
        require(sha(REPO / path) == expected, f'Working source differs: {path}')
        out[path] = actual
    return out


def mean_dict(items):
    items = list(items)
    require(bool(items), 'Empty metric group')
    keys = set(items[0])
    require(all(set(x) == keys for x in items), 'Metric keys differ')
    return {k: statistics.fmean(x[k] for x in items) for k in sorted(keys)}


def aggregate(rows):
    # Explicit nesting: drags -> target -> repair seed -> edit seed -> object
    # -> category -> equal-weight category macro. Conditions are not subjects.
    grouped = {}
    categories = {}
    for row in rows:
        oid = row['object_id']
        require(categories.setdefault(oid, row['category']) == row['category'], 'Category changes')
        key = (oid, row['editing_seed'], row['repair_seed'], row['target_id'])
        grouped.setdefault(key, []).append(row['metrics'])
    targets = {k: mean_dict(v) for k, v in grouped.items()}
    repairs = {}
    for (o, e, r, _t), v in targets.items():
        repairs.setdefault((o, e, r), []).append(v)
    edits = {}
    for (o, e, _r), v in repairs.items():
        edits.setdefault((o, e), []).append(mean_dict(v))
    objects = {}
    for (o, _e), v in edits.items():
        objects.setdefault(o, []).append(mean_dict(v))
    objects = {o: mean_dict(v) for o, v in objects.items()}
    cats = {}
    for o, v in objects.items():
        cats.setdefault(categories[o], []).append(v)
    cats = {c: mean_dict(v) for c, v in cats.items()}
    return {'mean': mean_dict(cats.values()), 'categories': cats, 'objects': objects}


def compare_metrics(actual, expected, label):
    require(set(actual) == set(expected), f'{label}: metric keys differ')
    delta = max(abs(actual[k] - expected[k]) for k in actual)
    require(delta <= 1e-12, f'{label}: max difference {delta}')
    return delta


def main():
    require(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip() == SOURCE,
            'Audit checkout is not registered source commit')
    archive = ROOT / 'download/edit_runs_v1.tar.gz'
    require(sha(archive) == ARCHIVE_SHA, 'Archive digest differs')
    declared = load(ROOT / 'download/FILES_SHA256.json')
    actual_files = {p.relative_to(PACKAGE).as_posix(): p for p in PACKAGE.rglob('*') if p.is_file()}
    require(set(actual_files) == set(declared), 'Leaf manifest does not exactly cover package')
    require(len(actual_files) == 67, 'Unexpected leaf count')
    for name, expected in declared.items():
        require(not Path(name).is_absolute() and '..' not in Path(name).parts, f'Unsafe manifest key {name}')
        require(sha(actual_files[name]) == expected, f'Leaf digest differs: {name}')
    selection = load(PACKAGE / 'selection.json')
    require((PACKAGE / 'selection.json').read_bytes() == (ROOT / 'download/selection.json').read_bytes(),
            'Outer and inner selection differ')
    require(selection['freeze_sha256'] == FREEZE_SHA, 'Selection lambda freeze differs')

    soft_info = {}
    for split, count in [('train', 290), ('val', 55)]:
        meta = load(PACKAGE / f'soft_{split}_meta.json')
        require(meta['split'] == split and meta['schema'] == 'srepair_b_soft_arap_v1', 'Soft cache schema/split differs')
        require(len(meta['objects']) == count and len(set(meta['objects'])) == count, 'Soft cache object coverage differs')
        require(set(meta['objects']) == set(meta['files']), 'Soft cache files/object lists differ')
        require(meta['freeze_sha256'] == FREEZE_SHA and (meta['lambda_h'], meta['lambda_a']) == (100., 1.), 'Soft cache lambda binding differs')
        require(meta['data_seed'] == 0, 'Soft cache source-data seed differs')
        code_bindings(meta['code_sha256'])
        soft_info[split] = {'metadata_sha256': sha(PACKAGE / f'soft_{split}_meta.json'),
                            'objects': count, 'npz_body_count_declared': sum(map(len, meta['files'].values())),
                            'npz_bodies_in_package': 0, 'source_code_sha256': meta['code_sha256']}
    val_meta = load(PACKAGE / 'soft_val_meta.json')
    target_seeds = set()
    for oid, files in val_meta['files'].items():
        for name in files:
            match = re.fullmatch(r'seed([012])/target_(\d{4})\.npz', name)
            require(match is not None, f'Unexpected val cache relative path {name}')
            target_seeds.add((oid, int(match[1]), int(match[2])))
    require(len(target_seeds) == 1377, 'Val target/repair-seed coverage differs')
    require(not any(p.suffix in {'.npy', '.npz'} for p in actual_files.values()), 'Unexpected original array body in package')

    runs = {}
    checkpoint_records = []
    selected_states = {}
    regular_stage1 = []
    selected_rows = {'A': [], 'B': []}
    all_sources = None
    all_audit_bindings = None
    cp_states = {}
    for result_path in sorted(PACKAGE.glob('stage*/*/results.json')):
        run = result_path.parent
        rel = run.relative_to(PACKAGE).as_posix()
        cfg, result = load(run / 'config.json'), load(result_path)
        is_prefix_check = rel.endswith('_only10000')
        require(cfg['network'] in ('A', 'B') and cfg['lr'] in (.001, .0003), f'Bad grid: {rel}')
        require(cfg['seed'] in (0, 1, 2) and cfg['data_seed'] == 0, f'Bad seeds: {rel}')
        require(cfg['steps'] == (10000 if is_prefix_check else 20000), f'Bad steps: {rel}')
        require(cfg['batch_size'] == 4 and cfg['threads'] == 4, f'Bad batch/threads: {rel}')
        require(cfg['train_limit'] == cfg['val_limit'] == 0 and result['smoke'] is False, f'Smoke run: {rel}')
        require(cfg['evaluate'] is (not is_prefix_check), f'Unexpected evaluate flag: {rel}')
        require(set(cfg['repair_runs']) == {'0', '1', '2'}, f'Incomplete repair seeds: {rel}')
        require(result['train_objects'] == 290, f'Train object count differs: {rel}')
        audit = result['audit']
        require(audit['commit'] == SOURCE and audit['working_tree_dirty'] is False, f'Unbound source: {rel}')
        require(audit['test_or_heldout_read'] is False, f'Held-out read declared: {rel}')
        source_hashes = code_bindings(audit['code_sha256'])
        bindings = {k: audit[k] for k in ['crossfit_index_sha256', 'train_reference_files_sha256',
                    'val_reference_files_sha256', 'pca_sha256']}
        require(bindings['pca_sha256'] == PCA_SHA, f'Full-train PCA differs: {rel}')
        require(result['gates']['heldout_freeze_sha256'] == HELDOUT_SHA, f'Held-out list binding differs: {rel}')
        if cfg['network'] == 'B':
            gates = result['gates']
            require(gates['lambda_freeze_sha256'] == FREEZE_SHA and (gates['lambda_h'], gates['lambda_a']) == (100., 1.), f'B lambda binding differs: {rel}')
        require(result['plan']['data_seed'] == 0 and result['plan']['pairs'] == 39728, f'Input recipe differs: {rel}')
        require(result['plan']['source_probabilities'] == {'crossfit': .5, 'raw': .2, 'sim': .15, 'gt_perturbed': .15}, f'Input mixture differs: {rel}')
        require(sum(result['sampled_sources'].values()) == cfg['steps'] * cfg['batch_size'], f'Sampled source total differs: {rel}')
        if all_sources is None:
            all_sources, all_audit_bindings = source_hashes, bindings
            plan = result['plan']
        require(source_hashes == all_sources and bindings == all_audit_bindings and result['plan'] == plan,
                f'Cross-run source/input identity differs: {rel}')
        update_keys = {'10000'} if is_prefix_check else ({'10000', '20000'} if rel.startswith('stage1/') else {'20000'})
        require(set(result['updates']) == update_keys, f'Checkpoint update grid differs: {rel}')
        require(cfg['snapshots'] == ([10000] if rel.startswith('stage1/') and not is_prefix_check else []), f'Snapshot grid differs: {rel}')
        rows_info = {}
        for update, update_result in sorted(result['updates'].items()):
            cp_path = run / f'updates_{update}/checkpoint.pt'
            require(sha(cp_path) == update_result['checkpoint_sha256'], f'Checkpoint hash differs: {cp_path}')
            cp = torch.load(cp_path, map_location='cpu', weights_only=True)
            require(set(cp) == {'format_version', 'model', 'config', 'updates', 'gates', 'plan_sha256'}, f'Unexpected checkpoint keys: {cp_path}')
            require(cp['format_version'] == 1 and cp['config'] == cfg and cp['updates'] == int(update), f'Checkpoint configuration differs: {cp_path}')
            require(cp['gates'] == result['gates'] and cp['plan_sha256'] == plan['plan_sha256'], f'Checkpoint provenance differs: {cp_path}')
            require(all(isinstance(v, torch.Tensor) and torch.isfinite(v).all().item() for v in cp['model'].values()), f'Nonfinite/non-tensor weights: {cp_path}')
            numel = sum(v.numel() for v in cp['model'].values())
            require(numel == result['parameters'] == (179011 if cfg['network'] == 'A' else 179299), f'Parameter count differs: {cp_path}')
            record = {'network': cfg['network'], 'editing_seed': cfg['seed'], 'updates': int(update), 'lr': cfg['lr'],
                      'path': str(cp_path), 'relative_path': cp_path.relative_to(PACKAGE).as_posix(),
                      'sha256': sha(cp_path), 'parameters': numel, 'tensor_count': len(cp['model']),
                      'weights_only_load': True, 'finite_weights': True}
            checkpoint_records.append(record)
            cp_states[(rel, int(update))] = cp['model']
            if not is_prefix_check:
                rows_path = run / f'updates_{update}/val_rows.json'
                require(sha(rows_path) == update_result['val_rows_sha256'], f'Val row digest differs: {rows_path}')
                rows = load(rows_path)
                actual_keys = set()
                for row in rows:
                    key = (row['object_id'], row['repair_seed'], row['target_id'], row['drag_index'])
                    require(key not in actual_keys, f'Duplicate val condition: {rows_path}')
                    actual_keys.add(key)
                    require(row['editing_seed'] == cfg['seed'], f'Editing seed differs: {rows_path}')
                    require(all(isinstance(x, (int, float)) and math.isfinite(x) for x in row['metrics'].values()), f'Nonfinite val metric: {rows_path}')
                expected_keys = {(o, s, t, d) for o, s, t in target_seeds for d in range(16)}
                require(actual_keys == expected_keys and len(rows) == 22032, f'Val coverage differs: {rows_path}')
                independent = aggregate(rows)
                delta = compare_metrics(independent['mean'], update_result['val']['aggregate']['mean'], str(rows_path))
                for oid, m in independent['objects'].items():
                    compare_metrics(m, update_result['val']['aggregate']['objects'][oid]['metrics'], f'{rows_path}:{oid}')
                rows_info[update] = {'row_count': len(rows), 'object_count': len(independent['objects']),
                    'target_count': len(target_seeds) // 3, 'repair_seeds': [0, 1, 2], 'drag_count': 16,
                    'category_count': len(independent['categories']), 'independent_metric_max_abs_difference': delta,
                    'balanced_error': independent['mean']['balanced_error']}
                if cfg['lr'] == .0003 and int(update) == 20000:
                    selected_states[(cfg['network'], cfg['seed'])] = record
                    selected_rows[cfg['network']].extend(rows)
                if rel.startswith('stage1/'):
                    regular_stage1.append({'network': cfg['network'], 'lr': cfg['lr'], 'updates': int(update),
                                           'balanced_error': independent['mean']['balanced_error']})
        runs[rel] = {'network': cfg['network'], 'seed': cfg['seed'], 'lr': cfg['lr'], 'steps': cfg['steps'],
            'evaluate': cfg['evaluate'], 'sampled_sources': result['sampled_sources'], 'gates': result['gates'],
            'config_sha256': sha(run / 'config.json'), 'results_sha256': sha(result_path), 'validation': rows_info}
    require(len(runs) == 9 and len(checkpoint_records) == 13, 'Run/checkpoint count differs')
    require(len(regular_stage1) == 8, 'Seed-0 grid is incomplete')
    for item in selection['stage1']:
        matching = [x for x in regular_stage1 if all(x[k] == item[k] for k in ('network', 'lr', 'updates'))]
        require(len(matching) == 1 and abs(matching[0]['balanced_error'] - item['balanced_error']) < 1e-12, 'Selection score differs')
    for network in ('A', 'B'):
        candidates = [x for x in regular_stage1 if x['network'] == network]
        minimum = min(x['balanced_error'] for x in candidates)
        ties = [x for x in candidates if x['balanced_error'] <= minimum + 1e-4]
        winner = min(ties, key=lambda x: (x['updates'], -x['lr']))
        require(winner == selection['selected'][network], 'Selection tie rule does not reproduce')
        require(selection['beats_comparator4'][network] == (winner['balanced_error'] < selection['comparator4_balanced_error']), 'Stop-rule flag differs')
    should_continue = any(selection['beats_comparator4'].values())
    require(selection['decision'] == ('continue' if should_continue else 'stop') and selection['primary_network'] == 'B', 'Continuation/primary network differs')
    require(set(selected_states) == {(n, s) for n in ('A', 'B') for s in (0, 1, 2)}, 'Six selected states are incomplete')
    prefix = cp_states[('stage1/A_lr1e-3_seed0', 10000)]
    standalone = cp_states[('stage1/A_lr1e-3_seed0_only10000', 10000)]
    require(set(prefix) == set(standalone) and all(torch.equal(prefix[k], standalone[k]) for k in prefix), 'Independent 10k snapshot weights differ')
    require(selection['snapshot_equivalence_bitwise'] is True, 'Snapshot selection metadata differs')
    summary = load(PACKAGE / 'seen_val_summary.json')
    summary_checks = {}
    for network, rows in selected_rows.items():
        independent = aggregate(rows)
        delta = compare_metrics(independent['mean'], summary[network]['mean'], f'Three-seed {network}')
        for category, metrics in independent['categories'].items():
            compare_metrics(metrics, summary[network]['categories'][category]['metrics'], f'Three-seed {network}:{category}')
        summary_checks[network] = {'mean': independent['mean'], 'rows': len(rows), 'max_abs_difference': delta}
    require(summary['comparator4_balanced_error'] == selection['comparator4_balanced_error'], 'Comparator score inconsistent')

    selected = [selected_states[(n, s)] for n in ('A', 'B') for s in (0, 1, 2)]
    receipt = {
        'schema': 'srepair_c_edit_network_package_audit_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'PACKAGE_INTEGRITY_PASS_REPLAY_NOT_PERFORMED', 'auditor_script_sha256': sha(Path(__file__)),
        'source_commit': SOURCE, 'archive_sha256': ARCHIVE_SHA, 'files_manifest_sha256': sha(ROOT / 'download/FILES_SHA256.json'),
        'leaf_files': len(actual_files), 'all_leaf_hashes_match': True, 'source_code_sha256': all_sources,
        'all_audited_source_files_match_git_and_worktree': True, 'runs': runs, 'checkpoints': checkpoint_records,
        'selected_checkpoints': selected, 'selected_state_count': len(selected), 'checkpoint_state_count': len(checkpoint_records),
        'torch_version_used_for_weights_only_load': str(torch.__version__), 'model_forward_performed': False,
        'original_data_arrays_read': False, 'new_heldout_arrays_read': False, 'training_performed': False,
        'snapshot_prefix_standalone_weights_bitwise_equal': True, 'input_audit_hashes': all_audit_bindings,
        'source_plan': plan, 'soft_cache_metadata': soft_info, 'lambda_freeze_sha256': FREEZE_SHA,
        'heldout_freeze_sha256_declared': HELDOUT_SHA, 'selection_rule_independently_reproduced': True,
        'selected_seen_val_summary_independently_reaggregated': summary_checks,
        'limitations': [
            'This is package and weight-metadata validation, not checkpoint inference replay.',
            'Original AWS raw and control-clamped per-point prediction arrays are absent; val_rows.json contains metrics only. Coordinate-level maximum/RMS/bitwise comparison is unavailable from this archive.',
            'Soft-ARAP NPZ cache bodies are absent. Only their per-file hashes are provided. Network B replay requires the original soft_val bodies or an explicitly audited reconstruction.',
            'The original manifest, full-train PCA and feature scale, B02 repair outputs/checkpoint metadata, seen-val geometry/features/visibility and teacher reference NPZ bodies are outside this package.',
            'OOF index/training input bodies and frozen heldout-list/deduplication bodies are outside this package. Recorded hashes are consistent but cannot independently establish their contents here.',
            'No manifest SHA is explicitly stored by b_train results audit; configurations retain its AWS path. Independent input-bundle provenance is required to bind the actual manifest bytes.',
            'Timing in b_train evaluation measures network forward only and excludes comparator-4 solving; it does not verify end-to-end network B latency.',
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'selected_checkpoints.json').write_text(json.dumps({'source_commit': SOURCE, 'selected_checkpoints': selected}, indent=2) + '\n')
    (OUT / 'package_audit.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'status': receipt['status'], 'leaf_files': len(actual_files), 'checkpoint_states': len(checkpoint_records),
                      'selected_states': len(selected), 'receipt': str(OUT / 'package_audit.json'),
                      'receipt_sha256': sha(OUT / 'package_audit.json')}, indent=2))


if __name__ == '__main__':
    main()
