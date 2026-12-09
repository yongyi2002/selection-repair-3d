"""Independent post-run integrity audit; reads hashes/JSON, never NumPy values.

This file deliberately imports no production controller, comparator, metric,
NumPy, SciPy or model. Run only after the registered FREEZE.json exists.
Saved JSON arithmetic is checked without a solver or another selection run.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / 'outputs/c_lambda_selection_20261127'
PLAN_DIGEST = '230ab9e9f7d15aa391b26a026533faeb830254a802c19785a59bef3ce02d7caf'
IMPLEMENTATION = 'e7f2bbe6ef2991765a9066c547e6e921e60968a2'
CONFIRMED = 'e8d0b5ad0a122e045c5662857e255edbc63544a2'
CONFIRMED_SHA = '8f8844c45b8fbcca3c96f9ffcaf64dc2bae3322b302ca23f23fb6e659da8b02d'
MANIFEST_SHA = '70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b'
PCA_SHA = '4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913'
SOLVER_SHA = 'a6aff08819df3d729abbc6cc2cff64c61ee489d42d371469809b5745a75b701a'
SCALE = 10.693102285014964
THRESHOLDS = {0: .4, 1: .3, 2: .2}
CHECKPOINTS = {
    0: '96531e6b7230dbae0eed40758ac98863f5fc0458e879e2a6ce995072cc50f287',
    1: 'ad0dde2fe1381056ad6ff53ef76b7e5746fb02fa302ae65d1c58482c784c3d18',
    2: 'b93eaecc9f04bda0b5e6eb08db5b65af48439599c08f644f1f6dd958fa54ac2d',
}
GRID = [(h, a) for h in (1, 10, 100) for a in (1, 10, 100)]
DIRECTIONS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
              [0, 0, 1], [0, 0, -1], [2**-.5, 0, 2**-.5], [-2**-.5, 0, -2**-.5]]
SOURCE_NAMES = {'c_select_lambda.py', 'c_comparators.py', 'c_metrics.py', '_frozen_drag_solver.py'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def git_blob(commit, path):
    return subprocess.check_output(['git', '-C', str(ROOT), 'show', f'{commit}:{path}'],
                                   stderr=subprocess.PIPE)


def finite_number(value, name, *, nonnegative=False):
    require(type(value) in (int, float) and math.isfinite(value), f'{name} is not finite numeric')
    require(not nonnegative or value >= 0, f'{name} is negative')
    return float(value)


MAX_ERROR = 0.
ARITHMETIC_CHECKS = 0


def equal_number(actual, expected, name):
    global MAX_ERROR, ARITHMETIC_CHECKS
    a = finite_number(actual, name)
    b = finite_number(expected, name + ' reference')
    MAX_ERROR = max(MAX_ERROR, abs(a - b))
    ARITHMETIC_CHECKS += 1
    require(math.isclose(a, b, rel_tol=2e-12, abs_tol=2e-14), f'Saved arithmetic differs: {name}: {a} vs {b}')


def safe_path(root, relative):
    p = Path(relative)
    require(not p.is_absolute() and '..' not in p.parts, 'Unsafe producer-relative path')
    return (Path(root) / p).resolve()


def literal_assignment(blob, name):
    for node in ast.parse(blob.decode()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('Missing constant in bound source: ' + name)


def audit(run_root, launch_path):
    started = time.perf_counter()
    run_root, launch_path = Path(run_root).resolve(), Path(launch_path).resolve()
    freeze_path, plan_path = run_root / 'FREEZE.json', run_root / 'PLAN.json'
    # Admission is a completed producer result, never a running/partial folder.
    require(freeze_path.is_file(), 'Selection has not completed; do not audit or resume the run here')
    require(not (run_root / '.selection.lock').exists(), 'Selection still holds its active lock')
    require(not list((run_root / 'objects').glob('*.tmp')), 'Uncommitted object output remains')
    plan, launch, freeze = load(plan_path), load(launch_path), load(freeze_path)
    require(plan['schema'] == 'srepair_c_lambda_selection_plan_v1' and plan['scope'] == 'seen-val-only', 'Wrong plan scope')
    core = {k: v for k, v in plan.items() if k != 'plan_sha256'}
    require(json_digest(core) == plan['plan_sha256'] == PLAN_DIGEST == launch['plan_sha256'], 'Plan identity differs from launch')
    require(digest(plan_path) == launch['plan_file_sha256'] == freeze['plan_file_sha256'], 'Plan bytes changed')
    require(launch['schema'] == 'srepair_c_lambda_launch_v1' and launch['implementation_commit'] == IMPLEMENTATION,
            'Unknown launch/source commit')
    require(plan['confirmed_commit'] == freeze['confirmed_commit'] == CONFIRMED, 'Wrong protocol confirmation')
    require(freeze['schema'] == 'srepair_c_soft_arap_lambda_freeze_v1' and freeze['complete'] is True
            and freeze['plan_sha256'] == PLAN_DIGEST, 'Incomplete or unrelated freeze')
    require(plan['grid'] == [list(p) for p in GRID] and plan['iterations'] == 20
            and plan['repair_seeds'] == [0, 1, 2] and plan['drag_indices'] == list(range(16))
            and plan['tie_tolerance'] == 1e-4, 'Registered settings changed')
    require(launch['objects'] == 55 and launch['valid_targets'] == 459
            and launch['grid_candidates'] == 9 and launch['repair_input_seeds'] == [0, 1, 2]
            and launch['candidate_solves'] == 198288, 'Launch inventory differs')
    require(plan['runtime'] == {'workers': 8, 'threads_per_worker': 1, 'device': 'cpu'}, 'Runtime admission differs')
    require(launch['workers'] == 8 and launch['threads_per_worker'] == 1 and launch['device'] == 'cpu'
            and launch['AWS_resources_used'] is False and launch['model_training'] is False
            and launch['model_inference'] is False and launch['original_test_or_new_heldout_access'] is False,
            'Unexpected execution scope')
    require(plan['new_model_inference'] is False and plan['new_reference_generation'] is False
            and freeze['new_model_inference'] is False and freeze['model_training'] is False
            and freeze['bootstrap_performed'] is False and freeze['old_test_or_new_holdout_access'] is False,
            'Freeze claims an unauthorized execution type')

    source_bindings = plan['source_bindings']
    require({Path(p).name for p in source_bindings} == SOURCE_NAMES and len(source_bindings) == 4,
            'Scientific source inventory changed')
    source_records = []
    for name, expected in source_bindings.items():
        p = Path(name).resolve()
        require(p.parent == ROOT / 'src/srepair/edit' and p.is_file(), 'Source path outside the implementation package')
        relative = str(p.relative_to(ROOT))
        committed = git_blob(IMPLEMENTATION, relative)
        require(hashlib.sha256(committed).hexdigest() == expected == digest(p), 'Scientific source bytes drifted: ' + name)
        source_records.append({'path': relative, 'sha256': expected})
    comp_blob = git_blob(IMPLEMENTATION, 'src/srepair/edit/c_comparators.py')
    require(literal_assignment(comp_blob, 'ITERATIONS') == 20, 'Comparator iteration budget differs')
    energy = literal_assignment(comp_blob, 'ENERGY_CONVENTION')
    require(source_bindings[str(ROOT / 'src/srepair/edit/_frozen_drag_solver.py')] == SOLVER_SHA, 'Numerical solver changed')
    protected = subprocess.check_output(['git', '-C', str(ROOT), 'diff', '--name-only',
        'freeze-2026-11-28', IMPLEMENTATION, '--', 'src/srepair/model', 'src/srepair/eval',
        'src/srepair/baselines', 'configs/final_test'], text=True).splitlines()
    require(not protected, 'Original frozen scientific sources were changed')

    # Classify exact permitted bytes from independent metadata, not a directory scan
    # of original arrays. All actual NPY/NPZ accesses below are hashes only.
    bindings = plan['file_bindings']
    expected = {}

    def admit(path, expected_sha=None):
        p = Path(path).resolve()
        require(p.is_file() and not Path(path).is_symlink(), 'Missing or symlinked admitted file: ' + str(path))
        value = digest(p)
        require(expected_sha is None or value == expected_sha, 'Artifact hash mismatch: ' + str(path))
        require(str(p) in bindings and bindings[str(p)] == value, 'Artifact not bound by original plan: ' + str(path))
        previous = expected.setdefault(str(p), value)
        require(previous == value, 'Conflicting file identity')
        return p

    manifest_path = admit(plan['manifest'], MANIFEST_SHA)
    require(plan['manifest_sha256'] == MANIFEST_SHA, 'Manifest declaration drifted')
    manifest = load(manifest_path)
    rows = manifest if isinstance(manifest, list) else manifest['objects']
    val_rows = {r['object_id']: r for r in rows if r['split'] == 'val'}
    require(len(val_rows) == 55 and all(r.get('seen') is True for r in val_rows.values()), 'Not exact original seen-val')
    objects = {r['object_id']: r for r in plan['objects']}
    require(len(objects) == len(plan['objects']) == 55 and set(objects) == set(val_rows), 'Plan population mismatch')
    for oid, obj in objects.items():
        require(obj['category'] == val_rows[oid]['category'], 'Category assignment differs')
    categories = {r['category'] for r in val_rows.values()}
    require(len(categories) == 6 and 'Bed' not in categories and 'Guitar' not in categories, 'Non-seen category entered selection')

    acceptance = load(admit(plan['reference_acceptance']))
    require(acceptance['schema'] == 'srepair_c_seen_val_reference_acceptance_v1'
            and acceptance['complete'] is True and acceptance['scope'] == 'seen-val'
            and set(acceptance['object_ids']) == set(objects)
            and acceptance['confirmed_commit'] == CONFIRMED, 'Wrong C reference admission')
    reference_root = Path(plan['reference_root']).resolve()
    registration = load(admit(reference_root / 'registration.json', acceptance['registration_sha256']))
    output_manifest = load(admit(reference_root / 'FILES_SHA256.json', acceptance['files_sha256']))
    approval = load(admit(reference_root / 'approval.json'))
    require(registration['split'] == approval['split'] == 'val' and registration['approval'] == approval
            and approval['confirmed_commit'] == CONFIRMED
            and approval['confirmed_decisions_sha256'] == CONFIRMED_SHA, 'Reference scope/approval mismatch')
    confirmed_path = admit(reference_root / 'confirmed_decisions.md', CONFIRMED_SHA)
    require(confirmed_path.read_bytes() == git_blob(CONFIRMED, 'docs/decisions.md'), 'Confirmed decision snapshot drifted')
    require(registration['manifest_sha256'] == MANIFEST_SHA and set(registration['inputs']) == set(objects)
            and registration['directions'] == DIRECTIONS and registration['fractions'] == [.05, .15]
            and registration['source']['frozen_solver.py'] == SOLVER_SHA, 'Reference registration changed')
    require(len(output_manifest) == 514, 'Reference output coverage changed')
    for relative, value in output_manifest.items():
        parts = Path(relative).parts
        require(len(parts) == 3 and parts[0] == 'objects' and parts[1] in objects, 'Reference output outside seen-val')
        admit(safe_path(reference_root, relative), value)

    original_root = Path(plan['objects_root']).resolve()
    registry = load(admit(plan['registry_path']))
    reg_runs = [r for r in registry if r['arm'] == 'B02']
    require(len(reg_runs) == 3 and {r['seed'] for r in reg_runs} == {0, 1, 2}, 'B02 inventory differs')
    configs = {}
    for row in reg_runs:
        seed = row['seed']
        require(row['protocol'] == 'click' and row['checkpoint_sha256'] == CHECKPOINTS[seed]
                and row['pca_sha256'] == PCA_SHA and row['dino_feature_scale'] == SCALE
                and row['updates_trained'] == 8000 and row['output_threshold'] == THRESHOLDS[seed], 'B02 frozen identity changed')
        folder = Path(plan['run_paths'][str(seed)]).resolve()
        admit(folder / 'checkpoint.pt', CHECKPOINTS[seed])
        admit(folder / 'pca.npz', PCA_SHA)
        for name in ('config.json', 'audit.json', 'results.json', 'pca.json'):
            admit(folder / name)
        cfg = load(admit(folder / 'val/identity/config.json'))
        audit_run, result = load(folder / 'audit.json'), load(folder / 'results.json')
        recipe = {'protocol': 'click', 'source': 'real', 'representation': 'raw',
                  'dino': 'pca64', 'backbone': 'pointnet2', 'head': 'direct', 'seed': seed, 'steps': 8000}
        require(all(load(folder / 'config.json').get(k) == v and cfg['config'].get(k) == v for k, v in recipe.items()),
                'B02 recipe changed')
        require(cfg['split'] == 'val' and cfg['transform'] == 'identity' and cfg['protocol'] == 'click'
                and cfg['dtype'] == 'float32' and cfg['point_order'] == 'points.npy'
                and cfg['row_order'] == 'meta.json/instance_targets' and set(cfg['objects']) == set(objects)
                and cfg['checkpoint_sha256'] == CHECKPOINTS[seed]
                and cfg['output_threshold'] == result['output_threshold'] == THRESHOLDS[seed], 'Prediction metadata changed')
        require(audit_run['test_arrays_read'] is False and set(audit_run['val_ids']) == set(objects)
                and audit_run['manifest_sha256'] == MANIFEST_SHA and audit_run['pca']['pca_sha256'] == PCA_SHA
                and audit_run['pca']['feature_scale'] == SCALE, 'Repair audit changed')
        for relative, value in audit_run['val_files_sha256'].items():
            if relative == '../status.json':
                admit(original_root.parent / 'status.json', value)
            else:
                parts = Path(relative).parts
                require(len(parts) == 2 and parts[0] in objects, 'Non-val repair input binding')
                admit(safe_path(original_root, relative), value)
        configs[seed] = (folder, cfg)

    audits, invalid = {}, []
    for oid, obj in objects.items():
        for name, value in registration['inputs'][oid].items():
            require(Path(name).name == name, 'Invalid reference input path')
            admit(original_root / oid / name, value)
        meta = load(admit(original_root / oid / 'meta.json'))
        require(meta['split'] == 'val' and meta['seen'] is True and meta['category'] == obj['category'], 'Original metadata no longer seen-val')
        path = admit(reference_root / 'objects' / oid / 'audit.json')
        require(str(path) == obj['reference_audit_path'], 'Audit path changed')
        target_audit = load(path)
        require(target_audit['split'] == 'val' and target_audit['object_id'] == oid
                and target_audit['inputs'] == registration['inputs'][oid], 'Reference target audit changed')
        ts = target_audit['targets']
        require(len(ts) == obj['target_count'] == len(meta['instance_targets'])
                and [r['target_index'] for r in ts] == list(range(len(ts))), 'Target coverage/order mismatch')
        require([t['target_index'] for t in ts if t['valid']] == obj['valid_targets'], 'Shared valid population changed')
        for t in ts:
            ti = t['target_index']
            require(t['instance_id'] == meta['instance_targets'][ti]['instance_id'], 'Reference target semantic identity differs')
            label = reference_root / 'objects' / oid / f'target_{ti:04d}.npz'
            if t['valid']:
                require(not t['reasons'] and label.is_file(), 'Valid target missing reference')
            else:
                require(t['reasons'] and not label.exists(), 'Invalid target acquired a label')
                invalid.append({'object_id': oid, 'target_index': ti, 'reasons': t['reasons']})
        for seed, (folder, cfg) in configs.items():
            identity = cfg['objects'][oid]
            require(identity['category'] == obj['category'] and identity['seen'] is True
                    and identity['targets'] == meta['instance_targets'] and identity['shape'] == [len(ts), 2048],
                    'Prediction point/target identity mismatch')
            p = admit(folder / 'val/identity' / (oid + '.npy'), identity['sha256'])
            require(str(p) == obj['probabilities'][str(seed)], 'Probability input path changed')
        audits[oid] = target_audit
    require(expected == bindings, 'Plan contains missing or unclassified extra input bindings')
    require(sum(len(o['valid_targets']) for o in objects.values()) == 459
            and sum(o['target_count'] for o in objects.values()) == 460, 'Common target counts changed')
    require(invalid == [{'object_id': '6d4d127633d94e859098846360223e6d', 'target_index': 4,
                         'reasons': ['unconstrained_component']}], 'Unexpected invalid population')

    # Validate completed object JSON, not a second forward pass or reference solve.
    finished = {r['object_id']: r for r in freeze['objects']}
    require(len(finished) == len(freeze['objects']) == 55 and set(finished) == set(objects), 'Incomplete freeze object set')
    object_paths = {p.name for p in (run_root / 'objects').glob('*.json')}
    require(object_paths == {oid + '.json' for oid in objects}, 'Unexpected/missing completed object file')
    category_scores = {pair: defaultdict(list) for pair in GRID}
    object_receipts = []
    total_rows = total_factors = 0
    for oid in sorted(objects):
        obj, saved = objects[oid], finished[oid]
        path = run_root / 'objects' / (oid + '.json')
        require(str(path) == saved['path'] and digest(path) == saved['sha256'], 'Completed object SHA/path changed')
        result = load(path)
        require(result['complete'] is True and result['plan_sha256'] == PLAN_DIGEST
                and result['object_id'] == oid and result['category'] == obj['category']
                and result['valid_targets'] == obj['valid_targets']
                and result['invalid_target_count'] == obj['target_count'] - len(obj['valid_targets'])
                and result['model_inference'] is False and result['reference_generation'] is False, 'Object result scope differs')
        total_rows += len(result['rows'])
        require(saved['rows'] == len(result['rows']), 'Object row count differs from freeze')
        covered, scores, metric_count_identity = set(), defaultdict(list), {}
        for row in result['rows']:
            require(row['object_id'] == oid and row['category'] == obj['category'], 'Cross-object result row')
            for key in ('target_id', 'repair_seed', 'drag_index', 'lambda_h', 'lambda_a'):
                require(type(row[key]) is int, 'Condition key changed type')
            pair = (row['lambda_h'], row['lambda_a'])
            key = (row['target_id'], row['repair_seed'], row['drag_index'], *pair)
            require(key not in covered and pair in GRID, 'Duplicate/unregistered grid row')
            covered.add(key)
            m, diag = row['metrics'], row['solver_diagnostics']
            for name, value in m.items():
                finite_number(value, name, nonnegative=(name != 'completion'))
            equal_number(m['balanced_error'], .5 * (m['target_error'] + m['background_error']), 'balanced RMS arithmetic')
            equal_number(m['completion_deviation'], abs(m['completion'] - 1), 'completion guard arithmetic')
            require(diag['method'] == 'soft_arap' and diag['iterations_requested'] == diag['iterations_performed'] == 20
                    and (diag['lambda_h'], diag['lambda_a']) == pair and diag['energy_convention'] == energy
                    and diag['initialization'] == 'original points with hard controls translated'
                    and diag['factorization_reused'] is (row['drag_index'] > 0), 'Wrong solver/iteration/cache convention')
            controls = len(audits[oid]['targets'][row['target_id']]['distinct_controls'])
            require(diag['control_count'] == controls and m['control_error'] == m['control_error_max'] == 0,
                    'Hard control diagnostics differ')
            counts = row['metric_counts']
            require(counts['points'] == 2048 and counts['control_points'] == controls
                    and counts['target_points'] > 0 and counts['background_points'] > 0
                    and counts['target_points'] + counts['background_points'] == 2048, 'Metric population differs')
            previous = metric_count_identity.setdefault(row['target_id'], counts)
            require(previous == counts, 'A target metric population changed across candidates')
            finite_number(row['solve_seconds'], 'solve_seconds', nonnegative=True)
            scores[pair].append(m['balanced_error'])
        expected_conditions = {(t, s, d, h, a) for t in obj['valid_targets'] for s in (0, 1, 2)
                               for d in range(16) for h, a in GRID}
        require(covered == expected_conditions, 'Incomplete or extra baseline candidate condition coverage')
        factor_keys = []
        for f in result['factor_preparation']:
            factor_keys.append((f['target_id'], f['repair_seed'], f['lambda_h'], f['lambda_a']))
            finite_number(f['prepare_seconds'], 'prepare_seconds', nonnegative=True)
        expected_factors = {(t, s, h, a) for t in obj['valid_targets'] for s in (0, 1, 2) for h, a in GRID}
        require(len(factor_keys) == len(set(factor_keys)) and set(factor_keys) == expected_factors, 'Factor preparation coverage differs')
        total_factors += len(factor_keys)
        for pair in GRID:
            key = f'{pair[0]},{pair[1]}'
            require(key in result['object_primary'] and saved['object_primary'][key] == result['object_primary'][key],
                    'Saved object means differ between JSON and freeze')
            if obj['valid_targets']:
                # Full target/seed/drag crossing has equal cardinality, so this
                # direct arithmetic mean independently equals the hierarchy.
                value = math.fsum(scores[pair]) / len(scores[pair])
                equal_number(result['object_primary'][key], value, 'object mean ' + oid + '/' + key)
                category_scores[pair][obj['category']].append(value)
            else:
                require(result['object_primary'][key] is None, 'Invalid-only object became a zero-error observation')
        object_receipts.append({'object_id': oid, 'sha256': saved['sha256'], 'rows': len(result['rows'])})
    require(total_rows == freeze['observations'] == 198288 and total_factors == 12393, 'Final count mismatch')
    require(freeze['valid_targets'] == 459 and freeze['excluded_targets'] == 1, 'Freeze target counts differ')
    global_scores = {}
    frozen_grid = {(r['lambda_h'], r['lambda_a']): r for r in freeze['grid']}
    require(len(frozen_grid) == len(freeze['grid']) == 9 and set(frozen_grid) == set(GRID), 'Freeze grid changed')
    for pair in GRID:
        grouped = category_scores[pair]
        require(set(grouped) == categories and all(grouped.values()), 'Missing category in candidate statistics')
        cat_means = {c: math.fsum(values) / len(values) for c, values in grouped.items()}
        mean = math.fsum(cat_means.values()) / len(cat_means)
        saved = frozen_grid[pair]
        require(set(saved['categories']) == categories
                and saved['valid_objects_by_category'] == {c: len(v) for c, v in grouped.items()}, 'Category population changed')
        for c, value in cat_means.items():
            equal_number(saved['categories'][c], value, 'category mean')
        equal_number(saved['balanced_error'], mean, 'global equal-category mean')
        global_scores[pair] = mean
    # Once their arithmetic is independently verified, apply the exact declared
    # floating-point tie test to the stored grid values used by the producer.
    # This does not invent a different choice at a 1e-4 rounding boundary.
    recorded_scores = {pair: frozen_grid[pair]['balanced_error'] for pair in GRID}
    minimum = min(recorded_scores.values())
    tied = sorted(pair for pair, value in recorded_scores.items() if value <= minimum + 1e-4)
    selected = freeze['selected']
    require((selected['lambda_h'], selected['lambda_a']) == tied[0]
            and selected['tied_pairs'] == [list(p) for p in tied]
            and selected['tie_tolerance'] == 1e-4, 'Selected global pair/tie rule differs')
    equal_number(selected['minimum_grid_score'], minimum, 'minimum score')
    equal_number(selected['score'], recorded_scores[tied[0]], 'selected score')
    return {
        'schema': 'srepair_c_lambda_independent_source_integrity_v1', 'complete': True,
        'created_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.perf_counter() - started,
        'implementation_commit': IMPLEMENTATION, 'plan_sha256': PLAN_DIGEST,
        'plan_file_sha256': digest(plan_path), 'launch_file_sha256': digest(launch_path),
        'freeze_file_sha256': digest(freeze_path), 'confirmed_commit': CONFIRMED,
        'source_bindings_verified': source_records, 'input_byte_bindings_verified': len(bindings),
        'original_protected_source_paths_changed': protected,
        'objects': 55, 'categories': sorted(categories), 'valid_targets': 459, 'invalid_targets': invalid,
        'repair_input_seeds': [0, 1, 2], 'editing_network_seeds_evaluated': [],
        'candidate_pairs': 9, 'candidate_solve_records': total_rows, 'factor_preparation_records': total_factors,
        'audited_method': 'Soft-ARAP primary comparator only, not new learned editors or the other three baseline evaluations.',
        'all_55_output_file_hashes': object_receipts,
        'saved_arithmetic_checks': ARITHMETIC_CHECKS, 'maximum_absolute_saved_arithmetic_error': MAX_ERROR,
        'selected_pair_matches_registered_global_tie_rule': True,
        'selected_pair': [selected['lambda_h'], selected['lambda_a']],
        'new_solver_or_model_execution': False, 'new_reference_generation': False,
        'original_npy_or_npz_values_loaded': False, 'numpy_or_production_controller_imported': False,
        'new_bootstrap': False, 'original_test_or_new_holdout_access': False,
        'auditor_sha256': digest(Path(__file__)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT / 'run')
    parser.add_argument('--launch', type=Path, default=DEFAULT / 'LAUNCH.json')
    parser.add_argument('--output', type=Path, default=DEFAULT / 'independent/source_integrity_receipt.json')
    args = parser.parse_args()
    require(not args.output.exists(), 'Do not overwrite an existing independent audit receipt')
    result = audit(args.run, args.launch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + '.tmp')
    with temporary.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    temporary.replace(args.output)
    print(json.dumps({'complete': True, 'output': str(args.output), 'objects': result['objects'],
                      'selected_pair': result['selected_pair']}))


if __name__ == '__main__':
    main()
