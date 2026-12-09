"""Metadata-only stage-6 planning. Never imports NumPy, models, solvers, or data readers.

This validates a draft or reports unresolved registration fields. It never
executes the printed command and cannot grant team authorization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys

CHECKPOINTS = {
    ('A', 0): '3d100e909ecc72d2b68d26e535c92e0dbc622fa34a42e019773ed29366c79e90',
    ('A', 1): '3df9d42c8b139347e1e421b3d85734ab7e08b173a0e0866fec3d086e571203e4',
    ('A', 2): 'ee2fc074428351efc795a12a5b223c74fbd08590dbb121ced3bf4a27417405e1',
    ('B', 0): '02b89b0de77398bc7665213ecb5918f4ae49f7e74367a4c51b26af427797e5f8',
    ('B', 1): '46e3412ff329dc0615a148ce6ad445857192272443b4457508303b301f075a02',
    ('B', 2): '353db6eb45e36a56d0d69690585f1f06a160aac1ec6411a83af63c80e0c7bdf7',
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def validate_invariants(p):
    need(p['schema'] == 'c_stage6_second_layer_draft_v1', 'Unknown plan schema')
    need(p['original_test_access'] is False and p['training_or_tuning'] is False,
         'Original-test access/training/tuning is outside this plan')
    need(p['second_layer']['rev5_included'] is False, 'Rev5 STOP excludes it')
    cps = p['rev4_checkpoints']
    need(len(cps) == 6 and len({(c['network'], c['editing_seed']) for c in cps}) == 6,
         'Exactly six distinct rev4 checkpoints are required')
    need({(c['network'], c['editing_seed']): c['sha256'] for c in cps} == CHECKPOINTS,
         'Checkpoint identities differ from accepted rev4 states')
    need(all(c['updates'] == 20000 and c['lr'] == .0003 for c in cps), 'Changed selected setting')
    need([(m['id'], m['rows_per_valid_target']) for m in p['methods']] ==
         [('C1', 48), ('C2', 16), ('C3', 48), ('C4', 48), ('A', 144), ('B', 144)],
         'Changed methods, crossing, or deterministic-baseline treatment')
    f = p['fixed_operations']
    need(f['lambda_h'] == 100 and f['lambda_a'] == 1 and f['iterations'] == 20 and
         f['graph_neighbors'] == 8 and f['anchor_radius_height_ratio'] == .15 and
         f['drags_per_target'] == 16 and f['repaired_hard_thresholds'] == {'0': .4, '1': .3, '2': .2}
         and f['hard_mask_comparison'] == '>=', 'Changed frozen operation')
    need(p['methods'][1]['raw_threshold'] == .1, 'Changed raw-click threshold')
    need(p['first_layer']['expected_objects'] == 60 and p['first_layer']['repair_seeds'] == [0, 1, 2]
         and p['first_layer']['unthresholded'] is True, 'Wrong first-layer coverage/format')
    need(p['frozen_inputs']['pca']['sha256'] ==
         '4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913'
         and p['frozen_inputs']['pca']['feature_scale'] == 10.693102285014964,
         'Changed full-train PCA/scale')
    s = p['statistics']; b = s['bootstrap']
    need(s['primary_comparison'] == 'B-C4' and s['secondary_comparison'] == 'A-C4'
         and s['primary_metric'] == 'balanced_error' and s['guards'] ==
         ['target_error', 'far_background_displacement', 'completion_deviation', 'local_distortion'],
         'Changed outcome/roles/guards')
    need(b['draws'] == 5000 and b['seed'] == 0 and b['generator'] == 'PCG64' and
         b['unit'] == 'objects_within_category' and b['confidence'] == .95 and
         b['shared_indices_across_methods_and_metrics'] is True and b['multiplicity_adjustment'] is False,
         'Changed fixed bootstrap')
    need(p['coordinates']['do_not_forward_again_to_export_coordinates'] is True and
         p['C4_cache']['no_silent_recompute_during_final_batch'] is True, 'Changed no-rerun contract')
    paths = p['paths']
    need(len(paths.values()) == len(set(paths.values())), 'Batch paths must be distinct')
    for stage in ('cache', 'final'):
        out, log = Path(paths[stage + '_output']).resolve(), Path(paths[stage + '_batch_log']).resolve()
        need(out != log and out not in log.parents, 'Batch log must be outside its output folder')


def readiness(p, phase, verify_local_files=False):
    blockers = []

    def required(path, predicate=lambda x: x not in (None, '', False)):
        value = p
        for key in path.split('.'):
            value = value[key]
        if not predicate(value):
            blockers.append(path)
        return value

    def artifact(label, a):
        ok = isinstance(a.get('path'), str) and bool(a['path']) and isinstance(a.get('sha256'), str)
        ok = ok and re.fullmatch('[0-9a-f]{64}', a['sha256']) is not None
        if not ok:
            blockers.append(label + '.path/sha256'); return
        if verify_local_files:
            file = Path(a['path'])
            if not file.is_file():
                blockers.append(label + '.missing'); return
            h = hashlib.sha256()
            with file.open('rb') as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b''):
                    h.update(chunk)
            if h.hexdigest() != a['sha256']:
                blockers.append(label + '.hash_mismatch')

    if phase == 'draft':
        return blockers
    for key in ('accepted_probability_package', 'probability_manifest', 'probability_receipt'):
        artifact('first_layer.' + key, p['first_layer'][key])
    required('first_layer.C_acceptance.commit'); required('first_layer.C_acceptance.record_sha256')
    fi = p['frozen_inputs']
    for key, a in fi['A_core_assets'].items(): artifact('A_core_assets.' + key, a)
    for key in ('list', 'mapping', 'pca', 'all_consumed_file_index', 'common_valid_population'):
        artifact('frozen_inputs.' + key, fi[key])
    for key in ('objects_root', 'reference_root'): required('frozen_inputs.' + key)
    required('frozen_inputs.common_valid_population.valid_target_count', lambda x: type(x) is int and x > 0)
    artifact('lambda_freeze', p['fixed_operations']['lambda_freeze'])
    artifact('adapter', {'path': p['adapter']['entrypoint'], 'sha256': p['adapter']['source_sha256']})
    artifact('adapter.all_imported_source_manifest', p['adapter']['all_imported_source_manifest'])
    for key in ('source_commit', 'CLI_contract_rehearsed'):
        required('adapter.' + key)
    for key in ('passed', 'covers_C1_C4_and_six_checkpoints', 'coordinates_written_during_same_forward', 'record_path', 'sha256'):
        required('adapter.seen_val_rehearsal.' + key)
    required('runtime.host_identity'); required('runtime.clean_execution_commit')
    artifact('runtime.environment_record', p['runtime']['environment_record'])
    if phase == 'cache':
        required('C4_cache.authorization_record'); required('C4_cache.authorized')
    else:
        for c in p['rev4_checkpoints']: artifact(c['network'] + '_seed' + str(c['editing_seed']), c)
        artifact('C4_cache.manifest', p['C4_cache']['manifest']); artifact('C4_cache.receipt', p['C4_cache']['receipt'])
        required('C4_cache.accepted_by_C'); required('coordinates.geometry_raw_policy_review')
        for key in ('registration_commit', 'A_confirmation', 'B_confirmation', 'C_confirmation',
                    'A_explicit_final_release', 'final_evaluation_authorized'):
            required('second_layer.' + key)
    if verify_local_files:
        stage = 'cache' if phase == 'cache' else 'final'
        for key in (stage + '_output', stage + '_batch_log', stage + '_preflight'):
            if Path(p['paths'][key]).exists(): blockers.append('paths.' + key + '.already_exists')
        for path, expected in p['source_bindings'].items(): artifact('source.' + path, {'path': path, 'sha256': expected})
    return blockers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--phase', choices=('draft', 'cache', 'final'), default='draft')
    parser.add_argument('--verify-local-files', action='store_true', help='Hash file bytes only; never decode arrays')
    parser.add_argument('--print-command', action='store_true', help='Print only; never execute; blocked on incomplete registration')
    a = parser.parse_args()
    p = json.loads(a.plan.read_text()); validate_invariants(p)
    blockers = readiness(p, a.phase, a.verify_local_files)
    result = {'status': 'DRAFT_VALID_NOT_EXECUTION_READY' if a.phase == 'draft' else
              ('INCOMPLETE_DO_NOT_RUN' if blockers else 'METADATA_COMPLETE_REQUIRES_EXECUTION_PREFLIGHT'),
              'phase': a.phase, 'blockers': blockers, 'inference_solver_training_or_scoring': False,
              'does_not_grant_authorization': True}
    if a.print_command:
        need(a.phase != 'draft' and not blockers and a.verify_local_files,
             'Printing operational commands requires a complete registration and verified local file hashes')
        mode = 'cache' if a.phase == 'cache' else 'evaluate'
        outkey = 'cache' if a.phase == 'cache' else 'final'
        command = [sys.executable, p['adapter']['entrypoint'], mode, '--registration', str(a.plan.resolve()),
                   '--out', p['paths'][outkey + '_output'], '--batch-log', p['paths'][outkey + '_batch_log']]
        result['registered_adapter_command'] = shlex.join(command)
        result['command_interface'] = 'Must be implemented and rehearsed by the registered future adapter; not a legacy b_soft/replay command.'
    print(json.dumps(result, indent=2))
    return 2 if blockers else 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (KeyError, TypeError, ValueError) as exc:
        print('INVALID_PLAN: ' + str(exc), file=sys.stderr)
        raise SystemExit(2)
