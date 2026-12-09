#!/usr/bin/env python3
"""Package complete 93-candidate test-preparation evidence; never publish it.

Standard library only. No model loading, inference, training, or real-test data
access. Explicit metadata allowlists exclude model/PCA files and all arrays.
Original checkpoints/PCA and retained synthetic artifacts are hashed, not loaded.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from package_c_e7_results import archive, checked, json_bytes, load, require, scan_text, sha
from merge_synthetic_checkpoint_readiness import inspect_batch


REPO = Path(__file__).resolve().parents[1]
PROTOCOLS = ('text', 'click')
AUDITS = {
    'controls': ('c_controls_independent_audit_v1', 30, 'all_thirty_checkpoints_replayed'),
    'text_e7': ('c_text_e7_independent_audit_v1', 6, 'all_six_checkpoints_replayed'),
    'e1_raw': ('c_e1_raw_independent_audit_v1', 6, 'all_six_checkpoints_replayed'),
}


def audit_ids(kind):
    if kind == 'text_e7':
        return {f'text__{p}__seed{s}' for p in ('p025', 'p050') for s in range(3)}
    arms = [('E1', 'raw')] if kind == 'e1_raw' else [
        ('E1', 'binary'), ('E1', 'rank'), ('E1', 'augment'),
        ('E2', 'c_parameter_matched'), ('E2', 'd_shuffled')]
    return {f'{e}__{p}__{a}__seed{s}' for e, a in arms for p in PROTOCOLS for s in range(3)}


def validate_audit(value, kind):
    schema, count, replay_flag = AUDITS[kind]
    require(value.get('schema') == schema and value.get('study_complete') is True
            and value.get('expected_full_runs') == value.get('completed_full_runs') == count
            and value.get(replay_flag) is True
            and value.get('test_arrays_read') is False
            and value.get('final_test_arrays_read') is False
            and value.get('training_repeated') is False,
            'Incomplete independent audit: ' + kind)
    rows = value.get('runs', [])
    require(len(rows) == count and {r.get('run_id') for r in rows} == audit_ids(kind),
            'Missing, duplicate, or unexpected audited run: ' + kind)
    counts = {'controls': {'identity_arrays_compared': 1650, 'total_registered_replay_arrays': 9570},
              'text_e7': {'replayed_arrays': 330},
              'e1_raw': {'identity_arrays_compared': 330, 'all_condition_arrays_compared': 2970,
                         'checkpoint_condition_cells': 54}}[kind]
    require(all(value.get(k) == n for k, n in counts.items()), 'Incomplete replay array counts: ' + kind)
    for r in rows:
        g, replay = r.get('independent_gt_recomputation', {}), r.get('replay', {})
        require(r.get('updates') == 4000 and r.get('checkpoint_loaded_weights_only') is True
                and r.get('training_repeated') is False and len(r.get('prediction_sha256', {})) == 55
                and g.get('verified') is True and g.get('test_arrays_read') is False
                and g.get('selected_threshold') == r.get('output_threshold')
                and replay.get('strict_checkpoint_load_and_inference') is True
                and replay.get('objects') == replay.get('byte_equal_arrays') == 55
                and replay.get('max_absolute_probability_error') == 0
                and replay.get('frozen_threshold_mask_changes') == 0
                and replay.get('inputs_match_original_audit') is True
                and replay.get('threshold_refitted') is False and replay.get('pca_refitted') is False,
                'Incomplete frozen-checkpoint/threshold replay: ' + r['run_id'])
    return rows


def validate_readiness(value):
    require(value.get('schema') == 'srepair_synthetic_checkpoint_readiness_v1'
            and value.get('checkpoint_count') == 93 and value.get('condition_cells') == 285
            and value.get('all_available_registered_paths_verified') is True
            and value.get('synthetic_only') is True and value.get('production_registry_frozen') is False
            and value.get('real_test_arrays_read') is False and value.get('training_performed') is False
            and value.get('new_inference_performed') is False,
            'Require complete 93-candidate / 285-cell synthetic readiness; never a frozen test registry')
    rows = value.get('runs', [])
    require(len(rows) == len({r.get('id') for r in rows}) == 93
            and len({r.get('original_checkpoint') for r in rows}) == 93
            and len({r.get('original_checkpoint_sha256') for r in rows}) == 93
            and all(r.get('status') == 'path_verified_and_synthetic_forward_complete' for r in rows)
            and sum(r.get('condition_count', 0) for r in rows) == 285,
            'Missing, duplicate, or incomplete readiness candidate')
    require(len(value.get('input_batches', [])) == 3, 'Require the three retained forward batches')
    return rows


def add(files, prefix, root, relative, optional=False):
    """The caller supplies an explicit metadata path; never copy a directory."""
    if optional and not (root / relative).exists():
        return
    path = checked(root, relative)
    require(path.suffix in ('.json', '.jsonl', '.csv', '.md', '.log', '.txt', '.sh')
            and path.name != 'pca.json', 'Non-evidence file refused: ' + relative)
    scan_text(path)
    name = prefix + '/' + relative
    require(name not in files, 'Duplicate archive member: ' + name)
    files[name] = path


def add_top(files, prefix, root, names, optional=()):
    for name in names:
        add(files, prefix, root, name)
    for name in optional:
        add(files, prefix, root, name, optional=True)


def collect_audit(files, root, kind):
    prefix = 'validation_audits/' + kind
    value = load(checked(root, 'audit.json'))
    rows = validate_audit(value, kind)
    status = load(checked(root, 'status.json'))
    require(status.get('study_complete') is True
            and status.get('completed_full_runs') == len(rows), 'Audit status is incomplete')
    add_top(files, prefix, root,
            ('audit.json', 'artifact_audit.json', 'archive_verification.json', 'status.json', 'REPORT.md'),
            ('ALIAS_controls3.json', 'CONTROLS_SAVED_AGGREGATE_CHECK.json', 'matched_controls_provenance.json'))
    for row in rows:
        rid = row['run_id']; folder = Path(row['folder']).resolve()
        for rel, expected in row['file_sha256'].items():
            require(sha(checked(folder, rel)) == expected, 'Original audited artifact changed: ' + rid)
        require(row['file_sha256'].get('checkpoint.pt') == row['checkpoint_sha256'], 'Checkpoint binding differs')
        records = checked(root, 'records/' + rid + '.json')
        require(records.resolve() == Path(row['records_path']).resolve()
                and sha(records) == row['records_sha256'], 'Audited target records changed')
        replay = 'replay/' + rid
        require(load(checked(root, replay + '/independent_replay_comparison.json')) == row['replay'],
                'Replay comparison changed: ' + rid)
        for rel in ('records/' + rid + '.json', 'logs/' + rid + '.log', 'logs/' + rid + '.command.json',
                    replay + '/audit.json', replay + '/results.json', replay + '/independent_replay_comparison.json'):
            add(files, prefix, root, rel)
        add(files, prefix, root, replay + '/independent_target_deltas.json', optional=True)
        for condition in row.get('conditions', ['identity']):
            require(re.fullmatch(r'[a-z0-9_.]+', condition) is not None, 'Unsafe condition identifier')
            for name in ('config.json', 'metrics.json'):
                add(files, prefix, root, replay + '/val/' + condition + '/' + name)
    return value


def collect_readiness(files, root):
    value = load(checked(root, 'readiness.json')); rows = validate_readiness(value)
    add_top(files, 'readiness93', root, ('readiness.json', 'REPORT.md', 'all_paths.csv', 'SHA256.json'))
    for rel, expected in load(checked(root, 'SHA256.json')).items():
        require(sha(checked(root, rel)) == expected, 'Readiness artifact changed: ' + rel)
    verified = []
    for index, source in enumerate(value['input_batches']):
        batch = Path(source['root']).resolve()
        # Rechecks original checkpoint, original PCA, model source, and every
        # retained batch artifact; no tensor loading or new forward evaluation.
        actual, provenance = inspect_batch(batch)
        require(provenance == source, 'Retained forward batch changed since readiness merge')
        verified.extend(actual)
        prefix = 'synthetic_forward/batch' + str(index + 1)
        add_top(files, prefix, batch, ('SUMMARY.json', 'registry.json', 'REPORT.md', 'REPRODUCE.md',
                'ARTIFACT_SHA256.json', 'preflight.json', 'progress.json', 'native_batch.json',
                'synthetic_test_run_log.jsonl', 'aggregate/summary.json', 'aggregate/REPORT.md'),
                ('VALIDATION.json', 'INDEPENDENT_PEER_REVIEW.md'))
        for row in actual:
            rid = row['id']
            for rel in ('contexts/' + rid + '.json',
                        'checkpoints/' + rid + '/SYNTHETIC_CHECKPOINT_PROVENANCE.json',
                        'logs/' + rid + '.command.json', 'logs/' + rid + '.stdout.log',
                        'logs/' + rid + '.stderr.log', 'predictions/' + rid + '/audit.json',
                        'predictions/' + rid + '/results.json'):
                add(files, prefix, batch, rel)
            for cond in row['original_conditions']:
                require(re.fullmatch(r'[a-z0-9_.]+', cond) is not None, 'Unsafe original condition')
                for name in ('config.json', 'metrics.json'):
                    add(files, prefix, batch, f'predictions/{rid}/test/{cond}/{name}')
    require({r['id']: r for r in rows} == {r['id']: r for r in verified},
            'Readiness is not the exact union of all retained forward executions')
    return value


def evaluation_metadata(files, prefix, root):
    for protocol in PROTOCOLS:
        for name in ('summary.json', 'config.json', 'status.json', 'input_hashes.json'):
            add(files, prefix, root, f'c_evaluation/{protocol}/{name}')
        for name in ('summary.json', 'timing.json', 'edit_records.json', 'gt_edit_controls.json',
                     'edit_summary.json', 'records.json', 'paired_vs_raw.json'):
            add(files, prefix, root, f'c_evaluation/{protocol}/{protocol}/{name}')


def verify_artifact_manifest(root):
    value = load(checked(root, 'ARTIFACT_MANIFEST.json'))
    for rel, item in value['files'].items():
        require(sha(checked(root, rel)) == item['sha256'], 'Interface artifact changed: ' + rel)


def validate_current_main(value):
    expected = dict(schema='srepair_current_main_synthetic_v1', complete=True, synthetic_test=True,
                    learned_checkpoint_count=6, strict_import_loads=6, c_evaluations_with_edits=6,
                    deterministic_baseline_observations_verified=18, deterministic_baselines_after_collapse=6,
                    aggregated_tasks=12, all_original_sources_unchanged=True, production_log_unchanged=True,
                    real_test_arrays_read=False, training_performed=False, thresholds_retuned=False,
                    new_B_forward_inference=False, new_PointSAM_forward_inference=False,
                    PointSAM_prior_actual_backend_reused_after_hash_verification=True)
    require(all(value.get(k) == v for k, v in expected.items())
            and value.get('text_small_dino4000_seeds') == [0, 1, 2]
            and value.get('click_pointnet2_dino8000_seeds') == [0, 1, 2]
            and set(value.get('edit_cells', [])) == {'stretch/soft', 'stretch/hard', 'bend/soft', 'bend/hard'},
            'Current-main six-checkpoint / twelve-task interface proof is incomplete')


def collect_current_main(files, repo, readiness):
    root = repo / 'outputs/c_current_main_test_rehearsal_20261126'
    value = load(checked(root, 'SUMMARY.json')); validate_current_main(value)
    for rel, expected in load(checked(root, 'ARTIFACT_MANIFEST.json')).items():
        require(sha(checked(root, rel)) == expected, 'Current-main evidence changed: ' + rel)
    for path, expected in value['input_provenance_sha256'].items():
        require(sha(Path(path)) == expected, 'Current-main original input changed')
    for rel, expected in value['source_sha256'].items():
        require(sha(checked(repo, rel)) == expected, 'Current-main implementation changed')
    selected = load(checked(root, 'SELECTED_CHECKPOINTS.json'))
    require(len(selected) == 6 and {(r['protocol'], str(r['seed'])) for r in selected}
            == {(p, str(s)) for p in PROTOCOLS for s in range(3)}, 'Current-main seed coverage differs')
    known = {r['id']: r for r in readiness['runs']}
    for row in selected:
        protocol, seed = row['protocol'], str(row['seed'])
        method = 'e6_small_b_dino_4000' if protocol == 'text' else 'pn8000_main_dino'
        source = known[f'{protocol}__{method}__seed{seed}']
        require(row['original_checkpoint_sha256'] == source['original_checkpoint_sha256']
                and row['original_checkpoint'] == source['original_checkpoint']
                and row['synthetic_checkpoint_sha256'] == source['derived_checkpoint_sha256']
                and row['output_threshold'] == source['frozen_output_threshold']
                and row['steps'] == (4000 if protocol == 'text' else 8000)
                and row['backbone'] == ('small' if protocol == 'text' else 'pointnet2')
                and row.get('model_builder_AST_equal') is True,
                'Current-main checkpoint does not match its registered candidate')
        for stage in ('import', 'evaluate'):
            require(value['executions'][protocol + '_seed' + seed][stage]['exit_code'] == 0,
                    'Current-main CLI did not complete')
    aggregate = load(checked(root, 'aggregate/summary.json'))
    require(aggregate.get('schema') == 'srepair_identity_test_summary_v1'
            and aggregate.get('complete') is True and aggregate.get('synthetic_test') is True
            and aggregate.get('test_arrays_read') is False and aggregate.get('final_test_evaluated') is False
            and len(aggregate.get('tasks', [])) == 12
            and sha(root / 'aggregate/summary.json') == value['summary_sha256'], 'Current-main aggregation incomplete')
    for protocol in PROTOCOLS:
        require(set(aggregate['tables'][protocol]) == {'seen', 'unseen'}, 'Synthetic groups differ')
        for table in aggregate['tables'][protocol].values():
            require(table['segmentation']['main']['n_seeds'] == 3
                    and all(table['segmentation'][m]['n_seeds'] == 1 for m in ('raw', 'smooth16', 'pointsam_mask'))
                    and set(table['edits']) == set(value['edit_cells']), 'Seed collapse or E5 cell missing')
    prefix = 'interfaces/current_main_three_seeds'
    add_top(files, prefix, root, ('SUMMARY.json', 'REPORT.md', 'SELECTED_CHECKPOINTS.json',
            'ARTIFACT_MANIFEST.json', 'POINTSAM_REUSE_PROOF.json', 'BASELINE_REPETITION_AUDIT.json',
            'synthetic_batch.json', 'synthetic_test_run_log.jsonl', 'aggregate/summary.json', 'aggregate/REPORT.md'))
    for row in selected:
        protocol, seed = row['protocol'], str(row['seed'])
        for stage in ('import', 'evaluate'):
            for suffix in ('.log', '.command.json'):
                add(files, prefix, root, f'logs/{stage}_{protocol}_seed{seed}{suffix}')
        add(files, prefix, root, f'imported/{protocol}/seed{seed}/{protocol}/import_metadata.json')
        for name in ('summary.json', 'config.json', 'status.json', 'input_hashes.json'):
            add(files, prefix, root, f'c_evaluation/{protocol}/seed{seed}/{name}')
        for name in ('summary.json', 'timing.json', 'edit_records.json', 'gt_edit_controls.json',
                     'edit_summary.json', 'records.json', 'paired_vs_raw.json'):
            add(files, prefix, root, f'c_evaluation/{protocol}/seed{seed}/{protocol}/{name}')


def collect_interfaces(files, outputs):
    root = outputs / 'c_pointsam_synthetic_test_rehearsal_20261126'
    value = load(checked(root, 'SUMMARY.json'))
    require(value.get('status') == 'complete_real_backend_synthetic_rehearsal'
            and value.get('synthetic_test') is True and value.get('real_test_arrays_read') is False
            and value.get('final_test_evaluated') is False and value.get('training_performed') is False
            and value.get('official_checkpoint_strictly_loaded') is True
            and all(v.get('returncode') == 0 for v in value['execution'].values()), 'PointSAM rehearsal incomplete')
    verify_artifact_manifest(root)
    prefix = 'interfaces/pointsam'
    add_top(files, prefix, root, ('SUMMARY.json', 'REPORT.md', 'PROVENANCE.json', 'ARTIFACT_MANIFEST.json',
            'INDEPENDENT_VERIFICATION.json', 'driver_tests.log', 'synthetic_test_run_log.jsonl',
            'pointsam/config.json', 'pointsam/summary.json'))
    for name in ('pointsam', 'c_text', 'c_click'):
        for suffix in ('.command.json', '.execution.json', '.stdout.log'):
            add(files, prefix, root, name + suffix)
    evaluation_metadata(files, prefix, root)
    root = outputs / 'c_test_batch_rehearsal_20261126'
    validation, value = load(checked(root, 'VALIDATION.json')), load(checked(root, 'aggregate/summary.json'))
    require(validation.get('complete') is True and validation.get('synthetic_test') is True
            and validation.get('tasks') == 8 and value.get('complete') is True
            and value.get('schema') == 'srepair_identity_test_summary_v1'
            and value.get('synthetic_test') is True and value.get('final_test_evaluated') is False
            and value.get('test_arrays_read') is False
            and sha(root / 'aggregate/summary.json') == validation['summary_sha256'], 'E4/E5 rehearsal incomplete')
    verify_artifact_manifest(root)
    prefix = 'interfaces/e4_e5'
    add_top(files, prefix, root, ('VALIDATION.json', 'REPRODUCE.md', 'ARTIFACT_MANIFEST.json',
            'IMPORTER_PEER_REVIEW.md', 'evaluation_commands.json', 'synthetic_batch.json',
            'synthetic_test_run_log.jsonl', 'evaluate_text.log', 'evaluate_click.log', 'tests.log',
            'aggregate/summary.json', 'aggregate/REPORT.md'))
    evaluation_metadata(files, prefix, root)
    root = outputs / 'c_test_import_validation_20261126'
    value = load(checked(root, 'SUMMARY.json'))
    require(value.get('status') == 'complete_synthetic_import_cli_rehearsal'
            and value.get('synthetic_test') is True and value.get('real_test_arrays_read') is False
            and value.get('training_performed') is False and value.get('threshold_retuned') is False
            and value.get('two_import_and_two_evaluation_cli_runs') is True, 'B-to-C importer rehearsal incomplete')
    prefix = 'interfaces/native_import'
    add_top(files, prefix, root, ('SUMMARY.json', 'README.md', 'COMMANDS.json', 'synthetic_test_run_log.jsonl',
            'text_import_cli.log', 'click_import_cli.log', 'text_evaluate_cli.log', 'click_evaluate_cli.log'))
    evaluation_metadata(files, prefix, root)
    for protocol in PROTOCOLS:
        add(files, prefix, root, f'imported/{protocol}/import_metadata.json')
    root = outputs / 'c_checkpoint_registry_e1_paired_rehearsal_20261126'
    value = load(checked(root, 'aggregate/summary.json'))
    require(value.get('schema') == 'srepair_native_test_summary_v1' and value.get('complete') is True
            and value.get('synthetic_test') is True and value.get('final_test_evidence') is False
            and value.get('original_test_arrays_read') is False
            and value.get('registered_checkpoint_runs') == 93
            and value.get('verified_checkpoint_condition_cells') == 285,
            'Full paired-condition synthetic aggregation incomplete')
    require(sha(root / 'native_batch.json') == value['batch_sha256'], 'Paired batch changed')
    add_top(files, 'interfaces/paired_condition_aggregation', root,
            ('native_batch.json', 'aggregate/summary.json', 'aggregate/REPORT.md', 'synthetic_statistics_log.jsonl'))


README = '''# Test-preparation evidence: 93 delivered candidates

This package records **93 available candidate checkpoints and 285 executed
checkpoint-condition cells**, across three synthetic native-CLI batches. It is
an engineering-readiness inventory of all delivered candidates, **not the
November 28 formal model registry**, not 93 selected final models, and not a
real-test result. The registry and output thresholds still require the team's
separate freeze decision before the held-out test is opened.

## Evidence included

- Independent seen-validation replay audits: 30 additional controls (1,650
  identity arrays compared; 9,570 total registered replay arrays), six text E7
  runs (330 identity arrays), and six E1 raw runs (2,970 arrays across all nine
  original conditions; 330 identity arrays).
- All 93 retained synthetic checkpoint forward executions, commands, logs,
  source/checkpoint/PCA hashes, original conditions and frozen thresholds.
- Real PointSAM backend loading/inference on copied validation objects;
  strict B-to-C prediction import; historical eight-task C E4/E5 rehearsal;
  same-condition aggregation of the complete candidate inventory.
- Current-main six-checkpoint C E4/E5 rehearsal: text small+DINO at 4,000
  updates and click PointNet+++DINO at 8,000 updates, each with seeds 0/1/2.
  Six strict imports and six edit evaluations yield 12 aggregated tasks after
  verifying and collapsing repeated deterministic baselines. Native model and
  actual PointSAM probabilities are reused only after their identity/hash checks.
- Independent peer reviews, machine-readable summaries, and archive hashes.

The 30-control archive supplies original pointwise predictions only for
identity. Its other registered conditions were freshly replayed; they are not
original-versus-replay array comparisons. E1 raw supplies all nine conditions.
Validation audits and synthetic interface checks are distinct forms of evidence.

## What these checks do not establish

Synthetic execution used two copied seen-validation objects with artificial
seen/unseen labels and 20-resample statistics smoke checks. The derivative
checkpoints changed only the manifest binding; learned tensors, PCA, output
thresholds and original conditions were preserved. These checks establish CLI,
serialization and aggregation compatibility; they provide no unseen-category
generalization estimate. C E4/E5 was rehearsed on all three current-main seeds,
not exhaustively for every one of the 93 candidate checkpoints.

No real test arrays were read. No training, threshold refit, PCA refit or new
forward inference was performed by this packager. It rehashed original model
artifacts and retained synthetic evidence without loading tensors. Historical
pending notes inside retained batches are historical; the final readiness
inventory records later coverage. Original local absolute paths are provenance
references and may need remapping when reproducing on another machine.

## Deliberate exclusions and release status

No model weights, real or synthetic point clouds, ground-truth/feature arrays,
prediction arrays, PCA artifacts, credentials or signed URLs are included.
The original artifact manifests retain hashes for these excluded files; an
entry in a retained source manifest does not imply that file is in this ZIP.
Use this archive's root `MANIFEST.json` for its exact metadata-only inventory.

This is a local, pre-publication evidence bundle. It does not publish a release,
freeze the final protocol, replace an earlier experiment, or authorize test use.
'''


def package(repo, readiness, output, peer_reviews):
    repo, readiness, output = Path(repo).resolve(), Path(readiness).resolve(), Path(output).resolve()
    require(not output.exists(), 'Output exists; refuse to replace historical evidence')
    require(peer_reviews, 'Require at least one final independent peer review')
    require((repo / 'outputs/c_current_main_test_rehearsal_20261126/SUMMARY.json').is_file(),
            'Current-main six-checkpoint / twelve-task interface proof is not ready')
    files = {}
    ready = collect_readiness(files, readiness)
    audits = {kind: collect_audit(files, repo / 'outputs' / f'c_{kind}_review_20261126', kind) for kind in AUDITS}
    require(audits['e1_raw']['controls_audit_sha256'] == sha(repo / 'outputs/c_controls_review_20261126/audit.json'),
            'E1 raw audit refers to a different controls audit')
    cp = {r['original_checkpoint_sha256'] for r in ready['runs']}
    require(all(r['checkpoint_sha256'] in cp for v in audits.values() for r in v['runs']),
            'An independently audited checkpoint is absent from the 93-candidate inventory')
    collect_interfaces(files, repo / 'outputs')
    collect_current_main(files, repo, ready)
    for index, path in enumerate(peer_reviews):
        path = Path(path).resolve()
        require(path.suffix in ('.md', '.json') and path.stat().st_size > 0, 'Invalid peer-review evidence')
        add(files, 'peer_reviews/' + str(index + 1) + '_' + path.parent.name, path.parent, path.name)
    generated = {'README.md': README.encode()}
    invocation = {'argv': sys.argv, 'cwd': str(Path.cwd()), 'script_sha256': sha(__file__),
                  'helper_sha256': sha(Path(__file__).with_name('package_c_e7_results.py')),
                  'readiness_verifier_sha256': sha(Path(__file__).with_name('merge_synthetic_checkpoint_readiness.py')),
                  'training_performed': False, 'new_inference_performed': False, 'real_test_arrays_read': False}
    generated['PACKAGING_COMMAND.json'] = json_bytes(invocation)
    for path in files.values():
        scan_text(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.c-test-preparation-', dir=output.parent) as tmp:
        temp = Path(tmp)
        bundle = archive(temp / 'evidence.zip', files, generated)
        manifest = {'schema': 'c_test_preparation_delivery_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
                    'complete': True, 'checkpoint_candidates': 93, 'synthetic_condition_cells': 285,
                    'formal_registry_frozen': False, 'real_test_evaluated': False, 'published': False,
                    'current_main_learned_checkpoints': 6, 'current_main_aggregated_tasks': 12,
                    'independent_validation_audits': {k: len(v['runs']) for k, v in audits.items()},
                    'sources': {name: {'sha256': sha(path), 'bytes': path.stat().st_size} for name, path in sorted(files.items())},
                    'evidence_archive': bundle, 'omits': ['model weights', 'PCA files', 'all raw/derived arrays',
                                                        'credentials', 'presigned URLs']}
        (temp / 'MANIFEST.json').write_bytes(json_bytes(manifest))
        (temp / 'README.md').write_text(README)
        (temp / 'SHA256SUMS').write_text(''.join(f'{sha(temp / n)}  {n}\n' for n in ('evidence.zip', 'MANIFEST.json', 'README.md')))
        output.mkdir(parents=True)
        for name in ('evidence.zip', 'MANIFEST.json', 'README.md', 'SHA256SUMS'):
            os.link(temp / name, output / name)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=REPO)
    parser.add_argument('--readiness', type=Path, default=REPO / 'outputs/c_checkpoint_readiness93_final_20261126')
    parser.add_argument('--peer-review', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, default=REPO / 'outputs/c_test_preparation_delivery_20261126')
    args = parser.parse_args()
    result = package(args.repo, args.readiness, args.output, args.peer_review)
    print(json_bytes({k: result[k] for k in ('complete', 'checkpoint_candidates', 'synthetic_condition_cells', 'evidence_archive')}).decode())


if __name__ == '__main__':
    main()
