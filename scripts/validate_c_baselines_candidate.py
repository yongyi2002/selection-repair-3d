#!/usr/bin/env python3
"""Read-only validation of C's six unsigned baseline candidates.

Never signs/freezes a registry, reads dataset arrays, loads models, or runs test.
--verify-local rehashes only registered implementation and metadata evidence.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
TOP = {'schema', 'status', 'formal_registry_frozen', 'formal_test_authorized', 'test_arrays_read',
       'candidate_only', 'required_signoff_date', 'signoffs', 'scope', 'source_snapshot', 'input_contract',
       'pointsam', 'settings', 'evidence', 'limitations'}
SETTING = {'id', 'protocol', 'method', 'kind', 'training_seed', 'training_seed_status', 'inference_seed',
           'inference_seed_is_training_seed', 'local_training_performed', 'output_threshold', 'threshold_rule',
           'threshold_reason', 'selection_tied', 'selected_grid_boundary', 'threshold_grid', 'selection_objective',
           'tie_rule', 'selection_split', 'selection_objects', 'selection_targets', 'selection_and_scoring_use_same_val',
           'candidates', 'selected_validation_metrics', 'evidence', 'parameters', 'source_files'}
FILES = {'src/srepair/baselines/' + n for n in
         ('smoothing.py', 'pointsam_adapter.py', 'pointsam_backend.py', 'pointsam_predict.py')} | {
         'src/srepair/eval/' + n for n in ('evaluate.py', 'predictions.py', 'metrics.py', 'calibrate.py')}
THRESHOLDS = {'text': {'raw': .5, 'smooth16': .5, 'pointsam_mask': .5},
              'click': {'raw': .1, 'smooth16': .3, 'pointsam_mask': .7}}
GRID = [.1, .2, .3, .4, .5, .6, .7]
PSAM_KEYS = set(('upstream_repository upstream_commit upstream_tree upstream_worktree_verified_clean '
    'weights_repository weights_upload_commit weights_filename weights_sha256 weights_bytes '
    'weights_rehashed_during_candidate_preparation strict_checkpoint_load parameters model num_groups '
    'group_size device dtype threads portable_ops layernorm fps_initial_index inference_seed training_seed '
    'no_project_finetuning no_timm_pretrained_download coordinates click_coordinates point_rgb model_rgb '
    'text_mask multimask_output candidate_count candidate_selection probability_export '
    'backend_math_equivalence_scope pretraining_overlap_scope').split())
INPUT_KEYS = set(('prompt_version manifest_sha256 point_count point_order target_order raw_scores shape '
    'visibility prediction_sidecar_fields target_order_hash_encoding pointsam_extra_inputs ground_truth_usage '
    'validation_hash_inventory_sha256 release_metadata_sha256 final_test_object_hashes final_test_input_binding_status').split())
RELEASE_HASHES = {
    'verified_hashes.json': 'c0a286042e0a509fe9498177048e9c2395593e9219e31415150301ab1061b685',
    'calibration.json': '629079c179477bd4ac530475f82e9b5288151de664cb534ebc889dd487d30471',
}
INPUT_SEMANTICS = {
    'manifest_sha256': '70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b',
    'point_order': 'Preserve supplied points.npy row order; no resampling',
    'target_order': {'text': 'meta.json set_targets', 'click': 'meta.json instance_targets'},
    'raw_scores': 'Finite [0,1] probabilities despite *_logit.npy filenames; invisible scores must be exactly zero',
    'shape': 'float32 prediction (number_of_protocol_targets, 2048)',
    'visibility': {'text': 'feat_vis.npy (N,), broadcast to all set targets',
                   'click': 'prompt_vis_click.npy (number_of_instance_targets,N)'},
    'prediction_sidecar_fields': ['format_version', 'object_id', 'protocol', 'split', 'shape',
        'points_sha256', 'target_order_sha256', 'prompt_version', 'real_prompt_sha256',
        'prompt_visibility_sha256', 'prediction_sha256'],
    'target_order_hash_encoding': 'sha256(json.dumps(targets,sort_keys=True,separators=(comma,colon)).encode())',
    'pointsam_extra_inputs': ['clicks.json', 'cameras.json', 'visibility_by_view.npy', 'rgb/view_XX.png'],
    'ground_truth_usage': 'Prediction generation never reads gt_mask*.npy; GT is needed only by metrics/E5 evaluation. Existing clicks follow the separately documented GT-assisted protocol.',
    'final_test_input_binding_status': 'pending_three_party_registry_and_authorized_preflight; not inspected here',
}
PSAM_SEMANTICS = {
    'model': 'eva02_large_patch14_448',
    'layernorm': 'torch.nn.LayerNorm',
    'fps_initial_index': 0,
    'coordinates': '(points - sampled_point_mean) / maximum_sample_radius; geometry only',
    'click_coordinates': 'all exact stored positive xyz in original view/click order; same geometry transform; no snapping, clipping, extra GT clicks, or point_index substitution',
    'point_rgb': 'bilinear rendered RGB using pixel center xy-0.5; visible in-frame views averaged; unobserved RGB=0.5',
    'model_rgb': '2*rgb01-1',
    'candidate_selection': 'argmax predicted mask quality; first index on ties; no GT selection',
    'probability_export': 'float32 sigmoid(logit); if logit<=0 and rounded probability>=0.5 set to nextafter(float32(0.5),float32(0))',
}
SECRET = re.compile(r'(?i)(x-amz-(?:signature|credential|security-token|algorithm)=|'
    r'"(?:access_token|refresh_token|secret_access_key|session_token|accesskeyid|secretaccesskey|sessiontoken|password)"\s*:|'
    r'aws_(?:secret_access_key|session_token|access_key_id)\s*[=:]|'
    r'-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b)')


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def validate(value, repo=ROOT, verify_local=False):
    require(set(value) == TOP, 'Unknown or missing top-level configuration')
    encoded = json.dumps(value, allow_nan=False)
    require(SECRET.search(encoded) is None, 'Sensitive content is not allowed in a candidate registry')
    require(value['schema'] == 'c_baselines_candidate_v1'
            and value['status'] == 'candidate_waiting_three_party_signoff'
            and value['candidate_only'] is True and value['formal_registry_frozen'] is False
            and value['formal_test_authorized'] is False and value['test_arrays_read'] is False
            and value['signoffs'] == {'A': None, 'B': None, 'C': None},
            'Only an unsigned candidate is accepted; this validator cannot freeze or authorize test')
    source = value['source_snapshot']
    require(set(source) == {'git_commit', 'code_sha256', 'note'} and set(source['code_sha256']) == FILES
            and all(digest(h) for h in source['code_sha256'].values()), 'Unknown source file or invalid source digest')
    evidence = value['evidence']
    require(isinstance(evidence, dict) and evidence, 'Missing retained evidence')
    for name, record in evidence.items():
        require(set(record) == {'local_path', 'sha256', 'kind'} and digest(record['sha256'])
                and Path(record['local_path']).suffix in ('.json', '.md', '.log', '.csv')
                and record['kind'] == 'retained_validation_or_source_metadata', 'Invalid evidence: ' + name)
    inputs = value['input_contract']
    require(set(inputs) == INPUT_KEYS, 'Unknown input contract configuration')
    require(all(inputs[k] == expected for k, expected in INPUT_SEMANTICS.items()),
            'Changed input ordering, visibility, score, or evaluation contract')
    require(inputs['release_metadata_sha256'] == RELEASE_HASHES
            and evidence.get('a_release_verified_hashes', {}).get('sha256') == RELEASE_HASHES['verified_hashes.json']
            and evidence.get('a_release_calibration', {}).get('sha256') == RELEASE_HASHES['calibration.json'],
            'Missing or changed A release metadata binding')
    require(inputs['prompt_version'] == 'v2' and inputs['point_count'] == 2048
            and digest(inputs['manifest_sha256']) and inputs['final_test_object_hashes'] is None
            and inputs['validation_hash_inventory_sha256'] == evidence['validation_input_hashes']['sha256'],
            'Input contract must bind validation evidence without fabricating test hashes')
    ps = value['pointsam']
    require(set(ps) == PSAM_KEYS, 'Unknown Point-SAM configuration')
    require(all(ps[k] == expected for k, expected in PSAM_SEMANTICS.items()),
            'Changed Point-SAM geometry, click, color, mask-selection, or export contract')
    require(ps['upstream_commit'] == '25f4fd9675479f3c951e830771595855ff7ed466'
            and ps['weights_sha256'] == 'bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2'
            and ps['weights_bytes'] == 1244245632 and ps['parameters'] == 311042348
            and ps['strict_checkpoint_load'] is True and ps['portable_ops'] is True
            and ps['num_groups'] == 512 and ps['group_size'] == 64
            and ps['device'] == 'cpu' and ps['dtype'] == 'float32' and ps['threads'] == 4
            and ps['inference_seed'] == 0 and ps['training_seed'] is None
            and ps['no_project_finetuning'] is True and ps['no_timm_pretrained_download'] is True
            and ps['multimask_output'] is True and ps['candidate_count'] == 3,
            'Unregistered Point-SAM runtime or pretrained weights')
    require(ps['text_mask'] == {'mode': 'mask', 'invisible_probability': 0, 'epsilon': .0001,
        'conversion': 'clip probability to [epsilon,1-epsilon], then log(q/(1-q))',
        'sparse_point_prompts': 0, 'unknown_treatment': 'negative evidence, not unknown', 'topk_used': False},
        'Unknown Point-SAM text adaptation')
    rows = value['settings']
    require(len(rows) == 6 and {r['id'] for r in rows} == {
        p + '__' + m for p in THRESHOLDS for m in THRESHOLDS[p]}, 'Exactly six baseline settings required')
    for row in rows:
        require(set(row) == SETTING, 'Unknown or missing baseline setting')
        p, m = row['protocol'], row['method']
        require(p in THRESHOLDS and m in THRESHOLDS[p] and row['id'] == p + '__' + m,
                'Unknown baseline; learned B-model arms do not belong here')
        require(row['kind'] == 'deterministic_baseline' and row['training_seed'] is None
                and row['training_seed_status'] == 'not_applicable' and row['inference_seed_is_training_seed'] is False
                and row['local_training_performed'] is False
                and row['inference_seed'] == (0 if m == 'pointsam_mask' else None), 'Incorrect baseline seed semantics')
        require(row['threshold_rule'] == '>=' and row['output_threshold'] == THRESHOLDS[p][m]
                and row['threshold_grid'] == GRID and row['selection_split'] == 'seen_val'
                and row['selection_objects'] == 55 and row['selection_targets'] == (239 if p == 'text' else 460)
                and row['threshold_reason'] == 'unique_val_max' and row['selection_tied'] is False,
                'Unregistered threshold or selection explanation')
        scan = row['candidates']
        require(len(scan) == 7 and [r['threshold'] for r in scan] == GRID
                and all(set(r) == {'threshold', 'seen_val_category_macro_iou'}
                        and math.isfinite(r['seen_val_category_macro_iou']) for r in scan), 'Invalid threshold scan')
        high = max(r['seen_val_category_macro_iou'] for r in scan)
        require([r['threshold'] for r in scan if r['seen_val_category_macro_iou'] == high] == [row['output_threshold']]
                and row['selected_validation_metrics']['iou'] == high, 'Not a unique validation grid maximum')
        require(row['selected_grid_boundary'] == ('lower' if row['output_threshold'] == .1 else
                'upper' if row['output_threshold'] == .7 else None), 'Wrong grid boundary annotation')
        require(set(row['evidence']) <= set(evidence) and set(row['source_files']) <= FILES,
                'Unknown evidence or implementation binding')
        params = {'input': f'raw_prompt_{p}_logit.npy', 'operation': 'identity', 'invisible_raw_score': 0,
                  'output_dtype': 'float32'} if m == 'raw' else {
                  'neighbors': 16, 'neighbor_search': 'scipy.spatial.cKDTree.query', 'distance': 'euclidean_xyz',
                  'neighbors_include_self': True, 'neighbor_count': 'min(16, N)', 'aggregation': 'visible-only arithmetic mean',
                  'no_visible_neighbors_score': 0, 'visibility_file': 'feat_vis.npy' if p == 'text' else 'prompt_vis_click.npy',
                  'output_dtype': 'float32'} if m == 'smooth16' else {
                  'prompt_mode': 'mask' if p == 'text' else 'exact_xyz_clicks', 'shared_configuration': 'pointsam',
                  'output_dtype': 'float32'}
        require(row['parameters'] == params, 'Unknown or changed baseline parameters')
    if verify_local:
        for path, expected in source['code_sha256'].items():
            require(sha(Path(repo) / path) == expected, 'Candidate source changed: ' + path)
        for name, record in evidence.items():
            require(sha(record['local_path']) == record['sha256'], 'Retained evidence changed: ' + name)
    return {'candidate_valid': True, 'settings': 6, 'formal_registry_frozen': False,
            'test_authorized': False, 'test_arrays_read': False, 'local_metadata_rehashed': verify_local}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/final_test/c_baselines_candidate.json')
    p.add_argument('--repo', type=Path, default=ROOT)
    p.add_argument('--verify-local', action='store_true')
    args = p.parse_args()
    print(json.dumps(validate(json.loads(args.config.read_text()), args.repo, args.verify_local), indent=2))


if __name__ == '__main__': main()
