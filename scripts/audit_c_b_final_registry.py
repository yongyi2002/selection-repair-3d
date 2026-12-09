"""Audit B's 57 candidate rows against original local model artifacts only.

Maps by checkpoint SHA through C's retained readiness inventory. Never opens
object geometry, GT, features, predictions or production test arrays; never
builds a model, performs a forward pass or changes a source artifact.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT.parent / 'selection-repair-publication-20261125/outputs/c_checkpoint_readiness93_final_20261126/readiness.json'
MANIFEST = '70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b'
CALIBRATION = '629079c179477bd4ac530475f82e9b5288151de664cb534ebc889dd487d30471'
DATA_PY = 'dedc98525d128a078064340d8930bd7faf93ec70795cfbd29bc3dd0ed05b2828'
NINE = ['identity', 'center_0.8', 'power_0.5', 'power_2', 'temperature_0.5',
        'temperature_2', 'local_noise', 'missed_patch', 'extra_patch']
E1 = {'B03', 'B13', 'B14', 'B15', 'B16', 'B17', 'B18', 'B19'}
SPEC = {
    'B01': ('text', 'small', 'raw', 'pca64', 'real', 4000),
    'B02': ('click', 'pointnet2', 'raw', 'pca64', 'real', 8000),
    'B03': ('text', 'small', 'raw', 'none', 'real', 4000),
    'B04': ('click', 'pointnet2', 'raw', 'none', 'real', 8000),
    'B05': ('text', 'small', 'raw', 'none', 'real', 4000),
    'B06': ('text', 'small', 'raw', 'shuffled', 'real', 4000),
    'B07': ('text', 'small', 'raw', 'none', 'sim', 4000),
    'B08': ('click', 'pointnet2', 'raw', 'none', 'sim', 8000),
    'B09': ('text', 'small', 'raw', 'pca64', 'real', 4000),
    'B10': ('text', 'small', 'raw', 'pca64', 'real', 4000),
    'B11': ('click', 'pointnet2', 'raw', 'pca64', 'real', 8000),
    'B12': ('click', 'pointnet2', 'raw', 'pca64', 'real', 8000),
    'B13': ('text', 'small', 'binary', 'none', 'real', 4000),
    'B14': ('text', 'small', 'rank', 'none', 'real', 4000),
    'B15': ('text', 'small', 'augment', 'none', 'real', 4000),
    'B16': ('click', 'small', 'raw', 'none', 'real', 4000),
    'B17': ('click', 'small', 'binary', 'none', 'real', 4000),
    'B18': ('click', 'small', 'rank', 'none', 'real', 4000),
    'B19': ('click', 'small', 'augment', 'none', 'real', 4000),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def run(registry, inventory, output):
    registry, inventory, output = [Path(p).resolve() for p in (registry, inventory, output)]
    require(not output.exists(), 'Refusing to overwrite an audit')
    hashes = {str(registry): sha(registry), str(inventory): sha(inventory), str(Path(__file__).resolve()): sha(__file__)}
    current_data = ROOT / 'src/srepair/model/data.py'
    require(sha(current_data) == DATA_PY, 'Current model data/transform implementation differs')
    hashes[str(current_data)] = DATA_PY
    rows, proof = load(registry), load(inventory)
    require(len(rows) == 57 and len({(r['arm'], r['seed']) for r in rows}) == 57, 'Expected 57 unique arm/seed rows')
    require({r['arm'] for r in rows} == set(SPEC) and all(
        {r['seed'] for r in rows if r['arm'] == arm} == {0, 1, 2} for arm in SPEC), 'Expected 19 arms with three seeds each')
    require(len({r['checkpoint_sha256'] for r in rows}) == 57, 'Serialized checkpoint SHAs must be distinct')
    by_sha = {}
    for original in proof['runs']:
        by_sha.setdefault(original['original_checkpoint_sha256'], []).append(original)
    mapping, configs, raw_states = [], {}, {}
    for row in rows:
        arm, seed = row['arm'], row['seed']
        prefix = f'{arm}/seed{seed}: '
        matches = by_sha.get(row['checkpoint_sha256'], [])
        require(len(matches) == 1, prefix + 'Missing or ambiguous original model artifact')
        original = matches[0]
        cp = Path(original['original_checkpoint'])
        names = ['checkpoint.pt', 'config.json', 'audit.json', 'results.json']
        files = {n: cp.with_name(n) for n in names}
        digests = {n: sha(p) for n, p in files.items()}
        require(digests['checkpoint.pt'] == row['checkpoint_sha256'], prefix + 'Checkpoint bytes differ')
        cfg, audit, result = [load(files[n]) for n in names[1:]]
        canonical_cfg_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        require(canonical_cfg_sha == original['checkpoint_config_sha256'] and
                digests['audit.json'] == original['training_audit_sha256'], prefix + 'Original configuration or audit changed')
        state = torch.load(cp, map_location='cpu', weights_only=True)
        require(state.get('format_version') == 1 and state['config'] == cfg, prefix + 'Checkpoint config differs from saved JSON')
        require(tuple(cfg[k] for k in ('protocol', 'backbone', 'representation', 'dino', 'source', 'steps')) == SPEC[arm], prefix + 'Wrong arm configuration')
        require(cfg['head'] == 'direct' and bool(cfg['parameter_matched']) == (arm == 'B05'), prefix + 'Wrong head or capacity control')
        require(cfg['seed'] == row['seed'] and cfg['protocol'] == row['protocol'], prefix + 'Seed/protocol differs')
        require(cfg['transforms'] == row['transforms'] == (NINE if arm in E1 else ['identity']), prefix + 'Condition list differs')
        require(cfg['binary_threshold'] == row['binary_threshold'] == 0.5, prefix + 'Input-binary threshold differs')
        require(result['status'] == 'complete' and audit['working_tree_dirty'] is False and audit['test_arrays_read'] is False,
                prefix + 'Incomplete, dirty or test-exposed training record')
        require(row['steps'] == cfg['steps'] == row['updates_trained'] == audit['updates'] == state['steps_completed'], prefix + 'Update count differs')
        require(row['training_commit'] == audit['commit'], prefix + 'Training commit differs')
        require(row['output_threshold'] == result['output_threshold'] == state['output_threshold'] == original['frozen_output_threshold'], prefix + 'Frozen output threshold differs')
        for key in ('manifest_sha256', 'train_ids_sha256'):
            require(row[key] == audit[key] == state[key], prefix + key + ' differs')
        require(row['manifest_sha256'] == MANIFEST and row['data_py_sha256'] == audit['model_code_sha256']['data.py'] == DATA_PY,
                prefix + 'Manifest or E1 implementation differs')
        expected_n = 74 if arm in ('B09', 'B11') else 145 if arm in ('B10', 'B12') else 290
        require(len(audit['train_ids']) == expected_n and len(set(audit['train_ids'])) == expected_n and
                len(audit['val_ids']) == 55 and not set(audit['train_ids']) & set(audit['val_ids']), prefix + 'Training subset identity/count differs')
        sim = audit.get('simulator') or {}
        require(sim.get('calibration_sha256') == CALIBRATION, prefix + 'Simulator release identity differs')
        require(row['simulator_calibration_sha256'] == (CALIBRATION if cfg['source'] == 'sim' else None), prefix + 'Registered simulator provenance differs')
        pca_path = None
        if cfg['dino'] != 'none':
            pca_path = cp.with_name('pca.npz')
            pca_json = cp.with_name('pca.json')
            meta = load(pca_json)
            require(sha(pca_path) == row['pca_sha256'] == state['pca_sha256'], prefix + 'PCA file bytes differ')
            require(meta['train_ids_sha256'] == row['train_ids_sha256'], prefix + 'PCA subset differs')
            require(row['dino_feature_scale'] == meta['feature_scale'] == state['dino_feature_scale'], prefix + 'DINO scale differs')
            files.update({'pca.npz': pca_path, 'pca.json': pca_json})
            digests.update({'pca.npz': sha(pca_path), 'pca.json': sha(pca_json)})
            require(all(digests[Path(p).name] == h for p, h in original['original_pca_source_sha256'].items()), prefix + 'Retained PCA provenance changed')
        else:
            require(row['pca_sha256'] is None and state['pca_sha256'] is None and row['dino_feature_scale'] is None and
                    state.get('dino_feature_scale') is None, prefix + 'Unexpected no-DINO PCA/scale')
        hashes.update({str(files[n]): h for n, h in digests.items()})
        configs[(arm, seed)] = cfg
        if arm == 'B03':
            raw_states[seed] = state
        mapping.append({**row, 'local_original_checkpoint': str(cp), 'local_original_pca': str(pca_path) if pca_path else None,
                        'matched_readiness_id': original['id'], 'source_metadata_sha256': digests,
                        'n_train_objects': expected_n, 'checkpoint_loaded_safely': True, 'model_forward_performed': False})
    require(sum(len(r['transforms']) for r in rows) == 249 and sum(r['arm'] in E1 for r in rows) == 24,
            'Expected 249 model-by-condition cells from 24 E1 checkpoints')
    q3 = []
    for real, sim in [('B03', 'B07'), ('B04', 'B08')]:
        for seed in (0, 1, 2):
            a, b = configs[(real, seed)], configs[(sim, seed)]
            differences = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
            require(set(differences) == ({'source', 'output', 'transforms'} if real == 'B03' else {'source', 'output'}), 'Unexpected Q3 configuration difference')
            q3.append({'real_arm': real, 'sim_arm': sim, 'seed': seed, 'all_config_differences': differences,
                       'training_difference_after_excluding_output_and_evaluation_conditions': ['source'], 'common_comparison_condition': 'identity'})
    equality = []
    reference = ROOT.parent / 'selection-repair-yunxiang-e6/data/b_e6_reference_20261125/E2/text/a_no_dino'
    for seed, original in raw_states.items():
        cp = reference / f'seed{seed}/checkpoint.pt'
        other = torch.load(cp, map_location='cpu', weights_only=True)
        require(set(original['model']) == set(other['model']) and all(torch.equal(v, other['model'][k]) for k, v in original['model'].items()), 'Text raw and E2 no-DINO tensors differ')
        require(original['output_threshold'] == other['output_threshold'], 'Equivalent text model threshold differs')
        actual = next(r for r in rows if r['arm'] == 'B03' and r['seed'] == seed)
        h = sha(cp)
        require(actual['checkpoint_sha256'] != h, 'Expected distinct serialized raw/E2 checkpoints')
        hashes[str(cp)] = h
        equality.append({'seed': seed, 'registered_original_e1_raw_sha256': actual['checkpoint_sha256'],
                         'equivalent_e2_checkpoint': str(cp), 'equivalent_e2_sha256': h,
                         'model_tensors_equal': True, 'output_threshold_equal': True, 'serialized_file_hash_equal': False})
    require(all(sha(p) == h for p, h in hashes.items()), 'Input source changed during audit')
    report = {'schema': 'c_b_final57_registry_audit_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'complete': True, 'candidate_registry_only': True, 'formal_team_freeze': False,
              'production_test_arrays_read': False, 'object_arrays_read': False, 'new_inference_performed': False,
              'new_training_performed': False, 'checkpoint_count': 57, 'conditions': 249,
              'e1_checkpoint_count': 24, 'protocol_counts': dict(Counter(r['protocol'] for r in rows)),
              'discrepancies': [], 'mapping': mapping, 'selected_main_mapping': [m for m in mapping if m['arm'] in ('B01', 'B02')],
              'canonical_text_raw_equivalence': equality, 'q3_configuration_comparisons': q3,
              'source_files_rehashed': len(hashes), 'source_sha256': hashes,
              'all_sources_unchanged': True, 'scope': 'Hashes and saved checkpoint/config/audit/result/PCA metadata only; earlier synthetic-forward evidence is referenced, not rerun. No test approval is implied.'}
    output.mkdir(parents=True)
    (output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    (output / 'local_registry_mapping.json').write_text(json.dumps(mapping, indent=2) + '\n')
    (output / 'REPORT.md').write_text('# C audit of B final-57 candidate registry\n\n'
        'Passed: 57 original checkpoint files, 19 arms, 249 checkpoint-condition cells; '
        '30 text and 27 click checkpoints. All metadata, frozen thresholds, PCA bytes/scales, '
        'subsets, source commits and E1 condition lists match the supplied artifacts. '
        'All checkpoints were safely loaded, without inference.\n\n'
        'The three registered text E1/raw checkpoints have exactly the E2/no-DINO model tensors '
        'and thresholds, but different serialized checkpoint SHAs; their original E1 SHAs remain canonical.\n\n'
        'Q3 compares identity to identity. Text B03 also retains nine E1 evaluation conditions while B07 '
        'has identity only; after excluding the output location and evaluation-condition list, '
        'training configuration differences are exactly the prompt source. Click B04/B08 differs '
        'only by source and output location.\n\n'
        'This is C artifact acceptance, not the team freeze, a new forward replay, a scientific '
        'test result or approval to open production test. No object arrays were opened.\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry', type=Path, default=ROOT / 'docs/seed_registry_b_models.json')
    p.add_argument('--inventory', type=Path, default=INVENTORY)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    r = run(a.registry, a.inventory, a.output)
    print(json.dumps({k: r[k] for k in ('complete', 'checkpoint_count', 'conditions', 'source_files_rehashed', 'discrepancies', 'production_test_arrays_read')}))


if __name__ == '__main__':
    main()
