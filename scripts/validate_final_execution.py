#!/usr/bin/env python3
"""Validate the signed final execution registry without opening object arrays.

Production callers validate the tag and both rehearsal receipts before input
discovery. This module never creates tags, logs test intent, or starts inference.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TAG = 'freeze-2026-11-28'
BRANCH = 'yunxiang/c-final-integration-20261126'
FROZEN = 'a26fa6243d6c7b1b7a68058af06c9a1f37e67554'
SHA = re.compile(r'[0-9a-f]{64}')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def resolve(path):
    p = Path(path)
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True,
                                   stderr=subprocess.PIPE).strip()


def bound(record):
    require(set(record) == {'path', 'sha256'} and SHA.fullmatch(record['sha256']),
            'Incomplete file binding')
    p = resolve(record['path'])
    require(p.is_file() and sha(p) == record['sha256'], 'Frozen file changed: ' + str(p))
    return read(p)


def validate(config_or_path, require_tag=True):
    path = resolve(config_or_path) if isinstance(config_or_path, (str, Path)) else None
    cfg = read(path) if path else copy.deepcopy(config_or_path)
    if require_tag:
        approved_path = ROOT / 'configs/final_test/execution.json'
        require(cfg == read(approved_path), 'Production must use the tracked final execution configuration')
        path = approved_path
        try:
            tagged_bytes = subprocess.check_output(['git', '-C', str(ROOT), 'show',
                'HEAD:configs/final_test/execution.json'], stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as exc:
            raise ValueError('Final execution registry is not in the checked-out commit') from exc
        require(path.read_bytes() == tagged_bytes, 'Execution configuration differs from checked-out commit')
    require(cfg['schema'] == 'srepair_final_execution_v1' and cfg['status'] == 'frozen',
            'Signed final execution configuration required')
    require(cfg['canonical_branch'] == BRANCH and cfg['execution_tag'] == TAG
            and cfg['frozen_status_commit'] == FROZEN, 'Unapproved branch, tag or confirmation')
    require(set(cfg['team_confirmation']) == {'A', 'B', 'C'} and all(
        v['confirmed'] is True and v['record_commit'] == FROZEN
        for v in cfg['team_confirmation'].values()), 'Three-role confirmation is missing')
    require(cfg['threshold_pca_or_training_changes_allowed'] is False
            and cfg['production_requires_complete_synthetic_and_val_gates'] is True,
            'Retuning or rehearsal bypass is forbidden')
    require(cfg['inventory'] == {'checkpoints': 57, 'condition_cells': 249, 'e1_checkpoints': 24,
                                'baseline_settings': 6, 'e5_tasks': 12}, 'Inventory changed')
    rows = bound(cfg['registry'])
    mapping = bound(cfg['local_mapping'])
    require(len(rows) == len(mapping) == 57 and len({r['arm'] for r in rows}) == 19
            and len({r['checkpoint_sha256'] for r in rows}) == 57
            and sum(len(r['transforms']) for r in rows) == 249
            and sum(len(r['transforms']) == 9 for r in rows) == 24,
            'Registered checkpoint/condition coverage changed')
    require({(r['arm'], r['seed'], r['checkpoint_sha256']) for r in mapping}
            == {(r['arm'], r['seed'], r['checkpoint_sha256']) for r in rows},
            'Local original-file mapping differs from registry')
    for arm in {r['arm'] for r in rows}:
        require(sorted(r['seed'] for r in rows if r['arm'] == arm) == [0, 1, 2],
                'Missing or duplicated training seed')
    baseline = bound(cfg['baseline'])
    require(cfg['baseline']['sha256'] == '84a320ecb200f92cece18068697c4f9ac454f899f207ae83185f8b08df389200',
            'Approved baseline parameter snapshot changed')
    thresholds = {(r['protocol'], r['method']): r['output_threshold'] for r in baseline['settings']}
    require(thresholds == {('text', 'raw'): .5, ('text', 'smooth16'): .5,
                           ('text', 'pointsam_mask'): .5, ('click', 'raw'): .1,
                           ('click', 'smooth16'): .3, ('click', 'pointsam_mask'): .7},
            'Baseline thresholds changed')
    e5 = bound(cfg['e5'])
    require(e5['status'] == 'frozen' and e5['frozen_tag'] == TAG
            and e5['test_access_authorized'] is True
            and e5['baseline_candidate_sha256'] == cfg['baseline']['sha256'],
            'E5 authorization or baseline binding changed')
    module_spec = importlib.util.spec_from_file_location('final_e5_validation', ROOT / 'scripts/validate_c_e5_candidate.py')
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    module.validate(e5)
    selected = e5['selected_main_checkpoints']
    for protocol, arm in [('text', 'B01'), ('click', 'B02')]:
        require(selected[protocol] == {str(r['seed']): {
            'checkpoint_sha256': r['checkpoint_sha256'], 'output_threshold': r['output_threshold']}
            for r in rows if r['arm'] == arm}, 'Signed main checkpoint set changed')
    dataset = cfg['dataset']
    require(dataset['split_counts'] == {'train': 290, 'val': 55, 'test': 155,
                                       'test_seen': 55, 'test_unseen': 100}, 'Split counts changed')
    for name in ('manifest', 'verified_hashes', 'calibration'):
        require(sha(dataset[name + '_path']) == dataset[name + '_sha256'],
                'Dataset metadata changed: ' + name)
    require(dataset['verified_hashes_sha256'] == 'c0a286042e0a509fe9498177048e9c2395593e9219e31415150301ab1061b685'
            and dataset['calibration_sha256'] == '629079c179477bd4ac530475f82e9b5288151de664cb534ebc889dd487d30471',
            'Approved data release or simulator changed')
    require(dataset['manifest_sha256'] == '70121e9222201eb76cdb7e464b6a202d841cb58b6e7f95564aa7cd420b0c788b'
            and all(r['manifest_sha256'] == dataset['manifest_sha256'] for r in rows),
            'Original training/test manifest identity changed')
    runtime = cfg['runtime']
    require(runtime['threads'] == 4 and runtime['device'] == 'cpu'
            and runtime['bootstrap_resamples'] == 5000 and runtime['bootstrap_seed'] == 20261125,
            'Registered runtime/statistics settings changed')
    sources = cfg['source_sha256']
    if require_tag:
        require(cfg['runtime_registration_complete'] is True and sources,
                'Runtime source registration is incomplete')
    for p, digest in sources.items():
        require(SHA.fullmatch(digest) and sha(resolve(p)) == digest, 'Frozen runtime source changed: ' + p)
    confirmation = git('show', FROZEN + ':docs/decisions.md')
    require('Final configurations and test arm list (frozen)' in confirmation
            and 'Status. Frozen on 2026-11-26' in confirmation, 'Official frozen decision is unavailable')
    head = git('rev-parse', 'HEAD')
    tag_commit = None
    tag_object = None
    if require_tag:
        tag_commit = git('rev-parse', TAG + '^{commit}')
        tag_object = git('rev-parse', TAG)
        require(head == tag_commit, 'Execution HEAD differs from immutable freeze tag')
        subprocess.check_call(['git', '-C', str(ROOT), 'merge-base', '--is-ancestor', FROZEN, head],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        require('Final configurations and test arm list (frozen)' in (ROOT / 'docs/decisions.md').read_text(),
                'Tagged tree does not contain official freeze')
    cfg.update(execution_commit=head, tag_commit=tag_commit, tag_object_sha=tag_object,
               config_sha256=sha(path) if path else None)
    return cfg


def check_gates(path, execution_config_path, execution_commit):
    """Admit production only after hash-bound complete synthetic and val runs."""
    cfg = validate(execution_config_path, require_tag=True)
    require(cfg['execution_commit'] == execution_commit, 'Gate caller execution commit differs')
    gates = read(path)
    require(gates['schema'] == 'srepair_final_rehearsal_gates_v1'
            and gates['execution_tag'] == TAG and gates['execution_commit'] == execution_commit
            and gates['execution_config_sha256'] == cfg['config_sha256'], 'Rehearsal gates use a different freeze')
    for mode in ('synthetic', 'val'):
        stage = gates[mode]
        require(stage['complete'] is True, 'Rehearsal stage incomplete: ' + mode)
        native = bound(stage['native_summary'])
        downstream = bound(stage['downstream_summary'])
        for result in (native, downstream):
            require(result['complete'] is True and result['mode'] == mode
                    and result['execution_tag'] == TAG and result['execution_commit'] == execution_commit
                    and result['execution_config_sha256'] == cfg['config_sha256'],
                    'Rehearsal summary is incomplete or belongs to another execution')
        require(native['checkpoint_count'] == 57 and native['condition_cells'] == 249,
                'Rehearsal did not cover all registered models/conditions')
        require(downstream['task_count'] == 12, 'Rehearsal did not cover main models and baselines')
        if mode == 'val':
            comparison = native['reference_comparison']
            require(comparison['all_match'] is True and comparison['max_absolute_metric_error'] <= 1e-10,
                    'Full validation replay differs from the original fixed-threshold results')
    return gates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/final_test/execution.json')
    parser.add_argument('--pre-tag', action='store_true', help='Metadata/source preparation only; cannot authorize production')
    args = parser.parse_args()
    result = validate(args.config, require_tag=not args.pre_tag)
    print(json.dumps({k: result[k] for k in ('status', 'execution_tag', 'execution_commit', 'tag_commit', 'config_sha256')}))


if __name__ == '__main__':
    main()
