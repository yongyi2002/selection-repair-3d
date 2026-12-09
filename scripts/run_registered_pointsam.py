#!/usr/bin/env python3
"""Run only the registered text-mask and exact-click Point-SAM baselines.

Reuses frozen RGB, normalization, adapter, backend and interchange helpers.
No top-k adapter is executed, exported or scored. Production input access is
admitted only after the immutable execution tag and both rehearsal gates pass.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from srepair.baselines.pointsam_adapter import PointSamAdapter
from srepair.baselines.pointsam_backend import OfficialPointSamBackend
from srepair.baselines.pointsam_predict import (lifted_rgb, logits_to_probability,
                                              train_pilot_folders, test_manifest)
from srepair.eval import run_log
from srepair.eval.predictions import write_prediction, file_sha256
from srepair.eval.test_access import log_test_access, require_test_access


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def execution_api():
    spec = importlib.util.spec_from_file_location('pointsam_execution_validator', ROOT / 'scripts/validate_final_execution.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


@contextmanager
def tagged_log(provenance):
    original = run_log.log_test_run
    def wrapped(reason, config, extra=None, *, log_path=None):
        return original(reason, config, {**dict(extra or {}), **provenance}, log_path=log_path)
    run_log.log_test_run = wrapped
    try:
        yield
    finally:
        run_log.log_test_run = original


def predict_object(folder, out, backend, *, split, bundle_root, test_access=None):
    """Frozen operations with the unregistered text-topk branch removed."""
    folder, out = Path(folder), Path(out)
    require(split in ('val', 'test'), 'Registered Point-SAM accepts val/test only')
    if split == 'test':
        require_test_access(folder.parent, test_access)
    started = time.perf_counter(); meta = read(folder / 'meta.json')
    require(meta.get('split') == split and type(meta.get('seen')) is bool
            and (split == 'test' or meta['seen']), 'Wrong requested split or seen-val eligibility')
    if split == 'test':
        test_access.validate_meta(meta)
    points = np.load(folder / 'points.npy', allow_pickle=False)
    clicks = read(folder / 'clicks.json')
    rgb, rgb_record = lifted_rgb(folder, points)
    adapter = PointSamAdapter(backend); encode_started = time.perf_counter()
    adapter.set_pointcloud(points, rgb); encode_seconds = time.perf_counter() - encode_started
    raw = np.load(folder / 'raw_prompt_text_logit.npy', allow_pickle=False)
    vis = np.load(folder / 'feat_vis.npy', allow_pickle=False)
    require(raw.shape == (len(meta['set_targets']), len(points)), 'Text target order/shape mismatch')
    text, text_records = [], []
    for i, target in enumerate(meta['set_targets']):
        logits, record = adapter.text(raw[i], vis, mode='mask')
        text.append(logits); text_records.append({'name': target['name'], **record})
    click, click_records = [], []
    for target in meta['instance_targets']:
        logits, record = adapter.click(clicks, target['instance_id'])
        click.append(logits); click_records.append({'instance_id': target['instance_id'], **record})
    arrays = {'text_mask_logits.npy': np.asarray(text, np.float32),
              'click_logits.npy': np.asarray(click, np.float32)}
    out.mkdir(parents=True, exist_ok=False)
    for name, array in arrays.items():
        np.save(out / name, array, allow_pickle=False)
    write_prediction(Path(bundle_root) / 'mask/text', folder, 'text', logits_to_probability(arrays['text_mask_logits.npy']))
    write_prediction(Path(bundle_root) / 'mask/click', folder, 'click', logits_to_probability(arrays['click_logits.npy']))
    result = {'object_id': meta['object_id'], 'category': meta['category'], 'split': meta['split'],
              'seen': meta['seen'], 'points': len(points), 'encode_seconds': encode_seconds,
              'seconds': time.perf_counter() - started, 'GT_read': False, 'binary_mask_rule': 'logits > 0',
              'rgb': rgb_record, 'normalization': {'center': adapter.normalization.center.tolist(),
                                                 'scale': adapter.normalization.scale},
              'predictions': {'text_mask': text_records, 'click': click_records},
              'registered_text_mode': 'mask', 'unregistered_adapter_executed': False}
    write(out / 'prediction.json', result)
    return result


def verify_inputs(folder, inventory, *, synthetic):
    """Checksum only the actual GT-free inputs, after access intent is logged."""
    meta = read(folder / 'meta.json'); original = inventory[folder.name]
    if synthetic:
        require(meta.get('synthetic_test') is True and meta.get('synthetic_source_split') == 'val'
                and meta.get('synthetic_source_seen') is True
                and meta.get('source_meta_sha256') == original['meta.json'], 'Synthetic copy provenance differs')
    else:
        require(file_sha256(folder / 'meta.json') == original['meta.json'], 'Object metadata changed')
    names = ['points.npy', 'clicks.json', 'cameras.json', 'visibility_by_view.npy',
             'raw_prompt_text_logit.npy', 'feat_vis.npy', 'raw_prompt_click_logit.npy', 'prompt_vis_click.npy']
    names += [f'rgb/view_{i:02d}.png' for i in range(8)]
    for name in names:
        require(file_sha256(folder / name) == original[name], 'Point-SAM input changed: ' + folder.name + '/' + name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'out', 'source', 'checkpoint', 'execution-config'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--gate-summary', type=Path)
    parser.add_argument('--test-reason')
    parser.add_argument('--run-log', type=Path)
    parser.add_argument('--synthetic-test', action='store_true')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--num-groups', type=int, default=512)
    parser.add_argument('--group-size', type=int, default=64)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--portable', action='store_true')
    args = parser.parse_args(argv)
    api = execution_api(); cfg = api.validate(args.execution_config, require_tag=True)
    synthetic = args.synthetic_test; formal = args.split == 'test' and not synthetic
    require(not synthetic or args.split == 'test', 'Synthetic rehearsal uses the controlled test-shaped interface')
    require(args.limit == 0, 'Registered Point-SAM requires all objects')
    if formal:
        require(args.gate_summary is not None, 'Formal Point-SAM requires both rehearsal gates')
        api.check_gates(args.gate_summary, args.execution_config, cfg['execution_commit'])
    require(args.num_groups == 512 and args.group_size == 64 and args.threads == 4
            and args.device == 'cpu' and args.portable, 'Point-SAM runtime differs from the frozen configuration')
    require(args.source.resolve() == Path(cfg['runtime']['pointsam_source']).resolve()
            and args.checkpoint.resolve() == Path(cfg['runtime']['pointsam_weights']).resolve(), 'Point-SAM source/weight path differs')
    baseline = read(api.resolve(cfg['baseline']['path']))['pointsam']
    checkpoint_sha = file_sha256(args.checkpoint)
    require(checkpoint_sha == baseline['weights_sha256'], 'Official Point-SAM weights changed')
    require(subprocess.check_output(['git', '-C', str(args.source), 'rev-parse', 'HEAD'], text=True).strip()
            == baseline['upstream_commit'] and not subprocess.check_output(
                ['git', '-C', str(args.source), 'status', '--porcelain'], text=True).strip(), 'Official Point-SAM source changed')
    source_rows = read(cfg['dataset']['manifest_path'])['objects']
    if synthetic:
        require(args.manifest is not None and args.run_log is not None, 'Synthetic manifest and isolated log required')
        document = read(args.manifest)
        require(document.get('source_manifest_sha256') == cfg['dataset']['manifest_sha256'], 'Wrong synthetic source manifest')
        registered, manifest_sha = test_manifest(args.manifest, True)
        val_ids = {r['object_id'] for r in source_rows if r['split'] == 'val' and r['seen'] is True}
        require(len(registered) == 2 and set(registered) <= val_ids, 'Synthetic inputs must be two registered seen-val copies')
    else:
        require(args.data.resolve() == Path(cfg['dataset']['objects_path']).resolve(), 'Wrong original dataset root')
        if formal:
            require(args.manifest is not None and args.manifest.resolve() == Path(cfg['dataset']['manifest_path']).resolve(),
                    'Wrong complete production manifest')
            registered, manifest_sha = test_manifest(args.manifest, False)
        else:
            require(args.manifest is None and args.test_reason is None and args.gate_summary is None,
                    'Val does not use production-only flags')
            registered = {r['object_id']: {'category': r['category'], 'seen': r['seen']}
                          for r in source_rows if r['split'] == 'val'}
            manifest_sha = cfg['dataset']['manifest_sha256']
    expected_count = 2 if synthetic else 155 if formal else 55
    require(len(registered) == expected_count, 'Wrong complete Point-SAM population')
    if formal:
        require(sum(r['seen'] for r in registered.values()) == 55, 'Seen/unseen production population differs')
    require(not args.out.exists(), 'Refusing to overwrite Point-SAM evidence')
    mode = 'synthetic' if synthetic else args.split
    provenance = {'execution_tag': cfg['execution_tag'], 'tag_commit': cfg['execution_commit'],
                  'tag_object_sha': cfg.get('tag_object_sha'), 'execution_config_sha256': cfg['config_sha256'],
                  'evaluation_mode': mode, 'registered_adapters_only': True}
    context = {'entry_point': 'scripts/run_registered_pointsam.py', 'split': args.split,
               'objects': str(args.data.resolve()), 'output': str(args.out.resolve()),
               'manifest_sha256': manifest_sha, 'checkpoint_sha256': checkpoint_sha,
               'registered_test_objects': registered, 'registered_text_mode': 'mask', **provenance}
    access = None
    if args.split == 'test':
        with tagged_log(provenance):
            access = log_test_access(args.data, args.test_reason, context, log_path=args.run_log, synthetic=synthetic)
    else:
        run_log.log_test_run('Full seen-val registered Point-SAM replay', context,
                             extra={**provenance, 'synthetic_test': False, 'no_retuning': True},
                             log_path=args.run_log or args.out.parent / 'pointsam_val_log.jsonl')
    folders = train_pilot_folders(args.data, 0, args.split, test_access=access)
    actual = {f.name: {k: read(f / 'meta.json')[k] for k in ('category', 'seen')} for f in folders}
    require(actual == registered, 'Discovered Point-SAM objects/groups differ from the registered split')
    inventory = read(cfg['dataset']['verified_hashes_path'])['objects']
    for folder in folders:
        verify_inputs(folder, inventory, synthetic=synthetic)
    args.out.mkdir(parents=True, exist_ok=False)
    import torch
    torch.manual_seed(0); started = time.perf_counter()
    backend = OfficialPointSamBackend(args.source, args.checkpoint, 'cpu', True, 512, 64, 4)
    config = {**backend.info, 'object_ids': [f.name for f in folders], 'GT_read': False, 'seed': 0,
              'checkpoint_sha256': checkpoint_sha, 'source': str(args.source.resolve()), 'data': str(args.data.resolve()),
              'purpose': 'registered text-mask and exact-click baselines only', 'text_unknown_mask_evidence': 'negative',
              'prediction_bundle': 'predictions/mask/{text,click}', 'registered_text_mode': 'mask',
              'unregistered_adapter_executed': False, 'synthetic_test': synthetic,
              'manifest_sha256': manifest_sha, **provenance}
    if access is not None:
        config['test_log_entry'] = access.entry
    write(args.out / 'config.json', config)
    records = [predict_object(f, args.out / 'objects' / f.name, backend, split=args.split,
                              bundle_root=args.out / 'predictions', test_access=access) for f in folders]
    require(file_sha256(args.checkpoint) == checkpoint_sha, 'Point-SAM weight changed during inference')
    summary = {'completed_objects': len(records), 'seconds': time.perf_counter() - started, 'GT_read': False,
               'text_targets': sum(len(r['predictions']['text_mask']) for r in records),
               'click_targets': sum(len(r['predictions']['click']) for r in records), 'status': 'complete',
               'registered_adapters_only': True, 'unregistered_adapter_executed': False,
               'test_split_executed': args.split == 'test', 'synthetic_test': synthetic,
               'real_test_inputs_read': formal, 'complete_registered_test_split': args.split == 'test',
               'manifest_sha256': manifest_sha,
               'groups': {g: {'completed_objects': sum(r['seen'] is seen for r in records),
                              'text_targets': sum(len(r['predictions']['text_mask']) for r in records if r['seen'] is seen),
                              'click_targets': sum(len(r['predictions']['click']) for r in records if r['seen'] is seen)}
                          for g, seen in (('seen', True), ('unseen', False))}}
    write(args.out / 'summary.json', summary)
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == '__main__':
    main()
