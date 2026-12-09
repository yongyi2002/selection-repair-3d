"""Frozen B02 repaired-input probabilities for the revision-4 held-out objects.

Reloads the three frozen B02 click runs (seeds 0 to 2) without any change and
exports unthresholded probabilities, one [targets, 2048] float32 array per
object, in the format of the frozen runs' `val/identity` export. Comparator 4
and both editing networks consume these probabilities; comparators 1 and 3
apply each run's frozen output threshold (0.4/0.3/0.2) themselves. No training,
refitting, threshold choice or scoring happens here.

Model, feature and inference code is the frozen `srepair.model` code, imported
unchanged: `ObjectStore.object`/`features` and `experiment.infer`. Only the
row admission differs, because the held-out package is labeled
`split: edit_holdout` and is not training-ready by design.

Modes:
  rehearse  seen val through the same admission path; every probability array
            must equal the frozen run's `val/identity` export bit for bit, for
            all three seeds and all 55 objects. Any difference is written to
            rehearsal_differences.json and the script exits non-zero.
  holdout   the 60 frozen held-out objects. Refuses unless the frozen list and
            A's input file index have the registered hashes, every file read
            matches that index, and each delivered point file is bound to the
            frozen list's acquisition hash through A's point-identity mapping.
            `gt_mask_instance.npy` is loaded by the unchanged `ObjectStore.object`
            for its shape checks; it is never scored.

Usage (repository root, PYTHONPATH=src, the frozen-study environment):
  python scripts/b_edit/b02_holdout_probabilities.py rehearse --runs RUN0 RUN1 RUN2 \
      --objects SEEN_OBJECTS --manifest bulk500.json --out NEW_DIR
  python scripts/b_edit/b02_holdout_probabilities.py holdout --runs RUN0 RUN1 RUN2 \
      --objects HOLDOUT_OBJECTS --holdout-list frozen_holdout60.json \
      --input-index INPUT_FILES_SHA256.json --point-mapping mapping.json --batch-log NEW_LOG --out NEW_DIR

Both modes first check every frozen numeric module (model, inference, PCA
projection, hashing helpers) against its SHA-256 at freeze-2026-11-28. In holdout
mode the batch log is a new file outside NEW_DIR; its `started` line is flushed
to disk before any held-out file is read, and it ends with `finished` or
`failed`. A failed batch is kept as an incomplete batch and never rerun into the
same log.

Outputs under NEW_DIR (never overwritten): seed<k>/<object>.npy, seed<k>/index.json,
receipt.json and FILES_SHA256.json.
"""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import torch

from srepair.model.configuration import ExperimentConfig
from srepair.model.data import ObjectStore, read_manifest
from srepair.model.experiment import build_model, infer

HOLDOUT_LIST_SHA256 = 'fad4e6ce5232a58fda63024fb15e0bfbef593d6338bac9b9f3b558e0421e8b4c'
HOLDOUT_INPUT_INDEX_SHA256 = 'f340ad8aa924c7fb37a481c592ad14737b991161ce3a206bb9fc7f20f9b547a7'
# A's point-identity correspondence (2026-11-29): the frozen list's points_sha256 is the
# acquisition-stage float64 NPY file; the delivered points.npy is that same ordered array cast
# to float32, authenticated by the input index. The two are distinct file identities.
HOLDOUT_POINT_MAPPING_SHA256 = 'cbcfebc29ef26e93869c096266400c9211b1e73c7c54525803c736760d3d022e'
# A's protocol statement (2026-11-29): held-out meta.json has no prompt_version field; its
# input_protocol_version 'post_freeze_click_v2_cpu' is the CPU click-v2 input pipeline (SAM
# ViT-H, click coordinates, probability lifting, visibility-count normalization), compatible in
# meaning with the B02 click-v2 inputs. Not a claim of bitwise equality with the GPU pipeline,
# nor of equivalence for the text protocol. Accepted only on held-out rows, only for click v2.
HOLDOUT_INPUT_PROTOCOL = 'post_freeze_click_v2_cpu'
HOLDOUT_COMPATIBLE_PROMPT_VERSION = 'v2'
HOLDOUT_SPLIT = 'edit_holdout'
# Files ObjectStore.object reads for the click protocol with DINO, evaluation split.
READ_FILES = ('meta.json', 'points.npy', 'feat_vis.npy', 'prompt_vis_click.npy', 'gt_mask_instance.npy',
              'raw_prompt_click_logit.npy', 'dino_feat.npy')
# Every module the frozen numeric path imports (model, inference, PCA projection,
# hashing helpers), with its SHA-256 at tag freeze-2026-11-28. Any difference stops the run.
FROZEN_CODE = {
    'src/srepair/__init__.py': '33fee2ef6d4dd91f43e559b2d902f7655aaefd1b2db10b02feed5bff54ae44ff',
    'src/srepair/model/__init__.py': '8ebc78d523938eaecfc6263e2c4c93189f820f8818d916919a8897a8dad30d7d',
    'src/srepair/model/configuration.py': '2dd61e25e0dfd84626709b99802bc47225b6df14e5cb182998e6b1e824794bed',
    'src/srepair/model/data.py': 'dedc98525d128a078064340d8930bd7faf93ec70795cfbd29bc3dd0ed05b2828',
    'src/srepair/model/experiment.py': '7e9559aeb920cd7b37cf854504e29883aedb77a660912fb4eeea35d07700d320',
    'src/srepair/model/networks.py': 'eb7470a7ed3776650e8bc60c81ee56db5e0722e4c9b7adfdbbb86b1a99bfc29e',
    'src/srepair/model/pointnet2.py': '1894b7406d619f85df2dede1d69085e3eb6f6651f991451141412633e9992bce',
    'src/srepair/model/representations.py': 'ea8be955639bfad1297fcc7f5f150539f8e1654c1327878bc65f68efbfca4ede',
    'src/srepair/preprocess/__init__.py': 'f10024a5d58ead4f8eafa474e4370d657825a711075bf8be78049372159d9f83',
    'src/srepair/preprocess/dino_pca.py': '6c726b79a419bda6089dfe2e10d75071975ce72b57026455745938c9e842752a',
    'src/srepair/preprocess/e7_subsets.py': '9e08f0a2c515724ce785c6c126e593034af2fe6cfcfe43803129f410025c5b3c',
}
SEEN_VAL_OBJECTS = 55
LABEL = ('Frozen B02 repaired-input probabilities (unthresholded), seeds 0 to 2, '
         'exported by B for the revision-4 editing evaluation.')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


class AdmittedStore(ObjectStore):
    """ObjectStore over an explicit, already validated row set.

    Replicates ObjectStore.__init__ for evaluation rows (click protocol), except
    that the split label may be the held-out label and the dataset-level
    training_ready flags are not required. object() and features() are inherited.
    """
    def __init__(self, config, rows, split_label, pca):
        self.config, self.root, self.split, self.pca = config, Path(config.objects), split_label, pca
        self.rows = {r['object_id']: r for r in rows}
        self.metadata, self.targets, self.hashes, self._cache = {}, {}, {}, {}
        self.protocol = config.protocol
        if self.protocol != 'click':
            raise ValueError('B02 is the click protocol')
        for oid, row in self.rows.items():
            path = self.root / oid / 'meta.json'
            meta = json.loads(path.read_text())
            if any(meta[k] != row[k] for k in ('object_id', 'category', 'split', 'seen')) or meta['split'] != split_label:
                raise ValueError(f'Row/meta mismatch for {oid}')
            if split_label == HOLDOUT_SPLIT:
                # Explicit adaptation, recorded in the receipt: the held-out schema names its
                # input protocol instead of a prompt version.
                if ('prompt_version' in meta or meta.get('input_protocol_version') != HOLDOUT_INPUT_PROTOCOL
                        or config.prompt_version != HOLDOUT_COMPATIBLE_PROMPT_VERSION):
                    raise ValueError(f'Held-out input protocol mismatch for {oid}; expected input_protocol_version '
                                     f'{HOLDOUT_INPUT_PROTOCOL!r} and no prompt_version, for a click '
                                     f'{HOLDOUT_COMPATIBLE_PROMPT_VERSION} model')
            elif meta.get('prompt_version') != config.prompt_version:
                raise ValueError(f'Prompt version mismatch for {oid}; expected {config.prompt_version}')
            if not meta.get('instance_targets'):
                raise ValueError(f'No instance_targets for {oid}')
            self.hashes[f'{oid}/meta.json'] = sha(path)
            self.metadata[oid] = meta
            self.targets[oid] = list(range(len(meta['instance_targets'])))
        self.ids = sorted(self.rows)
        self.simulator = None


def load_run(run, seed, registry, objects, out):
    """Frozen B02 run: registered checkpoint, PCA and scale, as predict.py checks them."""
    run = Path(run)
    entry = next(r for r in registry if r['arm'] == 'B02' and r['seed'] == seed)
    ckpt = run / 'checkpoint.pt'
    if sha(ckpt) != entry['checkpoint_sha256']:
        raise ValueError(f'B02 seed {seed}: checkpoint is not the registered one')
    state = torch.load(ckpt, map_location='cpu', weights_only=True)
    if state.get('format_version') != 1:
        raise ValueError('Use a checkpoint from the unified B training entry')
    config = ExperimentConfig(**state['config'])
    if config.seed != seed or config.protocol != 'click':
        raise ValueError(f'{run} is not B02 click seed {seed}')
    cfg = replace(config, objects=str(objects), output=str(out), device='cpu').resolved()
    pca_file = run / 'pca.npz'
    if sha(pca_file) != state['pca_sha256'] or state['pca_sha256'] != entry['pca_sha256']:
        raise ValueError('Checkpoint PCA hash mismatch')
    audit = load(pca_file.with_suffix('.json'))
    if audit['train_ids_sha256'] != state['train_ids_sha256']:
        raise ValueError('Checkpoint PCA training subset mismatch')
    scale = state.get('dino_feature_scale')
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or not np.isfinite(scale) or scale <= 0 or scale != audit.get('feature_scale'):
        raise ValueError('DINO feature scale is missing, invalid or differs from the PCA audit')
    with np.load(pca_file, allow_pickle=False) as v:
        pca = v['mean'].copy(), v['components'].copy(), scale
    model = build_model(cfg)
    model.load_state_dict(state['model'], strict=True)
    torch.set_num_threads(cfg.threads)
    info = {'run': str(run), 'checkpoint_sha256': entry['checkpoint_sha256'], 'pca_sha256': state['pca_sha256'],
            'dino_feature_scale': scale, 'output_threshold': state['output_threshold'],
            'registered_output_threshold': entry['output_threshold'], 'threads': cfg.threads,
            'training_commit': entry['training_commit']}
    if state['output_threshold'] != entry['output_threshold']:
        raise ValueError('Output threshold differs from the registry')
    return cfg, model, pca, info


def rows_for(mode, a):
    if mode == 'rehearse':
        return [r for r in read_manifest(a.manifest) if r['split'] == 'val' and r['seen']], 'val'
    if sha(a.holdout_list) != HOLDOUT_LIST_SHA256:
        sys.exit('FAILED: held-out list is not the frozen one')
    if sha(a.input_index) != HOLDOUT_INPUT_INDEX_SHA256:
        sys.exit("FAILED: input file index is not A's registered one")
    if sha(a.point_mapping) != HOLDOUT_POINT_MAPPING_SHA256:
        sys.exit("FAILED: point-identity mapping is not A's registered one")
    listing = load(a.holdout_list)
    frozen = listing['objects']
    index = load(a.input_index)
    mapping = load(a.point_mapping)
    root = Path(a.objects)
    if (mapping.get('frozen_list_sha256') != HOLDOUT_LIST_SHA256 or mapping.get('input_index_file_sha256') !=
            HOLDOUT_INPUT_INDEX_SHA256 or mapping.get('all_passed') is not True or mapping.get('count') != len(frozen)
            or listing.get('count') != len(frozen)):
        sys.exit('FAILED: point-identity mapping is not bound to the frozen list and input index')
    points = {o['object_id']: o for o in mapping.get('objects', [])}
    if set(points) != {o['object_id'] for o in frozen} or len(points) != len(mapping.get('objects', [])):
        sys.exit('FAILED: point-identity mapping does not cover exactly the frozen objects')
    for obj in frozen:
        oid = obj['object_id']
        for name in READ_FILES:
            if not (root / oid / name).is_file() or f'objects/{oid}/{name}' not in index:
                sys.exit(f'FAILED: {oid}/{name} is missing from the objects folder or the input index')
            if sha(root / oid / name) != index[f'objects/{oid}/{name}']:
                sys.exit(f'FAILED: {oid}/{name} differs from the input index')
        # Two identities, bound through A's mapping: acquisition (float64, frozen list) and
        # delivered (float32 points.npy, input index, and the actual file).
        m = points[oid]
        acquisition_ok = obj['points_sha256'] == m.get('frozen_points_sha256') == m.get('acquisition_npy_sha256')
        delivered = sha(root / oid / 'points.npy')
        delivered_ok = (delivered == index[f'objects/{oid}/points.npy'] == m.get('input_index_sha256')
                        == m.get('delivered_npy_sha256') == m.get('float32_npy_reserialization_sha256'))
        form_ok = (m.get('acquisition_dtype') == 'float64' and m.get('delivered_dtype') == 'float32'
                   and m.get('shape') == [2048, 3] and m.get('same_point_order_after_float32_cast') is True)
        if not (acquisition_ok and delivered_ok and form_ok):
            sys.exit(f'FAILED: {oid}/points.npy is not bound to the frozen list through the point-identity mapping')
        a.point_identities[oid] = {'acquisition_float64_sha256': obj['points_sha256'], 'delivered_float32_sha256': delivered}
    rows = []
    for obj in frozen:
        meta = load(root / obj['object_id'] / 'meta.json')
        if meta['category'] != obj['category'] or meta['split'] != HOLDOUT_SPLIT or meta['seen'] is not True:
            sys.exit(f'FAILED: {obj["object_id"]} meta differs from the frozen list')
        rows.append({k: meta[k] for k in ('object_id', 'category', 'split', 'seen')})
    return rows, HOLDOUT_SPLIT


def log_event(path, event, **fields):
    """Append one JSON line to the batch log and flush it to disk."""
    with open(path, 'a') as f:
        f.write(json.dumps({'event': event, 'utc': datetime.now(timezone.utc).isoformat(), **fields}) + '\n')
        f.flush()
        os.fsync(f.fileno())


def git_state(repo):
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, cwd=repo).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True, cwd=repo).strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = 'unknown', True
    return commit, dirty


def export(a, repo, registry, code):
    rows, split_label = rows_for(a.mode, a)
    if a.mode == 'rehearse' and len(rows) != SEEN_VAL_OBJECTS:
        sys.exit(f'FAILED: {len(rows)} seen-val rows, expected {SEEN_VAL_OBJECTS}')
    if a.mode == 'holdout' and len(rows) != load(a.holdout_list)['count']:
        sys.exit('FAILED: row count differs from the frozen list count')
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    seeds, total_targets, differences = {}, 0, {}
    for seed, run in enumerate(a.runs):
        cfg, model, pca, info = load_run(run, seed, registry, a.objects.resolve(), out)
        store = AdmittedStore(cfg, rows, split_label, pca)
        probabilities, _ = infer(model, store)
        folder = out / f'seed{seed}'
        folder.mkdir()
        objects = {}
        for oid in store.ids:
            np.save(folder / f'{oid}.npy', probabilities[oid], allow_pickle=False)
            objects[oid] = {'category': store.rows[oid]['category'], 'shape': list(probabilities[oid].shape),
                            'targets': store.metadata[oid]['instance_targets'], 'sha256': sha(folder / f'{oid}.npy')}
        (folder / 'index.json').write_text(json.dumps(
            {'label': LABEL, 'format_version': 1, 'dtype': 'float32', 'values': 'probabilities in [0,1], not thresholded',
             'row_order': 'meta.json/instance_targets', 'point_order': 'points.npy', 'split': split_label,
             'output_threshold_for_hard_masks': info['output_threshold'], 'objects': objects}, indent=1) + '\n')
        if a.mode == 'holdout':
            index = load(a.input_index)
            read_ok = all(index.get(f'objects/{k}') == v for k, v in store.hashes.items())
            info['all_read_files_match_input_index'] = read_ok
            if not read_ok:
                sys.exit('FAILED: a file read during inference differs from the input index')
        else:
            frozen_dir = Path(run) / 'val' / 'identity'
            frozen_ids = sorted(f.stem for f in frozen_dir.glob('*.npy'))
            diff = {}
            for oid in store.ids:
                if not (frozen_dir / f'{oid}.npy').is_file():
                    diff[oid] = {'frozen_export_missing': True}
                    continue
                mine, ref = probabilities[oid], np.load(frozen_dir / f'{oid}.npy', allow_pickle=False)
                if ref.dtype != mine.dtype or ref.shape != mine.shape:
                    diff[oid] = {'dtype_or_shape': [str(ref.dtype), list(ref.shape), str(mine.dtype), list(mine.shape)]}
                elif ref.tobytes() != mine.tobytes():
                    d = np.abs(ref.astype(np.float64) - mine.astype(np.float64))
                    diff[oid] = {'max_abs_difference': float(d.max()), 'values_not_bitwise': int((ref != mine).sum())}
            covered = frozen_ids == store.ids
            info['covers_all_frozen_val_objects'] = covered
            info['bitwise_equal_to_frozen_val_identity'] = covered and not diff
            if diff or not covered:
                differences[f'seed{seed}'] = {'objects': diff, 'missing_from_export': sorted(set(frozen_ids) - set(store.ids)),
                                              'extra_in_export': sorted(set(store.ids) - set(frozen_ids))}
        info.update(objects=len(store.ids), targets=sum(len(t) for t in store.targets.values()),
                    files_read_sha256=store.hashes)
        total_targets = info['targets']
        seeds[f'seed{seed}'] = info
        print(json.dumps({k: v for k, v in info.items() if k != 'files_read_sha256'}), flush=True)
    commit, dirty = git_state(repo)
    passed = a.mode == 'holdout' or (len(seeds) == 3 and not differences)
    receipt = {'label': LABEL, 'mode': a.mode, 'split': split_label, 'started_utc': started,
               'finished_utc': datetime.now(timezone.utc).isoformat(), 'commit': commit, 'working_tree_dirty': dirty,
               'script_sha256': sha(Path(__file__)), 'frozen_code_sha256': code, 'frozen_code_checked': True,
               'holdout_list_sha256': sha(a.holdout_list) if a.holdout_list else None,
               'input_index_sha256': sha(a.input_index) if a.input_index else None,
               'point_mapping_sha256': sha(a.point_mapping) if a.point_mapping else None,
               'point_identities': a.point_identities or None,
               'input_protocol_adaptation': ({'meta_field': 'input_protocol_version', 'accepted': HOLDOUT_INPUT_PROTOCOL,
                                              'as_compatible_with_prompt_version': HOLDOUT_COMPATIBLE_PROMPT_VERSION,
                                              'scope': 'click v2 inputs; not bitwise equal to the GPU pipeline'}
                                             if a.mode == 'holdout' else None),
               'manifest_sha256': sha(a.manifest) if a.manifest else None,
               'objects': len(rows), 'targets': total_targets, 'seeds': seeds,
               'rehearsal_passed': passed if a.mode == 'rehearse' else None,
               'scored': False, 'thresholds_applied': False, 'training_or_refitting': False,
               'host': {'platform': platform.platform(), 'machine': platform.machine(),
                        'python': platform.python_version(), 'processor': platform.processor()},
               'versions': {'torch': torch.__version__, 'numpy': np.__version__}}
    if differences:
        (out / 'rehearsal_differences.json').write_text(json.dumps(differences, indent=1) + '\n')
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=1) + '\n')
    hashes = {str(f.relative_to(out)): sha(f) for f in sorted(out.rglob('*')) if f.is_file()}
    (out / 'FILES_SHA256.json').write_text(json.dumps(hashes, indent=1) + '\n')
    if not passed:
        sys.exit(f'FAILED: rehearsal differs from the frozen val/identity exports; see {out / "rehearsal_differences.json"}')
    print(json.dumps({'done': True, 'mode': a.mode, 'objects': len(rows), 'targets': total_targets,
                      **({'bitwise': {s: v['bitwise_equal_to_frozen_val_identity'] for s, v in seeds.items()}}
                         if a.mode == 'rehearse' else {})}, indent=1))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['rehearse', 'holdout'])
    p.add_argument('--runs', type=Path, nargs=3, required=True)
    p.add_argument('--objects', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--manifest', type=Path, help='rehearse: the frozen bulk500.json')
    p.add_argument('--holdout-list', type=Path, help="holdout: A's frozen_holdout60.json")
    p.add_argument('--input-index', type=Path, help="holdout: A's INPUT_FILES_SHA256.json")
    p.add_argument('--point-mapping', type=Path, help="holdout: A's point-identity mapping.json")
    p.add_argument('--batch-log', type=Path, help='holdout: a new log file outside --out, written before any held-out read')
    a = p.parse_args()
    a.point_identities = {}
    if a.mode == 'rehearse' and not a.manifest:
        p.error('rehearse needs --manifest')
    if a.mode == 'holdout' and not (a.holdout_list and a.input_index and a.point_mapping and a.batch_log):
        p.error('holdout needs --holdout-list, --input-index, --point-mapping and --batch-log')
    repo = Path(__file__).resolve().parents[2]
    code = {name: sha(repo / name) for name in FROZEN_CODE}
    changed = sorted(n for n, h in code.items() if h != FROZEN_CODE[n])
    if changed:
        sys.exit(f'FAILED: frozen numeric code differs from freeze-2026-11-28: {changed}')
    registry = load(repo / 'docs' / 'seed_registry_b_models.json')
    if code['src/srepair/model/data.py'] != next(r for r in registry if r['arm'] == 'B02')['data_py_sha256']:
        sys.exit('FAILED: srepair/model/data.py differs from the frozen B02 registration')
    if a.mode == 'rehearse':
        export(a, repo, registry, code)
        return
    log = a.batch_log.resolve()
    if log.exists():
        sys.exit(f'FAILED: {log} exists; a held-out batch is never rerun into an existing log')
    if a.out.resolve() == log.parent or a.out.resolve() in log.parents:
        sys.exit('FAILED: the batch log must be outside --out')
    commit, dirty = git_state(repo)
    log_event(log, 'started', commit=commit, working_tree_dirty=dirty, script_sha256=sha(Path(__file__)),
              argv=sys.argv, frozen_code_sha256=code)
    try:
        out = export(a, repo, registry, code)
    except BaseException as e:  # includes sys.exit; the batch stays incomplete and is not retried
        log_event(log, 'failed', error=repr(e), note='incomplete batch; outputs kept as is; no automatic rerun')
        raise
    log_event(log, 'finished', receipt_sha256=sha(out / 'receipt.json'),
              files_index_sha256=sha(out / 'FILES_SHA256.json'))


if __name__ == '__main__':
    main()
