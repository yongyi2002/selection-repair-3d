"""Package train/val-only C E6 payloads, including B's audited DINO main mode.

--b-handoff and --pca select the provisional 4000-step raw+DINO main protocol.
The original B PCA must match its recorded hash; another fitted PCA is refused.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile


OBJECT_FILES = (
    'meta.json', 'points.npy', 'gt_mask_set.npy', 'gt_mask_instance.npy',
    'feat_vis.npy', 'prompt_vis_click.npy', 'raw_prompt_text_logit.npy',
    'raw_prompt_click_logit.npy',
)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main_assets(data, handoff, pca, rows):
    from srepair.eval.e6_development import read_b_main
    from srepair.preprocess.e7_subsets import train_ids_sha256
    refs = read_b_main(handoff)
    if pca is None or {v['pca_sha256'] for v in refs.values() if v['pca_sha256']} != {sha(pca)}:
        raise ValueError('Require B original PCA bytes; do not substitute the A/E7 PCA')
    first = Path(next(iter(refs.values()))['folder'])
    audit = json.loads((first / 'pca.json').read_text())
    train = sorted([r for r in rows if r['split'] == 'train'], key=lambda r:r['object_id'])
    if (audit.get('manifest_sha256') != sha(data/'bulk500.json')
            or audit.get('train_ids_sha256') != train_ids_sha256([r['object_id'] for r in train])):
        raise ValueError('B PCA was not fitted on this complete training split')
    for row in train:
        for key in ('dino_feat', 'feat_vis'):
            if audit.get(key+'_sha256', {}).get(row['object_id']) != sha(data/'objects'/row['object_id']/(key+'.npy')):
                raise ValueError('B PCA training input mismatch: '+row['object_id']+'/'+key)
    files = {'data/pca/full_train.npz': pca, 'data/pca/full_train.json': first/'pca.json'}
    for row in rows:
        oid = row['object_id']
        files[f'data/objects/{oid}/dino_feat.npy'] = data/'objects'/oid/'dino_feat.npy'
        for protocol in ('text', 'click'):
            name = f'sim_prompt_{protocol}.npy'
            files[f'data/objects/{oid}/{name}'] = data/'objects'/oid/name
    for key, ref in refs.items():
        for name in ref['files_sha256']:
            files[f'data/b_main_handoff/{ref["relative_folder"]}/{name}'] = Path(ref['folder'])/name
    return files, {'mode': 'b_main_pca64', 'pca_sha256': sha(pca), 'steps': 4000,
                   'arms': ['b_dino', 'a_no_dino', 'sim'], 'default_protocols': ['click'],
                   'text_requires_explicit_no_v3_confirmation': True,
                   'representation': 'raw', 'head': 'direct', 'backbone': 'pointnet2',
                   'parameter_matched': False, 'threads': 4,
                   'feature_scale': audit['feature_scale'], 'b_reference_keys': list(refs),
                   'b_handoff': 'data/b_main_handoff', 'pca': 'data/pca/full_train.npz',
                   'fully_matched': False, 'freeze_date': '2026-11-28'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--b-handoff', type=Path)
    parser.add_argument('--pca', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists():
        raise FileExistsError(args.output)
    if (args.b_handoff is None) != (args.pca is None):
        raise ValueError('--b-handoff and --pca must be supplied together')
    source = json.loads((root / 'docs/c_integration_provenance.json').read_text())
    for name, expected in source['B']['owned_files_imported_verbatim'].items():
        if sha(root / name) != expected:
            raise ValueError('B source changed: ' + name)
    split = json.loads((args.data / 'bulk500.json').read_text())
    rows = [r for r in split['objects'] if r['seen'] and r['split'] in ('train', 'val')]
    counts = {s: sum(r['split'] == s for r in rows) for s in ('train', 'val')}
    if counts != {'train': 290, 'val': 55}:
        raise ValueError('Unexpected development split: ' + str(counts))
    status = json.loads((args.data / 'status.json').read_text())
    if status.get('training_ready') is not True:
        raise ValueError('Data not training ready')
    files = {}
    for folder in ('src', 'docs', 'scripts', 'tests'):
        for path in sorted((root / folder).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix in ('.py', '.json', '.md', '.sh'):
                files[path.relative_to(root).as_posix()] = path
    for name in ('bulk500.json', 'status.json', 'calibration.json'):
        files['data/' + name] = args.data / name
    for row in sorted(rows, key=lambda r: r['object_id']):
        oid = row['object_id']
        for name in OBJECT_FILES:
            files[f'data/objects/{oid}/{name}'] = args.data / 'objects' / oid / name
    main_protocol = None
    if args.b_handoff is not None:
        assets, main_protocol = main_assets(args.data, args.b_handoff, args.pca, rows)
        files.update(assets)
    if any(path.is_symlink() or not path.is_file() for path in files.values()):
        raise ValueError('All payload inputs must be existing regular files')
    manifest = {
        'purpose': ('Provisional C/E6: click 9 runs, gated text 9; inherit B exact three-arm configs; freeze November 28' if main_protocol
                    else 'C/E6 development: real raw no-DINO, train/val only; not final E6 selection'),
        'main_protocol': main_protocol,
        'train_objects': counts['train'], 'val_objects': counts['val'],
        'test_arrays_included': False, 'pretrained_weights_included': False,
        'source_provenance': source,
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        'git_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=root, text=True).strip()),
        'files': {name: sha(path) for name, path in sorted(files.items())},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.output, 'w:gz') as tar:
        for name, path in sorted(files.items()):
            info = tar.gettarinfo(str(path), arcname=name)
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ''
            with path.open('rb') as f:
                tar.addfile(info, f)
        blob = (json.dumps(manifest, indent=2, ensure_ascii=False) + '\n').encode()
        info = tarfile.TarInfo('PAYLOAD_MANIFEST.json')
        info.size = len(blob)
        info.mode = 0o644
        tar.addfile(info, io.BytesIO(blob))
    summary = {'path': str(args.output.resolve()), 'bytes': args.output.stat().st_size,
               'sha256': sha(args.output), 'files': len(files) + 1,
               'counts': counts, 'test_arrays_included': False,
               'pretrained_weights_included': False, 'git_commit': manifest['git_commit'],
               'git_dirty': manifest['git_dirty']}
    args.output.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    args.output.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
