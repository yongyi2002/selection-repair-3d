"""B-side: assemble the read-only input bundle for editing-network runs on another host.

Copies only what b_soft/b_train read: seen train/val object files, the
cross-fitted probabilities, the three frozen B02 click runs (config, checkpoint,
PCA, val probabilities), C's lambda FREEZE.json and A's frozen held-out list.
A's train/val reference packages are not copied; they come from their releases.
Writes INPUTS_SHA256.json over every bundled file.

Usage: python scripts/b_edit/build_inputs.py --manifest M --objects O --crossfit C \
         --b02 RUN0 RUN1 RUN2 --freeze F --holdout H --out NEW_DIR
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

OBJECT_FILES = ('meta.json', 'points.npy', 'feat_vis.npy', 'dino_feat.npy', 'gt_mask_instance.npy',
                'raw_prompt_click_logit.npy', 'sim_prompt_click.npy')
B02_FILES = ('config.json', 'checkpoint.pt', 'pca.npz', 'pca.json', 'audit.json', 'results.json')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('manifest', 'objects', 'crossfit', 'freeze', 'holdout', 'out'):
        p.add_argument('--' + k, type=Path, required=True)
    p.add_argument('--b02', type=Path, nargs=3, required=True)
    a = p.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(a.manifest, out / 'bulk500.json')
    rows = json.loads(a.manifest.read_text())['objects']
    ids = sorted(r['object_id'] for r in rows if r['seen'] and r['split'] in ('train', 'val'))
    for oid in ids:
        (out / 'objects' / oid).mkdir(parents=True)
        for name in OBJECT_FILES:
            shutil.copy2(a.objects / oid / name, out / 'objects' / oid / name)
    index = json.loads((a.crossfit / 'oof_index.json').read_text())
    (out / 'crossfit').mkdir()
    shutil.copy2(a.crossfit / 'oof_index.json', out / 'crossfit' / 'oof_index.json')
    for info in index['objects'].values():
        dest = out / 'crossfit' / info['path']
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(a.crossfit / info['path'], dest)
    for seed, run in enumerate(a.b02):
        dest = out / 'b02' / f'seed{seed}'
        (dest / 'val' / 'identity').mkdir(parents=True)
        for name in B02_FILES:
            shutil.copy2(run / name, dest / name)
        for f in (run / 'val' / 'identity').iterdir():
            shutil.copy2(f, dest / 'val' / 'identity' / f.name)
    shutil.copy2(a.freeze, out / 'FREEZE.json')
    shutil.copy2(a.holdout, out / 'frozen_holdout60.json')
    hashes = {str(f.relative_to(out)): sha(f) for f in sorted(out.rglob('*')) if f.is_file()}
    (out / 'INPUTS_SHA256.json').write_text(json.dumps(hashes, indent=1) + '\n')
    print(json.dumps({'objects': len(ids), 'files': len(hashes)}))


if __name__ == '__main__':
    main()
