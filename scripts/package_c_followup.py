#!/usr/bin/env python3
"""Package the additive C audit evidence; never replace historical releases."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def package(artifacts_root, source_root, output):
    artifacts_root, source_root, output = map(Path, (artifacts_root, source_root, output))
    if output.exists() or output.with_suffix(output.suffix + '.sha256').exists():
        raise FileExistsError('Refusing to replace an existing supplement')
    files = {}

    def add(path, name):
        if not path.is_file() or path.is_symlink() or name in files:
            raise ValueError(f'Invalid or duplicate input: {path}')
        files[name] = path

    for source, destination in [
        ('c_checkpoint_replay_followup_20261125', 'checkpoint_replay'),
        ('c_e6_e5_followup_20261125', 'pointnet2_e5'),
        ('c_source_audit_followup_20261125', 'source_audit'),
        ('c_replay_inventory_validation_20261125', 'portable_inventory_validation'),
    ]:
        root = artifacts_root / source
        if not root.is_dir():
            raise FileNotFoundError(root)
        for path in sorted(root.rglob('*')):
            if path.is_file():
                add(path, destination + '/' + path.relative_to(root).as_posix())

    previous = artifacts_root / 'c_main_val_20261125'
    for relative in ('main_summary.json', 'plan.json'):
        add(previous / relative, 'e5_previous/' + relative)
    for protocol in ('text', 'click'):
        for seed in range(3):
            base = f'runs/calibrated/{protocol}/seed{seed}/'
            names = [base + f'{protocol}/edit_records.json']
            if seed == 0:
                names += [base + 'input_hashes.json', base + f'{protocol}/gt_edit_controls.json']
            for name in names:
                add(previous / name, 'e5_previous/' + name)

    for name in ('audit_c_e6_model_source.py', 'build_c_e6_replay_inventory.py',
                 'replay_c_e6_checkpoints.py', 'evaluate_c_e6_downstream.py', 'package_c_followup.py'):
        add(source_root / 'scripts' / name, 'scripts/' + name)
    for name in ('c_followup_notes_20261125.md', 'c_followup_peer_review_20261125.md'):
        add(artifacts_root / name, 'review/' + name)
    report = source_root / 'docs/results/c-e6-20261125/followup'
    for path in sorted(report.iterdir()):
        if path.is_file():
            add(path, 'report/' + path.name)
    for path in sorted((source_root / 'outputs/c_followup_validation_20261125').glob('*.log')):
        add(path, 'validation/' + path.name)

    manifest = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in sorted(files.items()):
            content = path.read_bytes()
            if name.startswith('report/') and name.endswith('.md'):
                base = ('https://github.com/yongyi2002/selection-repair/blob/'
                        'yunxiang/e6-results-20261125/docs/results/c-e6-20261125/')
                content = content.decode().replace('(../REPRODUCE.md)', '(' + base + 'REPRODUCE.md)').replace(
                    '(../ASSETS.json)', '(' + base + 'ASSETS.json)').encode()
            manifest.append({'path': name, 'bytes': len(content),
                             'sha256': hashlib.sha256(content).hexdigest()})
            archive.writestr(name, content)
        archive.writestr('MANIFEST.json', json.dumps({'files': manifest}, indent=2) + '\n')
        archive.writestr('README.md', '''# C review supplement — 25 November 2026

Additive evidence: 36 true checkpoint inference replays; a source audit against
B 79dfa29; fixed-protocol PointNet++ E5; threshold and claim corrections.
Original checkpoints, datasets and B weights are not redistributed here.
Original release files and frozen scientific settings are unchanged.

Start with report/README.md. Machine-readable evidence and fresh replay arrays
are under checkpoint_replay/, pointnet2_e5/ and source_audit/. e5_previous/
contains the exact prior E5 records needed for the follow-up comparison.
MANIFEST.json records every payload's size and SHA-256.

The scripts depend on the integrated repository, not just this ZIP's scripts/.
Current reproduction guide (including local-path relocation):
https://github.com/yongyi2002/selection-repair/blob/main/docs/results/c-e6-20261125/REPRODUCE.md

The original report ZIP predates these follow-ups and remains historical evidence.
No final test or main-model selection occurred in this supplement.
''')
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        for row in manifest:
            data = archive.read(row['path'])
            assert len(data) == row['bytes'] and hashlib.sha256(data).hexdigest() == row['sha256']
    checksum = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + '.sha256').write_text(f'{checksum}  {output.name}\n')
    return {'file': output.name, 'bytes': output.stat().st_size, 'sha256': checksum,
            'verified_payload_members': len(manifest)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('artifacts-root', 'source-root', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    print(json.dumps(package(**vars(parser.parse_args())), indent=2))
