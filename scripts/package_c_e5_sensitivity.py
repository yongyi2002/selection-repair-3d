#!/usr/bin/env python3
"""Archive a new E5 analysis without replacing previous evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def package(analysis, report, repository, output):
    analysis, report, repository, output = map(Path, (analysis, report, repository, output))
    sidecar = output.with_suffix(output.suffix + '.sha256')
    if output.exists() or sidecar.exists():
        raise FileExistsError('Refusing to replace an existing package')
    files = {}
    for root, prefix in [(analysis, 'analysis'), (report, 'report')]:
        candidates = root.iterdir() if prefix == 'analysis' else root.rglob('*')
        for path in sorted(candidates):
            if path.is_file() and not any(p.startswith('.') for p in path.relative_to(root).parts):
                files[prefix + '/' + path.relative_to(root).as_posix()] = path
    for name in ('analyze_c_e5_sensitivity.py', 'plot_c_e5_sensitivity.py', 'package_c_e5_sensitivity.py'):
        files['scripts/' + name] = repository / 'scripts' / name
    for name in ('test_analyze_c_e5_sensitivity.py',):
        files['tests/' + name] = repository / 'tests' / name
    validation = repository / 'outputs/c_e5_sensitivity_validation_20261125'
    for path in sorted(validation.glob('*.log')):
        files['validation/' + path.name] = path
    manifest = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            if path.is_symlink():
                raise ValueError('Symlink input')
            data = path.read_bytes()
            manifest.append({'path': name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
            archive.writestr(name, data)
        archive.writestr('MANIFEST.json', json.dumps({'files': manifest}, indent=2) + '\n')
        archive.writestr('README.md', '''# E5 continuous metrics and background sensitivity

Start with report/README.md. All five specified background tolerances and all
methods are reported. This analysis was added after seeing validation results.
The original strict criterion, operators and prediction thresholds are unchanged.

The scripts require the integrated selection-repair source tree and previous
E5 records. Those records are in the earlier additive follow-up release package,
under e5_previous/ and pointnet2_e5/. See report/README.md for exact commands.
This package contains no new training or final-test evaluation. The manifest
binds every archived payload; prior releases are not replaced.
''')
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        for row in manifest:
            data = archive.read(row['path'])
            assert len(data) == row['bytes'] and hashlib.sha256(data).hexdigest() == row['sha256']
    sha = hashlib.sha256(output.read_bytes()).hexdigest()
    sidecar.write_text(f'{sha}  {output.name}\n')
    return {'file': output.name, 'bytes': output.stat().st_size, 'sha256': sha,
            'verified_payload_members': len(manifest)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('analysis', 'report', 'repository', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    print(json.dumps(package(**vars(parser.parse_args())), indent=2))
