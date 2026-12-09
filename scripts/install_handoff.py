"""Verify and extract the team release, without overwriting existing files."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def unpack(archive, destination):
    destination = destination.resolve()
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar.getmembers():
            target = (destination / member.name).resolve()
            if not target.is_relative_to(destination) or not (member.isdir() or member.isfile()):
                raise ValueError(f'Unsafe archive member: {member.name}')
            if member.isfile() and target.exists():
                raise FileExistsError(f'Refusing overwrite: {target}')
        tar.extractall(destination, filter='data')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--with-sources', action='store_true')
    p.add_argument('--verify-only', action='store_true')
    args = p.parse_args()
    manifest = json.loads((args.assets / 'SHA256SUMS.json').read_text())
    names = ['gpu_bulk500.tar.gz', 'experiments-20261124.tar.gz']
    if args.with_sources:
        names.append('source-assets-500.tar.gz')
    for name in names:
        path = args.assets / name
        if sha256(path) != manifest[name]['sha256']:
            raise ValueError(f'Checksum mismatch: {name}')
        print(f'Verified {name}', flush=True)
    if args.verify_only:
        return
    for name in names:
        destination = args.root / 'outputs/scale_gpu' if name == 'gpu_bulk500.tar.gz' else args.root
        unpack(args.assets / name, destination)
        print(f'Extracted {name}', flush=True)


if __name__ == '__main__':
    main()
