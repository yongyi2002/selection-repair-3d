"""Verify intermediate files and hashes without computing semantic test metrics."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from srepair.preprocess.prompt_rerun import file_hashes, validate_intermediate, digest, write_json, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True,help='Original objects directory')
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--write-hashes',type=Path,required=True)
    args=p.parse_args()
    config=json.loads((args.root/'run_config.json').read_text())
    if sha(args.manifest)!=config['manifest_sha256']:raise ValueError('Manifest changed')
    manifest={r['object_id']:r for r in json.loads(args.manifest.read_text())['objects']}
    ids=config['object_ids']
    if {p.name for p in (args.root/'objects').iterdir() if p.is_dir()}!=set(ids):
        raise ValueError('Missing, extra, or incomplete objects')
    result={}
    for oid in ids:
        folder=args.root/'objects'/oid
        validate_intermediate(folder)
        meta=json.loads((folder/'meta.json').read_text())
        if any(meta[k]!=manifest[oid][k] for k in ('object_id','category','seen','split')):
            raise ValueError('Frozen split/identity mismatch')
        source=file_hashes(args.source/oid)
        if source!=meta['source_files_sha256']:raise ValueError('Source file hash mismatch')
        complete=json.loads((folder/'complete.json').read_text())
        if complete['fingerprint']!=digest({'config':config,'source':source}):raise ValueError('Run identity mismatch')
        actual=file_hashes(folder);actual.pop('complete.json')
        if actual!=complete['files_sha256']:raise ValueError('Output hash mismatch')
        result[oid]=file_hashes(folder)
    write_json(args.write_hashes,{'kind':'prompt-intermediate','training_ready':False,
               'config_sha256':sha(args.root/'run_config.json'),'objects':result})
    print(f'PASS: {len(ids)} objects; simulator pending; no semantic metrics evaluated.')

if __name__=='__main__':main()
