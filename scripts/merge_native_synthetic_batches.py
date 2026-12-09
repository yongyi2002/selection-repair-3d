#!/usr/bin/env python3
"""Combine already-executed synthetic native exports; never repeat inference.

Each external comparison names a raw-trained repair baseline whose checkpoint
registered the same complete condition list. No identity raw substitution or
checkpoint-config override is permitted.
"""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from srepair.eval import summarize_native_test_batch as native


def merge_receipts(paths,additional_comparisons):
    merged={'schema':'srepair_native_test_batch_v1','synthetic_test':True,
      'purpose':'Append-only all-condition synthetic aggregation from existing native exports; no new inference',
      'protocols':{},'runs':[],'source_batch_receipts':[]}
    for path in map(lambda p:Path(p).resolve(),paths):
        original=native.read(path);native.validate_receipt(original,True,20)
        require= native.require
        m=original['manifest'];manifest={'path':str(native.resolve(m['path'],path.parent)),'sha256':m['sha256']}
        require(native.file_sha256(manifest['path'])==manifest['sha256'],'Source synthetic manifest changed')
        if 'manifest' in merged:
            require(merged['manifest']['sha256']==manifest['sha256'],'Source batches use different synthetic manifests')
        else:merged['manifest']=manifest
        merged['source_batch_receipts'].append({'path':str(path),'sha256':native.file_sha256(path)})
        for protocol,spec in original['protocols'].items():
            target=merged['protocols'].setdefault(protocol,{'objects':copy.deepcopy(spec['objects']),
                'input_sha256':{},'methods':{},'comparisons':[]})
            require(target['objects']==spec['objects'],'Synthetic object/point/target contracts differ')
            for name,h in spec['input_sha256'].items():
                require(name not in target['input_sha256'] or target['input_sha256'][name]==h,'Synthetic input SHA differs')
                target['input_sha256'][name]=h
            for method,cfg in spec['methods'].items():
                require(method not in target['methods'],'Method appears in multiple source receipts')
                target['methods'][method]=copy.deepcopy(cfg)
            target['comparisons'].extend(copy.deepcopy(spec['comparisons']))
        for item in original['runs']:
            row=copy.deepcopy(item)
            for name in ('checkpoint','source_root','source_log_path'):
                row[name]=str(native.resolve(row[name],path.parent))
            merged['runs'].append(row)
    runs=merged['runs']
    native.require(len({r['checkpoint'] for r in runs})==len(runs), 'Duplicate checkpoint path across method aliases')
    native.require(len({r['expected_checkpoint_sha256'] for r in runs})==len(runs), 'Duplicate checkpoint bytes across method aliases')
    native.require(len({r['source_root'] for r in runs})==len(runs), 'Duplicate native export source across method aliases')
    for protocol,pairs in additional_comparisons.items():
        native.require(protocol in merged['protocols'],'Comparison protocol absent')
        merged['protocols'][protocol]['comparisons'].extend(copy.deepcopy(pairs))
    native.validate_receipt(merged,True,20)
    return merged


def run(paths,comparisons,output):
    output=Path(output).resolve();native.require(not output.exists(),'Refusing overwrite')
    receipt=merge_receipts(paths,comparisons)
    output.mkdir(parents=True)
    import json
    (output/'native_batch.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    return native.run(output/'native_batch.json',output/'aggregate',
       'SYNTHETIC ONLY: merge existing native exports with genuine same-condition raw-trained E1 controls; no real test, no inference or retuning',
       synthetic=True,log_path=output/'synthetic_statistics_log.jsonl',bootstrap=20)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,action='append',required=True)
    p.add_argument('--comparisons',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=run(a.batch,native.read(a.comparisons),a.output)
    print({'runs':r['registered_checkpoint_runs'],'conditions':r['verified_checkpoint_condition_cells'],
           'synthetic_test':True,'new_forward_inference':False})
if __name__=='__main__':main()
