"""Verify a simulator candidate without inspecting test semantic quality."""
import argparse
import importlib.util
import json
from pathlib import Path
from .simulator_v2_run import sha
from .simulator_v21 import seed_for,VERSION,size_bin
from .simulator_v2_run import protocol_arrays
import numpy as np


def verify(root):
    spec=importlib.util.spec_from_file_location('validator',Path(__file__).resolve().parents[3]/'scripts/validate_object.py')
    validator=importlib.util.module_from_spec(spec);spec.loader.exec_module(validator)
    calibration=json.loads((root/'calibration.json').read_text())
    manifest=json.loads((root/'bulk500.json').read_text())['objects']
    rows={r['object_id']:r for r in manifest}
    train={oid for oid,r in rows.items() if r['split']=='train' and r['seen']}
    fitted=calibration['protocols']
    for protocol in ('text','click'):
        if set(fitted[protocol])!=train:raise ValueError('Calibration donors differ from frozen train IDs')
    if sha(root/'bulk500.json')!=calibration['provenance']['manifest_sha256']:raise ValueError('Manifest changed')
    if sha(root/'RULES.txt')!=calibration['provenance']['rules_sha256']:raise ValueError('Rules changed')
    stored=json.loads((root/'verified_hashes.json').read_text())['objects']
    if set(stored)!=set(rows):raise ValueError('Hash/object inventory mismatch')
    if {p.name for p in (root/'objects').iterdir() if p.is_dir()}!=set(rows):raise ValueError('Object folders differ')
    files=0
    for oid,row in rows.items():
        folder=root/'objects'/oid;errors=validator.validate(folder,full=True)
        if errors:raise ValueError(f'{oid}: {errors}')
        meta=json.loads((folder/'meta.json').read_text())
        if any(meta[k]!=row[k] for k in ('object_id','category','split','seen')):raise ValueError('Identity changed')
        if meta['simulator']!=VERSION or meta['training_ready'] is not True:raise ValueError('Not ready')
        provenance=meta['simulator_provenance']
        if provenance['calibration_sha256']!=sha(root/'calibration.json'):raise ValueError('Calibration changed')
        for protocol,targets in provenance['targets'].items():
            count=len(meta['set_targets' if protocol=='text' else 'instance_targets'])
            if len(targets)!=count:raise ValueError('Target provenance count')
            ys,vs=protocol_arrays(folder,protocol)
            for j,t in enumerate(targets):
                if t['donor_object_id'] not in train or t['donor_object_id']==oid:raise ValueError('Donor leakage')
                if t['seed']!=seed_for(oid,protocol,j):raise ValueError('Seed changed')
                n=int((ys[j]&vs[j]).sum())
                donor=fitted[protocol][t['donor_object_id']][t['donor_target_index']]
                if n!=t['visible_target_count'] or size_bin(n)!=t['size_bin']:raise ValueError('Recipient size mismatch')
                if donor['visible_target_count']!=t['donor_visible_target_count'] or size_bin(donor['visible_target_count'])!=size_bin(n):raise ValueError('Donor bin mismatch')
                q=np.load(folder/f'sim_prompt_{protocol}.npy')[j]
                if not np.isfinite(q).all() or (q<0).any() or (q>1).any() or (q[~vs[j]]!=0).any():raise ValueError('Range or visibility mismatch')
        actual={str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}
        if actual!=stored[oid]:raise ValueError(f'File hash mismatch: {oid}')
        files+=len(actual)
    return {'objects':len(rows),'files':files,'schema_passed':True,'hashes_passed':True,'donor_and_split_checks_passed':True,'same_bin_donors_passed':True,'visibility_and_range_passed':True,'semantic_test_metrics_evaluated':False}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--report',type=Path,required=True);args=p.parse_args()
    result=verify(args.root);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
