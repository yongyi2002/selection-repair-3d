"""Deterministic category-stratified nested subsets; no outcome-based selection."""
import argparse
import hashlib
import json
import random
from pathlib import Path


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train_ids_sha256(ids):
    """UTF-8 compact JSON of sorted IDs, ensure_ascii=False, no trailing newline."""
    if len(ids)!=len(set(ids)) or any(not isinstance(i,str) for i in ids):
        raise ValueError('IDs must be unique strings')
    return hashlib.sha256(json.dumps(sorted(ids),ensure_ascii=False,separators=(',',':')).encode('utf-8')).hexdigest()


def build(manifest,seed=20261125):
    rows=manifest['objects'];all_ids=[r['object_id'] for r in rows]
    if len(all_ids)!=len(set(all_ids)):raise ValueError('Duplicate manifest IDs')
    pools={}
    for r in rows:
        if r['split']=='train':
            if not r['seen']:raise ValueError('Unseen training category')
            pools.setdefault(r['category'],[]).append(r['object_id'])
    if not pools:raise ValueError('Empty training set')
    subsets={k:[] for k in ('p025','p050','p100')};audit={}
    for category,ids in sorted(pools.items()):
        ids=sorted(ids)
        category_seed=int.from_bytes(hashlib.sha256(f'{seed}/{category}'.encode('utf-8')).digest()[:8],'big')
        random.Random(category_seed).shuffle(ids);n=len(ids)
        counts={'p025':max(1,(n+2)//4),'p050':max(1,(n+1)//2),'p100':n}
        for k,count in counts.items():subsets[k].extend(ids[:count])
        audit[category]={'seed':category_seed,'counts':counts}
    subsets={k:sorted(v) for k,v in subsets.items()}
    assert set(subsets['p025'])<=set(subsets['p050'])<=set(subsets['p100'])
    return {'seed':seed,'rounding':'per category, round half up, at least 1',
            'subsets':subsets,'category_sampling':audit,
            'train_ids_sha256':{k:train_ids_sha256(v) for k,v in subsets.items()},
            'id_hash_encoding':'SHA256(UTF-8 json.dumps(sorted(ids), ensure_ascii=False, separators=(",", ":"))); no trailing newline',
            'shuffle':'Python random.Random with per-category seed: first 8 bytes big-endian SHA256 of UTF-8 <seed>/<category>'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=20261125);args=p.parse_args()
    result=build(json.loads(args.manifest.read_text()),args.seed);result['manifest_sha256']=file_sha256(args.manifest)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False);f.write('\n')
    print(json.dumps({k:len(v) for k,v in result['subsets'].items()}))

if __name__=='__main__':main()
