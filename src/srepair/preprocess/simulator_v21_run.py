"""A-owned CPU workflow: fit train only, materialize, verify, then describe val."""
import argparse
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
import numpy as np
from . import simulator_v21 as sim


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')


def protocol_arrays(folder, protocol):
    y=np.load(folder/('gt_mask_set.npy' if protocol=='text' else 'gt_mask_instance.npy')).astype(bool)
    v=np.load(folder/('feat_vis.npy' if protocol=='text' else 'prompt_vis_click.npy')).astype(bool)
    return y,np.broadcast_to(v,y.shape)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('source','manifest','output','rules'):p.add_argument('--'+arg,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('Use a new independent output directory')
    rows=json.loads(args.manifest.read_text())['objects']
    if len({r['object_id'] for r in rows})!=len(rows):raise ValueError('Duplicate identities')
    args.output.mkdir(parents=True)
    shutil.copy2(args.rules,args.output/'RULES.txt')
    source=args.source/'objects'
    records=[];input_hashes={}
    for row in sorted(rows,key=lambda r:r['object_id']):
        if row['split']!='train':continue
        f=source/row['object_id'];meta=json.loads((f/'meta.json').read_text())
        if any(meta[k]!=row[k] for k in ('object_id','split','seen','category')):raise ValueError('Manifest mismatch')
        xyz=np.load(f/'points.npy');g=sim.graph(xyz)
        input_hashes[row['object_id']]={n:sha(f/n) for n in ['meta.json','points.npy','gt_mask_set.npy','gt_mask_instance.npy','feat_vis.npy','prompt_vis_click.npy','raw_prompt_text_logit.npy','raw_prompt_click_logit.npy']}
        for protocol in ('text','click'):
            ys,vs=protocol_arrays(f,protocol);ps=np.load(f/f'raw_prompt_{protocol}_logit.npy')
            for y,v,q in zip(ys,vs,ps):
                records.append({**row,'protocol':protocol,'summary':{**sim.summarize(y,v,q,g), 'visible_target_count':int((y&v).sum())}})
    fitted=sim.fit_records(records)
    fitted['provenance']={'train_source_hashes':input_hashes,'manifest_sha256':sha(args.manifest),'rules_sha256':sha(args.rules),
        'code_sha256':{f.name:sha(f) for f in [Path(sim.__file__),Path(__file__),Path(sim.simulate.__code__.co_filename)]},'seed':20261125,'fit_split':'train','val_used_for_fitting':False}
    write(args.output/'calibration.json',fitted)
    calibration_hash=sha(args.output/'calibration.json')
    print(f'Calibration frozen: {len(input_hashes)} train objects; {calibration_hash}',flush=True)
    repo=Path(__file__).resolve().parents[3]
    spec=importlib.util.spec_from_file_location('object_validator',repo/'scripts/validate_object.py')
    validator=importlib.util.module_from_spec(spec);spec.loader.exec_module(validator)
    completed={};provenance={};objects=args.output/'objects';objects.mkdir()
    for i,row in enumerate(sorted(rows,key=lambda r:r['object_id'])):
        oid=row['object_id'];src=source/oid;dst=objects/oid
        shutil.copytree(src,dst)
        # Original complete.json describes the immutable prompt-only source.
        (dst/'complete.json').rename(dst/'prompt_intermediate_complete.json')
        xyz=np.load(dst/'points.npy');meta=json.loads((dst/'meta.json').read_text())
        if any(meta[k]!=row[k] for k in ('object_id','split','seen','category')):raise ValueError('Manifest mismatch')
        generation={}
        for protocol in ('text','click'):
            ys,vs=protocol_arrays(dst,protocol);out=[];target_info=[]
            for j,(y,v) in enumerate(zip(ys,vs)):
                seed=sim.seed_for(oid,protocol,j);rng=np.random.default_rng(seed)
                visible_count=int((y&v).sum())
                template,donor,donor_index=sim.choose_template(fitted,protocol,oid,rng,visible_count)
                out.append(sim.simulate(xyz,y,v,template,rng))
                target_info.append({'seed':seed,'donor_object_id':donor,'donor_target_index':donor_index, 'visible_target_count':visible_count, 'size_bin':sim.size_bin(visible_count), 'donor_visible_target_count':template['visible_target_count']})
            np.save(dst/f'sim_prompt_{protocol}.npy',np.asarray(out,np.float32).reshape(ys.shape))
            generation[protocol]=target_info
        meta.update(simulator=sim.VERSION,training_ready=False)
        meta['simulator_provenance']={'calibration_sha256':calibration_hash,'parameters_file':'../../calibration.json','generator_seed':20261125,'targets':generation}
        write(dst/'meta.json',meta)
        errors=validator.validate(dst,full=True)
        if errors:raise ValueError(f'{oid}: {errors}')
        for f in src.rglob('*'):
            if not f.is_file():continue
            rel=f.relative_to(src)
            if str(rel)=='meta.json':continue
            target=dst/('prompt_intermediate_complete.json' if str(rel)=='complete.json' else rel)
            if sha(f)!=sha(target):raise ValueError(f'Immutable file changed: {oid}/{rel}')
        provenance[oid]=sha(src/'meta.json')
        completed[oid]=True
        if (i+1)%25==0:print(f'Validated {i+1}/{len(rows)} objects',flush=True)
    # Only after all object/schema/immutable checks pass, mark this artifact ready.
    hashes={}
    for row in rows:
        dst=objects/row['object_id'];meta=json.loads((dst/'meta.json').read_text());meta['training_ready']=True;write(dst/'meta.json',meta)
        errors=validator.validate(dst,full=True)
        if errors:raise ValueError(errors)
        hashes[row['object_id']]={str(f.relative_to(dst)):sha(f) for f in sorted(dst.rglob('*')) if f.is_file()}
    if sha(args.output/'calibration.json')!=calibration_hash:raise ValueError('Calibration changed')
    write(args.output/'verified_hashes.json',{'kind':'simulator-v2.1-frozen','objects':hashes,'source_meta_sha256':provenance})
    shutil.copy2(args.manifest,args.output/'bulk500.json')
    write(args.output/'status.json',{'objects':len(rows),'schema_passed':True,'immutable_files_passed':True,'training_ready':True,'release_status':'frozen_not_published','calibration_sha256':calibration_hash,'semantic_test_metrics_evaluated':False})
    print('All format/integrity checks passed. Computing descriptive train/val diagnostics only.',flush=True)
    report={}
    for split in ('train','val'):
        per_protocol={}
        for protocol in ('text','click'):
            per_object={}; size_rows={b:{m:[] for m in ('real','sim_v21','legacy')} for b in ('small','medium','large')}
            for row in rows:
                if row['split']!=split:continue
                f=objects/row['object_id'];ys,vs=protocol_arrays(f,protocol);g=sim.graph(np.load(f/'points.npy'))
                methods={}
                for name,filename in [('real',f'raw_prompt_{protocol}_logit.npy'),('sim_v21',f'sim_prompt_{protocol}.npy'),('legacy',f'sim_prompt_legacy_{protocol}.npy')]:
                    ps=np.load(f/filename);summaries=[sim.summarize(y,v,q,g) for y,v,q in zip(ys,vs,ps)]
                    for y,v,summary in zip(ys,vs,summaries):size_rows[sim.size_bin(int((y&v).sum()))][name].append(summary)
                    methods[name]={k:float(np.mean([s[k] for s in summaries])) for k in ('iou','fn_rate','fp_rate','fn_concentration','fp_concentration','empty')}
                per_object[row['object_id']]={'category':row['category'],'methods':methods}
            aggregate={method:{k:float(np.mean([v['methods'][method][k] for v in per_object.values()])) for k in ('iou','fn_rate','fp_rate','fn_concentration','fp_concentration','empty')} for method in ('real','sim_v21','legacy')}
            per_protocol[protocol]={'object_macro':aggregate,'per_object':per_object, 'size_bins_target_macro':{b:{m:{'targets':len(ss), **{k:float(np.mean([t[k] for t in ss])) if ss else None for k in ('iou','fn_rate','fp_rate','fn_concentration','fp_concentration','empty')}} for m,ss in mm.items()} for b,mm in size_rows.items()}}
        report[split]=per_protocol
    write(args.output/'distribution_report.json',{'purpose':'Descriptive only; no val tuning or acceptance gate','splits':report})
    print(json.dumps({s:{p:d['object_macro'] for p,d in v.items()} for s,v in report.items()},indent=2),flush=True)

if __name__=='__main__':main()
