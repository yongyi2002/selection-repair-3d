"""Audit and package the nine-run E7 same-instance development study; no training/AWS."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

from srepair.eval.e7_development import registered_ids, sha, validate_plan, write


def prepare(root, original, destination):
    from srepair.model.configuration import ExperimentConfig
    from srepair.model.data import read_manifest, training_rows, prepare_pca
    data=original/'data/v21_release/simulator_v21'
    pcas=original/'data/e7_release/e7_preparation'
    comparison=json.loads((original/'outputs/c_e6_review_20261125/comparison.json').read_text())
    reference=next(x for x in comparison['runs'] if x['backbone']=='pointnet2'
                   and x['protocol']=='click' and x['arm']=='b_dino' and x['seed']==0)
    ref=Path(reference['folder'])
    cfg=json.loads((ref/'config.json').read_text())
    audit=json.loads((ref/'audit.json').read_text())
    rows=read_manifest(data/'bulk500.json')
    train=[r for r in rows if r['split']=='train' and r['seen']]
    val=[r for r in rows if r['split']=='val' and r['seen']]
    if len(train)!=290 or len(val)!=55: raise ValueError('Unexpected train/val split')
    subset_file=root/'data/splits/e7_subsets.json'
    subsets=json.loads(subset_file.read_text())
    if not set(subsets['subsets']['p025'])<set(subsets['subsets']['p050'])<set(subsets['subsets']['p100']):
        raise ValueError('Subsets are not strictly nested')
    if sorted(subsets['subsets']['p100']) != [r['object_id'] for r in train]:
        raise ValueError('Explicit p100 changes the ordered training population')
    tracked=subprocess.check_output(['git','ls-tree','-r','--name-only','79dfa29','src/srepair/model'],cwd=root,text=True).splitlines()
    model_hashes={}
    for name in tracked:
        baseline=subprocess.check_output(['git','show','79dfa29:'+name],cwd=root)
        expected=hashlib.sha256(baseline).hexdigest()
        if sha(root/name)!=expected: raise ValueError('Frozen model modified: '+name)
        if name.endswith('.py'): model_hashes[Path(name).name]=expected
    if model_hashes!=audit['model_code_sha256']: raise ValueError('Historical p100 used other source')
    files={}
    # Include source only, avoiding weights, old reports, caches, and test arrays.
    for p in sorted((root/'src').rglob('*.py')):
        if '__pycache__' not in p.parts: files[p.relative_to(root).as_posix()]=p
    for name in ('bulk500.json','status.json','calibration.json'):
        files['data/'+name]=data/name
    files['data/splits/e7_subsets.json']=subset_file
    files['data/e7_reference/p100_config.json']=ref/'config.json'
    files['data/e7_reference/p100_audit.json']=ref/'audit.json'
    for r in train+val:
        oid=r['object_id']
        for name in ('meta.json','points.npy','feat_vis.npy','dino_feat.npy',
                     'gt_mask_instance.npy','raw_prompt_click_logit.npy','prompt_vis_click.npy'):
            files[f'data/objects/{oid}/{name}']=data/'objects'/oid/name
    info={}
    for subset,count in [('p025',74),('p050',145),('p100',290)]:
        source=ref/'pca.npz' if subset=='p100' else pcas/('pca_'+subset+'.npz')
        if subset=='p100' and sha(source)!='4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913':
            raise ValueError('p100 must reuse the historical E6 PCA bytes')
        local=dict(cfg,manifest=str(data/'bulk500.json'),objects=str(data/'objects'),
                   train_ids={'file':str(subset_file),'key':subset},pca=str(source))
        conf=ExperimentConfig(**local)
        selected=training_rows(conf,rows)
        if len(selected)!=count: raise ValueError('Unexpected subset size')
        out=destination/'pca_audit'/subset; out.mkdir(parents=True,exist_ok=False)
        _,pca_audit=prepare_pca(conf,selected,out)  # Hash checks + scale only; no fitting/training.
        info[subset]={'train_ids':[r['object_id'] for r in selected],
            'train_ids_sha256':pca_audit['train_ids_sha256'],'pca_sha256':sha(source),
            'feature_scale':pca_audit['feature_scale'],
            'visible_train_points':pca_audit['feature_scale_visible_train_points'],
            'pca_origin':'historical E6 B artifact' if subset=='p100' else 'A E7 subset PCA'}
        files[f'data/pca/{subset}.npz']=source
        files[f'data/pca/{subset}.json']=source.with_suffix('.json')
    runs=[]
    for name in registered_ids():
        _,subset,_,seed=name.split('__')
        new=dict(cfg,manifest='data/bulk500.json',objects='data/objects',output='outputs/c_e7_aws/development/'+name,
                 train_ids={'file':'data/splits/e7_subsets.json','key':subset},pca=f'data/pca/{subset}.npz',seed=int(seed[4:]))
        runs.append({'name':name,'config':new})
    plan={'schema':'c_e7_same_instance_v1','study':'E7 click PN++ real raw DINO learning curve',
          'runs':runs,'reference_config':cfg,'subsets':info,'val_ids':[r['object_id'] for r in val],
          'manifest_sha256':sha(data/'bulk500.json'),'calibration_sha256':sha(data/'calibration.json'),
          'model_code_sha256':model_hashes,'model_source_commit':'79dfa29',
          'reference_config_sha256':sha(ref/'config.json'),'model_tracked_files':len(tracked),
          'test_arrays_included':False,'pretrained_weights_included':False,
          'same_instance_controls':'All nine fresh runs on one new c6i.xlarge; old E6 instances terminated; not same physical host as historical p100',
          'threshold_rule':'Fixed 0.1..0.7 grid, maximize validation category macro IoU; original trainer tie rule; development only',
          'budget':{'new_usd_cap':1,'instance_minutes':120,'training_seconds':6300,'threads':4,
                    'approval':'Current user authorized E7 on own AWS; root bounded this job to USD1 and 120min'},
          'input_sha256':{name:sha(path) for name,path in sorted(files.items()) if not name.startswith('src/')},
          'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()}
    validate_plan(plan,root,verify_files=False)
    write(destination/'e7_plan.json',plan)
    files['data/e7_plan.json']=destination/'e7_plan.json'
    return files,plan


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    args.output_dir.mkdir(parents=True,exist_ok=False)
    files,plan=prepare(root,args.original,args.output_dir)
    manifest={'purpose':plan['study'],'test_arrays_included':False,'train_objects':290,'val_objects':55,
              'pretrained_weights_included':False,'e7_plan_sha256':sha(args.output_dir/'e7_plan.json'),
              'files':{name:sha(path) for name,path in sorted(files.items())}}
    archive=args.output_dir/'c_e7_payload.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for name,path in sorted(files.items()):
            if not path.is_file() or path.is_symlink(): raise ValueError('Nonregular input')
            info=tar.gettarinfo(str(path),arcname=name);info.uid=info.gid=info.mtime=0;info.uname=info.gname=''
            with path.open('rb') as stream: tar.addfile(info,stream)
        raw=(json.dumps(manifest,indent=2)+'\n').encode()
        info=tarfile.TarInfo('PAYLOAD_MANIFEST.json');info.size=len(raw);info.mode=0o644
        tar.addfile(info,io.BytesIO(raw))
    if archive.stat().st_size>1024**3: raise ValueError('Payload exceeds 1GiB limit')
    summary={'payload':str(archive.resolve()),'bytes':archive.stat().st_size,'sha256':sha(archive),
             'plan_sha256':manifest['e7_plan_sha256'],'runs':registered_ids(),'test_arrays_included':False,
             'pretrained_weights_included':False,'status':'prepared_not_run'}
    write(args.output_dir/'PAYLOAD_MANIFEST.json',manifest);write(args.output_dir/'summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
