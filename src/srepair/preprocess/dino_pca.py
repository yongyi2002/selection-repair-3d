"""Train-only PCA maintained by A; centered 384-to-64 projection, no whitening.

Preserves the all-visible-point covariance method in model/dino_smoke.py.
The old smoke module is left untouched to avoid changing B-owned code.
"""
import argparse
import json
import platform
from pathlib import Path
import numpy as np
from .e7_subsets import file_sha256,train_ids_sha256


def project(features,visible,mean,components):
    a=np.asarray(features);v=np.asarray(visible)
    if a.ndim!=2 or a.shape[1]!=384 or v.shape!=(len(a),) or not np.isin(v,[0,1]).all():raise ValueError('Invalid feature/visibility shape or values')
    if not np.isfinite(a).all():raise ValueError('Nonfinite features')
    z=np.zeros((len(a),64),dtype=np.float32);v=v.astype(bool)
    z[v]=((a[v].astype('float64')-mean)@components.T).astype('float32')
    return z


def pca_fit(rows,root):
    count=0;total=np.zeros(384);cross=np.zeros((384,384));hashes={};vis_hashes={};counts={}
    ids=[r['object_id'] for r in rows];train_ids_sha256(ids)
    for r in sorted(rows,key=lambda r:r['object_id']):
        if r['split']!='train' or not r['seen']:raise ValueError('PCA may only fit seen train objects')
        oid=r['object_id'];folder=Path(root)/oid;meta=json.loads((folder/'meta.json').read_text())
        if any(meta[k]!=r[k] for k in ('object_id','split','seen','category')):raise ValueError('Manifest/meta mismatch')
        a=np.load(folder/'dino_feat.npy',allow_pickle=False);v=np.load(folder/'feat_vis.npy',allow_pickle=False)
        if a.ndim!=2 or a.shape[1]!=384 or v.shape!=(len(a),) or not np.isin(v,[0,1]).all():raise ValueError('Invalid features or visibility')
        if not np.isfinite(a).all():raise ValueError('Nonfinite features')
        visible=a[v.astype(bool)].astype('float64');counts[oid]=len(visible)
        count+=len(visible);total+=visible.sum(0);cross+=visible.T@visible
        hashes[oid]=file_sha256(folder/'dino_feat.npy');vis_hashes[oid]=file_sha256(folder/'feat_vis.npy')
    if count<=64:raise ValueError('Not enough visible training points')
    mean=total/count;cov=(cross-count*np.outer(mean,mean))/(count-1);cov=(cov+cov.T)/2
    eigen,vectors=np.linalg.eigh(cov);order=np.argsort(eigen)[::-1];eigen=np.maximum(eigen[order],0)
    if eigen.sum()<=0:raise ValueError('No feature variance')
    components=vectors[:,order[:64]].T.copy()
    for row in components:
        if row[np.argmax(np.abs(row))]<0:row*=-1
    if not np.allclose(components@components.T,np.eye(64),atol=1e-10):raise ValueError('Non-orthonormal components')
    return mean,components,{'train_ids_sha256':train_ids_sha256(ids),'train_ids':sorted(ids),
        'visible_train_points':count,'visible_points_per_object':counts,
        'explained_variance_ratio':(eigen[:64]/eigen.sum()).tolist(),
        'explained_variance_ratio_64':float(eigen[:64].sum()/eigen.sum()),
        'dino_feat_sha256':hashes,'feat_vis_sha256':vis_hashes,
        'centered':True,'whiten':False,'input_dim':384,'output_dim':64,
        'sign_convention':'Largest-absolute loading is nonnegative; first index breaks ties',
        'accumulation_dtype':'float64','sampling':'all visible points; no subsampling',
        'code_sha256':file_sha256(__file__),'id_hash_code_sha256':file_sha256(Path(__file__).with_name('e7_subsets.py')),
        'numpy_version':np.__version__,'python_version':platform.python_version()}


def fit_subset(objects,subsets,key,manifest):
    selection=json.loads(Path(subsets).read_text())
    if file_sha256(manifest)!=selection['manifest_sha256']:raise ValueError('Frozen manifest hash mismatch')
    ids=selection['subsets'][key]
    if ids!=sorted(ids) or not ids:raise ValueError('IDs must be sorted and nonempty')
    id_hash=train_ids_sha256(ids)
    if 'train_ids_sha256' in selection and selection['train_ids_sha256'][key]!=id_hash:raise ValueError('Subset ID hash mismatch')
    rows=json.loads(Path(manifest).read_text())['objects'];lookup={r['object_id']:r for r in rows}
    if len(lookup)!=len(rows):raise ValueError('Duplicate manifest IDs')
    chosen=[lookup[i] for i in ids]
    if any(r['split']!='train' or not r['seen'] for r in chosen):raise ValueError('Nontrain/unseen ID requested')
    mean,components,audit=pca_fit(chosen,objects)
    audit.update(subset_key=key,subsets_file_sha256=file_sha256(subsets),manifest_sha256=file_sha256(manifest))
    status=Path(objects).parent/'status.json'
    if status.exists():
        s=json.loads(status.read_text());audit['dataset_calibration_sha256']=s.get('calibration_sha256')
    return mean,components,audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('objects','subsets','output'):p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--key',choices=['p025','p050','p100'],required=True);p.add_argument('--manifest',type=Path)
    args=p.parse_args();manifest=args.manifest or args.objects.parent/'bulk500.json'
    sidecar=args.output.with_suffix('.json')
    if args.output.exists() or sidecar.exists():raise ValueError('Refusing to overwrite PCA artifacts')
    mean,components,audit=fit_subset(args.objects,args.subsets,args.key,manifest)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('xb') as f:np.savez(f,mean=mean,components=components)
    audit['pca_sha256']=file_sha256(args.output)
    sidecar.write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({k:audit[k] for k in ('subset_key','train_ids_sha256','visible_train_points','explained_variance_ratio_64')}))

if __name__=='__main__':main()
