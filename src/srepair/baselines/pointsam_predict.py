"""Point-SAM inference without GT arrays; test access requires an intent log.

Run via python -m srepair.baselines.pointsam_predict --help.
"""
from pathlib import Path
import argparse
import json
import time
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.special import expit
from srepair.eval.predictions import write_prediction, file_sha256
from srepair.eval.test_access import log_test_access, require_test_access
from .pointsam_adapter import PointSamAdapter,exact_clicks
from .pointsam_backend import OfficialPointSamBackend


def project(points,camera):
    # Same formula as preprocess.visibility.project, without its unused numba
    # rasterization dependency in this inference-only entry point.
    R,t,K=map(np.asarray,(camera['R'],camera['t'],camera['K']))
    cp=np.asarray(points)@R.T+t
    xy=cp[:,:2]/cp[:,2:]*np.diag(K)[:2]+K[:2,2]
    inside=(cp[:,2]>0)&(xy[:,0]>=0)&(xy[:,0]<camera['width'])&(xy[:,1]>=0)&(xy[:,1]<camera['height'])
    return xy,cp[:,2],inside


def lifted_rgb(folder,points):
    cameras=json.loads((folder/'cameras.json').read_text())['views']
    visibility=np.load(folder/'visibility_by_view.npy',allow_pickle=False)
    if visibility.shape!=(len(cameras),len(points)):
        raise ValueError('RGB visibility/camera/point mismatch')
    total=np.zeros((len(points),3),np.float64);count=np.zeros(len(points),np.int32)
    for vi,camera in enumerate(cameras):
        xy,_,inside=project(points,camera)
        visible=visibility[vi].astype(bool)&inside
        image=np.asarray(Image.open(folder/'rgb'/f'view_{vi:02d}.png').convert('RGB'),np.float32)/255
        for c in range(3):
            total[visible,c]+=map_coordinates(image[:,:,c],[xy[visible,1]-.5,xy[visible,0]-.5],
                                               order=1,mode='nearest')
        count[visible]+=1
    rgb=(total/np.maximum(count[:,None],1)).astype(np.float32);rgb[count==0]=.5
    return rgb,{'rgb_source':'visible rendered RGB; bilinear pixel-center lift; mean over views',
                'unseen_rgb':.5,'unseen_points':int((count==0).sum())}


def logits_to_probability(logits):
    """Preserve official logits>0 under the shared evaluator's p>=0.5 rule."""
    logits=np.asarray(logits,np.float32)
    p=expit(logits).astype(np.float32)
    p[(logits<=0)&(p>=.5)]=np.nextafter(np.float32(.5),np.float32(0))
    return p


def train_pilot_folders(root,limit,split='train',*,test_access=None):
    if split not in ('train','val','test'): raise ValueError('Unknown inference split')
    if split=='test': require_test_access(root,test_access)
    groups={}
    for folder in sorted(root.iterdir()):
        if not (folder/'meta.json').exists(): continue
        meta=json.loads((folder/'meta.json').read_text())
        if meta['split']==split and (split=='test' or meta['seen']):
            if type(meta['seen']) is not bool: raise ValueError('Object seen flag must be boolean')
            if split=='test': test_access.validate_meta(meta)
            groups.setdefault(meta['category'],[]).append(folder)
    if limit==0: limit=sum(map(len,groups.values()))
    result=[]
    while len(result)<limit:
        changed=False
        for category in sorted(groups):
            if groups[category]: result.append(groups[category].pop(0));changed=True
            if len(result)==limit: break
        if not changed: break
    if len(result)!=limit: raise ValueError('Not enough eligible objects')
    return result


def test_manifest(path, synthetic):
    """Read split metadata only; bind the entire registered test object set."""
    digest=file_sha256(path)
    document=json.loads(path.read_text())
    if synthetic != (document.get('synthetic_test') is True):
        raise ValueError('Test manifest synthetic marker differs from --synthetic-test')
    rows=[r for r in document['objects'] if r['split']=='test']
    registered={}
    for row in rows:
        oid=row['object_id']
        if (not isinstance(oid,str) or Path(oid).name!=oid or oid in ('','.','..')
                or oid in registered or type(row['seen']) is not bool
                or not isinstance(row['category'],str) or not row['category'].strip()):
            raise ValueError('Invalid or duplicate registered test object')
        registered[oid]={'category':row['category'],'seen':row['seen']}
    if not registered or file_sha256(path)!=digest:
        raise ValueError('Empty or changing test manifest')
    return registered,digest


def predict_object(folder,out,backend,top_k=4,neutral_rgb=False,split='train',bundle_root=None,*,test_access=None):
    if split=='test': require_test_access(folder.parent,test_access)
    started=time.perf_counter();meta=json.loads((folder/'meta.json').read_text())
    if split not in ('train','val','test') or (split!='test' and not meta['seen']) or meta['split']!=split:
        raise ValueError('Only the explicitly requested eligible split is permitted')
    if split=='test': test_access.validate_meta(meta)
    points=np.load(folder/'points.npy',allow_pickle=False)
    clicks=json.loads((folder/'clicks.json').read_text())
    if neutral_rgb: rgb,rgb_record=np.full(points.shape,.5,np.float32),{'rgb_source':'neutral_gray_timing_only'}
    else: rgb,rgb_record=lifted_rgb(folder,points)
    adapter=PointSamAdapter(backend);encode_started=time.perf_counter()
    adapter.set_pointcloud(points,rgb);encode_seconds=time.perf_counter()-encode_started
    raw=np.load(folder/'raw_prompt_text_logit.npy',allow_pickle=False)
    vis=np.load(folder/'feat_vis.npy',allow_pickle=False)
    if raw.shape!=(len(meta['set_targets']),len(points)): raise ValueError('Text target order/shape mismatch')
    records={};arrays={}
    for mode in ['mask','topk']:
        predictions=[];rows=[]
        for i,target in enumerate(meta['set_targets']):
            logits,record=adapter.text(raw[i],vis,mode,top_k)
            predictions.append(logits);rows.append({'name':target['name'],**record})
        arrays[f'text_{mode}_logits.npy']=np.asarray(predictions,np.float32)
        records[f'text_{mode}']=rows
    predictions=[];rows=[]
    for target in meta['instance_targets']:
        logits,record=adapter.click(clicks,target['instance_id'])
        predictions.append(logits);rows.append({'instance_id':target['instance_id'],**record})
    arrays['click_logits.npy']=np.asarray(predictions,np.float32);records['click']=rows
    out.mkdir(parents=True,exist_ok=False)
    for name,a in arrays.items(): np.save(out/name,a,allow_pickle=False)
    if bundle_root is not None:
        # Click predictions are shared, duplicated byte-identically so each
        # method directory can be evaluated under the common both-protocol API.
        for mode in ['mask','topk']:
            write_prediction(bundle_root/mode/'text',folder,'text',logits_to_probability(arrays[f'text_{mode}_logits.npy']))
            write_prediction(bundle_root/mode/'click',folder,'click',logits_to_probability(arrays['click_logits.npy']))
    result={'object_id':meta['object_id'],'category':meta['category'],'split':meta['split'],
            'seen':meta['seen'],'points':len(points),'encode_seconds':encode_seconds,
            'seconds':time.perf_counter()-started,'GT_read':False,'binary_mask_rule':'logits > 0',
            'rgb':rgb_record,'normalization':{'center':adapter.normalization.center.tolist(),
              'scale':adapter.normalization.scale},'predictions':records}
    (out/'prediction.json').write_text(json.dumps(result,indent=2))
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['data','out','source','checkpoint']: parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--limit',type=int,default=None,help='Train/val default 10; test requires 0 (all objects)')
    parser.add_argument('--top-k',type=int,default=4)
    parser.add_argument('--split',choices=['train','val','test'],default='train')
    parser.add_argument('--test-reason',help='Required for frozen test execution; logged before discovery')
    parser.add_argument('--manifest',type=Path,help='Required for test; binds all test IDs, category and seen status')
    parser.add_argument('--run-log',type=Path,help='Append-only test log; defaults to docs/test_run_log.jsonl')
    parser.add_argument('--synthetic-test',action='store_true',help='Marked synthetic objects only; requires --run-log')
    parser.add_argument('--num-groups',type=int,default=512);parser.add_argument('--group-size',type=int,default=64)
    parser.add_argument('--threads',type=int,default=4);parser.add_argument('--device',default='cpu')
    parser.add_argument('--portable',action='store_true');parser.add_argument('--neutral-rgb',action='store_true')
    args=parser.parse_args(argv)
    if args.limit is None: args.limit=0 if args.split=='test' else 10
    if args.split=='test' and args.limit!=0:
        raise ValueError('Test Point-SAM requires --limit 0 (the complete registered test split)')
    if args.split!='test' and (args.test_reason is not None or args.run_log is not None or args.synthetic_test):
        raise ValueError('Test logging flags require --split test')
    access=None;registered=None;manifest_hash=None;checkpoint_hash=None
    if args.split=='test':
        if not args.test_reason or not args.test_reason.strip():
            raise ValueError('Test requires a frozen configuration and a descriptive --test-reason')
        if args.manifest is None:
            raise ValueError('Test Point-SAM requires --manifest for complete split verification')
        registered,manifest_hash=test_manifest(args.manifest,args.synthetic_test)
        checkpoint_hash=file_sha256(args.checkpoint)
        access=log_test_access(args.data,args.test_reason,{
            'entry_point':'srepair.baselines.pointsam_predict','split':'test',
            'objects':str(args.data.resolve()),'output':str(args.out.resolve()),
            'source':str(args.source.resolve()),'checkpoint':str(args.checkpoint.resolve()),
            'limit':args.limit,'top_k':args.top_k,'num_groups':args.num_groups,
            'group_size':args.group_size,'threads':args.threads,'device':args.device,
            'portable':args.portable,'neutral_rgb':args.neutral_rgb,
            'manifest':str(args.manifest.resolve()),'manifest_sha256':manifest_hash,
            'registered_test_objects':registered,'checkpoint_sha256':checkpoint_hash,
        },log_path=args.run_log,synthetic=args.synthetic_test)
    elif args.manifest is not None:
        raise ValueError('--manifest is used only with --split test in this inference entry')
    folders=train_pilot_folders(args.data,args.limit,args.split,test_access=access)
    if access is not None:
        actual={}
        for folder in folders:
            meta=json.loads((folder/'meta.json').read_text())
            if meta['object_id']!=folder.name or meta['object_id'] in actual:
                raise ValueError('Test object directory/ID mismatch or duplicate')
            actual[meta['object_id']]={k:meta[k] for k in ('category','seen')}
        if actual!=registered or file_sha256(args.manifest)!=manifest_hash:
            raise ValueError('Discovered test objects/category/seen differ from the fixed manifest')
    args.out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    import torch
    torch.manual_seed(0)
    backend=OfficialPointSamBackend(args.source,args.checkpoint,args.device,args.portable,
                                   args.num_groups,args.group_size,args.threads)
    if access is not None and file_sha256(args.checkpoint)!=checkpoint_hash:
        raise ValueError('Test checkpoint changed after logging')
    config={**backend.info,'selection':f'seen_{args.split}; sorted category round-robin; sorted object_id',
      'object_ids':[f.name for f in folders],'top_k':args.top_k,'GT_read':False,'seed':0,
      'checkpoint_sha256':file_sha256(args.checkpoint),
      'purpose':'interface/timing only' if args.split=='train' else 'seen-val text adaptation comparison; not test',
      'text_unknown_mask_evidence':'negative','prediction_bundle':'predictions/{mask,topk}/{text,click}',
      'source':str(args.source.resolve()),'data':str(args.data.resolve())}
    if access is not None:
        config.update(selection='test seen and unseen; sorted category round-robin; sorted object_id',
                      purpose='logged frozen test inference; no GT arrays',test_log_entry=access.entry,
                      synthetic_test=args.synthetic_test,manifest=str(args.manifest.resolve()),
                      manifest_sha256=manifest_hash,registered_test_objects=registered)
    (args.out/'config.json').write_text(json.dumps(config,indent=2))
    rows=[]
    for folder in folders:
        row=predict_object(folder,args.out/'objects'/folder.name,backend,args.top_k,args.neutral_rgb,
                           args.split,args.out/'predictions',test_access=access)
        rows.append(row);print(json.dumps({k:row[k] for k in ['object_id','category','seconds','encode_seconds']}),flush=True)
    summary={'completed_objects':len(rows),'seconds':time.perf_counter()-started,'GT_read':False,
      'text_targets':sum(len(r['predictions']['text_mask']) for r in rows),
      'click_targets':sum(len(r['predictions']['click']) for r in rows),'status':'complete'}
    if access is not None:
        if file_sha256(args.manifest)!=manifest_hash:
            raise ValueError('Test manifest changed during inference')
        summary.update(test_split_executed=True,synthetic_test=args.synthetic_test,
                       real_test_inputs_read=not args.synthetic_test,
                       complete_registered_test_split=True,manifest_sha256=manifest_hash,
                       groups={group:{'completed_objects':sum(r['seen'] is seen for r in rows),
                               'text_targets':sum(len(r['predictions']['text_mask']) for r in rows if r['seen'] is seen),
                               'click_targets':sum(len(r['predictions']['click']) for r in rows if r['seen'] is seen)}
                               for group,seen in (('seen',True),('unseen',False))})
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)


if __name__=='__main__': main()
