from pathlib import Path
import time,json,hashlib
import numpy as np
from srepair.preprocess.render import load_asset,make_cameras,render_asset
from srepair.preprocess.visibility import subpixel_visibility,feat_vis,prompt_vis
from srepair.preprocess.prompts_click import choose_views,choose_clicks

def nodes(node,path=''):
    path=path+'/'+node['name']
    if 'maskId' in node: yield node,path
    for child in node.get('children',[]): yield from nodes(child,path)

def prepare(item,args,manifest):
    start=time.perf_counter();params=manifest['params'];oid=item['object_id'];out=args.output/'objects'/oid;out.mkdir(parents=True,exist_ok=True)
    seed=manifest['seed'];asset=load_asset(args.source_root/item['mesh'],args.source_root/item['annotation'],params['N'],seed)
    cameras=make_cameras(asset['vertices'],params['image_size'],params['azimuths'],params['elevations'],params['occupancy'])
    rgb,depths,faces=render_asset(asset,out,cameras)
    visibility=subpixel_visibility(asset['points'],asset['vertices'],asset['faces'],cameras,params['tau'])
    pixels=[np.where(f>=0,asset['face_labels'][np.maximum(f,0)],-1) for f in faces]
    instances=[];excluded=[];click_records=[]
    used=set()
    for root in asset['annotation']['hierarchyList']:
        for node,path in nodes(root):
            mid=int(node['maskId'])
            if mid in used: continue
            used.add(mid);mask=asset['point_labels']==mid;size=int(mask.sum())
            if node['name'].lower()=='other' or size<24 or size>.95*len(mask):
                excluded.append({'instance_id':mid,'path':path,'reason':'other or sampled size outside [24, .95N]','points':size});continue
            try:
                views=choose_views([int((p==mid).sum()) for p in pixels],params['V'])
                records=[]
                for view in views:
                    rng=np.random.default_rng([seed,mid,view]);clicks=choose_clicks(pixels[view]==mid,params['C'],params['d'],rng)
                    c=cameras[view];K=np.array(c['K']);R=np.array(c['R']);t=np.array(c['t']);cs=[]
                    for x,y in clicks:
                        z=depths[view][int(y),int(x)];cam=np.array([(x+.5-K[0,2])/K[0,0],(y+.5-K[1,2])/K[1,1],1])*z;world=(cam-t)@R
                        nearest=int(np.linalg.norm(asset['points']-world,axis=1).argmin())
                        cs.append({'pixel_xy':[float(x),float(y)],'xyz':world.tolist(),'point_index':nearest,'point_index_is_nearest_only':True,'snap_distance':float(np.linalg.norm(asset['points'][nearest]-world))})
                    records.append({'view':view,'clicks':cs})
            except ValueError as exc:
                excluded.append({'instance_id':mid,'path':path,'reason':str(exc),'points':size});continue
            name=node['name'].strip().lower()
            instances.append({'instance_id':mid,'name':name,'source_path':path,'source_node_id':node.get('nodeId')})
            click_records.append({'instance_id':mid,'views':views,'per_view':records,'seed':seed,'GT_assisted':True})
    if not instances: raise ValueError('No eligible and clickable leaf instances')
    gt=np.array([asset['point_labels']==x['instance_id'] for x in instances],np.uint8)
    click_vis=np.array([prompt_vis(visibility,x['views']) for x in click_records])
    arrays={'points':asset['points'].astype(np.float32),'gt_mask_instance':gt,'feat_vis':feat_vis(visibility).astype(np.uint8),'prompt_vis_click':click_vis.astype(np.uint8),'visibility_by_view':visibility.astype(np.uint8),'sample_face_ids':asset['point_face_ids']}
    for name,value in arrays.items():np.save(out/(name+'.npy'),value)
    meta={'object_id':oid,'category':item['category'],'split':'edit_holdout','seen':True,'instance_targets':instances,'params':params,'normalization':asset['normalization'],'excluded_instances':excluded,'seeds':{'sample':seed,'click':seed},'scope':'Frozen new seen-category objects; click-only extension; no model evaluation','mesh_sha256':hashlib.sha256((args.source_root/item['mesh']).read_bytes()).hexdigest(),'annotation_sha256':hashlib.sha256((args.source_root/item['annotation']).read_bytes()).hexdigest()}
    (out/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    (out/'clicks.json').write_text(json.dumps({'instances':click_records},indent=2)+'\n')
    return asset,rgb,cameras,visibility,click_records,meta,time.perf_counter()-start
