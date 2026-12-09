"""Build a real, reproducible Day-1 development handoff without fitting models.

Source roots and pretrained checkpoint paths are explicit arguments. Objects
are sampled once; all arrays share that ordering. Failed objects are recorded,
never replaced based on segmentation performance. No official split is frozen.
"""
import argparse,json,sys,time,hashlib,traceback
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from srepair.preprocess.render import load_asset,make_cameras,render_asset
from srepair.preprocess.visibility import subpixel_visibility,feat_vis,prompt_vis,project
from srepair.preprocess.prompts_click import choose_views,choose_clicks
from srepair.preprocess.lift import lift_soft_prob
from srepair.preprocess.simulate import simulate_prompt

TEXT_MAP={'surface panel':'tabletop.','leg':'legs.','foot':'feet.','support rod':'support rod.','shade cover':'lampshade.','socket':'light socket.','pole':'pole.','base':'base.','light bulb':'light bulb.','bulb':'light bulb.'}


def save_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2))


def nodes(node,path=''):
    path=path+'/'+node['name']
    if 'maskId' in node: yield node,path
    for child in node.get('children',[]): yield from nodes(child,path)


def metric(prob,gt):
    p=np.asarray(prob)>.5;g=np.asarray(gt,bool);tp=int((p&g).sum())
    return {'iou':tp/max(int((p|g).sum()),1),'precision':tp/max(int(p.sum()),1),'recall':tp/max(int(g.sum()),1),'selected_points':int(p.sum()),'target_points':int(g.sum())}


def build(item,args,manifest,models):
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
    names=sorted(set(x['name'] for x in instances));sets=[{'name':name,'instance_ids':[x['instance_id'] for x in instances if x['name']==name],'text':TEXT_MAP.get(name,name+'.')} for name in names]
    # Set targets include ALL same-name source leaves, even leaves not eligible as click targets.
    all_names={}
    for root in asset['annotation']['hierarchyList']:
        for node,path in nodes(root): all_names.setdefault(node['name'].strip().lower(),set()).add(int(node['maskId']))
    for target in sets: target['instance_ids']=sorted(all_names[target['name']])
    inst_gt=np.array([asset['point_labels']==x['instance_id'] for x in instances],np.uint8)
    set_gt=np.array([np.isin(asset['point_labels'],x['instance_ids']) for x in sets],np.uint8)
    all_vis=feat_vis(visibility);click_vis=np.array([prompt_vis(visibility,x['views']) for x in click_records])
    n=len(asset['points']);text_acc=np.zeros((len(sets),n),np.float64);text_vote=np.zeros_like(text_acc);click_acc=np.zeros((len(instances),n),np.float64);click_vote=np.zeros_like(click_acc)
    text_records=[{'name':x['name'],'text':x['text'],'views':[]} for x in sets]
    click_predictions=[];timings=[]
    prompt_model,dino=models
    for vi,view_rgb in enumerate(rgb):
        t=time.perf_counter();prompt_model.set_image(view_rgb);encode=time.perf_counter()-t
        t=time.perf_counter()
        for si,target in enumerate(sets):
            probability,record=prompt_model.text(target['text'],category=item['category'],policy=manifest.get('text_policy','original__all__quality'));text_records[si]['views'].append({'view':vi,**record})
            # A one-view lift is a masked contribution; final denominator counts all visible views.
            maps={vi:probability};text_acc[si]+=lift_soft_prob(maps,asset['points'],cameras,visibility,[vi],'logit_mean');text_vote[si]+=lift_soft_prob({vi:probability>.5},asset['points'],cameras,visibility,[vi],'vote')
        for ii,record in enumerate(click_records):
            if vi not in record['views']: continue
            click_info=next(x for x in record['per_view'] if x['view']==vi);coords=np.array([x['pixel_xy'] for x in click_info['clicks']],np.float32)
            probability,candidates=prompt_model.segment(clicks=coords)
            click_acc[ii]+=lift_soft_prob({vi:probability},asset['points'],cameras,visibility,[vi],'logit_mean');click_vote[ii]+=lift_soft_prob({vi:probability>.5},asset['points'],cameras,visibility,[vi],'vote')
            click_predictions.append({'instance_id':record['instance_id'],'view':vi,**candidates})
        timings.append({'view':vi,'sam_encode_seconds':encode,'prompts_seconds':time.perf_counter()-t})
        print(f'{oid[:6]} view {vi+1}/{len(cameras)}: {len(sets)} text targets',flush=True)
    denominator=np.maximum(visibility.sum(0),1)
    text_acc=(text_acc/denominator).astype(np.float32);text_vote=(text_vote/denominator).astype(np.float32)
    for ii,record in enumerate(click_records):
        count=np.maximum(visibility[record['views']].sum(0),1);click_acc[ii]/=count;click_vote[ii]/=count
    t=time.perf_counter();features=__import__('srepair.preprocess.dino',fromlist=['lift_dino']).lift_dino(rgb,asset['points'],cameras,visibility,dino);dino_seconds=time.perf_counter()-t
    simtext=np.array([simulate_prompt(g,all_vis,np.random.default_rng([seed,si,11]),**manifest['simulator']) for si,g in enumerate(set_gt)])
    simclick=np.array([simulate_prompt(g,click_vis[ii],np.random.default_rng([seed,ii,22]),**manifest['simulator']) for ii,g in enumerate(inst_gt)])
    arrays={'points':asset['points'].astype(np.float32),'gt_mask_set':set_gt,'gt_mask_instance':inst_gt,'feat_vis':all_vis.astype(np.uint8),'prompt_vis_click':click_vis.astype(np.uint8),'raw_prompt_text_logit':text_acc,'raw_prompt_text_vote':text_vote,'raw_prompt_click_logit':click_acc.astype(np.float32),'raw_prompt_click_vote':click_vote.astype(np.float32),'sim_prompt_text':simtext,'sim_prompt_click':simclick,'dino_feat':features,'visibility_by_view':visibility.astype(np.uint8),'sample_face_ids':asset['point_face_ids']}
    for name,value in arrays.items(): np.save(out/f'{name}.npy',value)
    meta={'text_policy':manifest.get('text_policy','original__all__quality'),'object_id':oid,'category':item['category'],'split':item.get('split','train'),'seen':item.get('seen',True),'development_only':item.get('development_only',True),'excluded_from_final_test':item.get('development_only',True),'granularity_level':'annotated_mask_leaf','set_targets':sets,'instance_targets':instances,'params':{k:params[k] for k in ('K','tau','V','C','d')},'prob_definition':{'main':'logit_mean','secondary':'vote','main_formula':'mean_over_visible_views(sigmoid(logit)); NOT sigmoid(mean(logit))'},'seeds':{'sample':seed,'click':seed,'simulator':seed},'normalization':asset['normalization'],'visibility_method':'exact_subpixel_camera_z_from_mesh','excluded_instances':excluded,'models':{**prompt_model.model_info,'dino':'dinov2_vits14'},'model_provenance':getattr(args,'model_provenance',None),'mesh_sha256':hashlib.sha256((args.source_root/item['mesh']).read_bytes()).hexdigest(),'annotation_sha256':hashlib.sha256((args.source_root/item['annotation']).read_bytes()).hexdigest(),'manifest_sha256':hashlib.sha256(args.manifest.read_bytes()).hexdigest(),'render_materials':[{'textured':v[4],'faces':len(v[0].faces)} for v in asset['meshes']]}
    save_json(out/'meta.json',meta);save_json(out/'clicks.json',{'instances':click_records,'SAM_outputs':click_predictions});save_json(out/'detections.json',{'set_targets':text_records})
    diagnostics=manifest.get('diagnostics',True)
    metrics={'text':[{'name':x['name'],**metric(text_acc[i],set_gt[i])} for i,x in enumerate(sets)],'click':[{'instance_id':x['instance_id'],**metric(click_acc[i],inst_gt[i])} for i,x in enumerate(instances)]} if diagnostics else None
    collisions=[]
    for i in range(len(sets) if diagnostics else 0):
        for j in range(i):
            if np.array_equal(text_acc[i]>.5,text_acc[j]>.5) and not np.array_equal(set_gt[i],set_gt[j]):
                collisions.append({'targets':[sets[j]['name'],sets[i]['name']],'soft_mae':float(np.abs(text_acc[i]-text_acc[j])[all_vis].mean()),'empty':bool(not (text_acc[i]>.5).any())})
    norms=features/np.maximum(np.linalg.norm(features,axis=1,keepdims=True),1e-8);quality=[]
    for ii,target in enumerate(instances[:3] if diagnostics else []):
        valid=np.flatnonzero(inst_gt[ii].astype(bool)&all_vis)
        if not len(valid):continue
        anchor=int(valid[0]);similarity=norms@norms[anchor];eligible=all_vis&(np.linalg.norm(asset['points']-asset['points'][anchor],axis=1)>.05);similarity[~eligible]=-np.inf;nearest=np.argsort(-similarity)[:min(20,int(eligible.sum()))]
        quality.append({'instance_id':target['instance_id'],'anchor':anchor,'neighbors':nearest.tolist(),'same_instance_fraction':float(inst_gt[ii,nearest].mean()) if len(nearest) else None,'scope':'Qualitative diagnostic; not a semantic quality acceptance threshold'})
    summary={'object_id':oid,'category':item['category'],'state':'complete','seconds':time.perf_counter()-start,'timings':timings,'dino_seconds':dino_seconds,'set_targets':len(sets),'instance_targets':len(instances),'coverage':float(all_vis.mean()),'metrics':metrics,'hard_prompt_collisions':collisions,'dino_neighbors':quality,'diagnostics_enabled':diagnostics,'note':'Preprocessing outputs, not repair model benchmark results; poor text outputs retained; diagnostics disabled for frozen bulk data'}
    save_json(out/'quality.json',summary)
    sheet=Image.new('RGB',(224*4,244*2),'white');draw=ImageDraw.Draw(sheet)
    for vi,image in enumerate(rgb):
        sheet.paste(Image.fromarray(image).resize((224,224)),((vi%4)*224,(vi//4)*244+20));draw.text(((vi%4)*224+4,(vi//4)*244+4),f'{oid[:6]} view {vi}',fill='black')
    sheet.save(out/'preview.jpg');return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu');parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--source-root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--weights',type=Path,required=True);parser.add_argument('--dino-source',type=Path,required=True);parser.add_argument('--limit',type=int);parser.add_argument('--only');parser.add_argument('--resume',action='store_true')
    parser.add_argument('--detector-path',type=Path);parser.add_argument('--sam-checkpoint',type=Path);parser.add_argument('--sam-type',choices=['vit_b','vit_l','vit_h'],default='vit_b');parser.add_argument('--detector-id',default='IDEA-Research/grounding-dino-tiny');parser.add_argument('--detector-revision');parser.add_argument('--threshold',type=float,default=.25)
    args=parser.parse_args();manifest=json.loads(args.manifest.read_text());args.output.mkdir(parents=True,exist_ok=True)
    import torch
    from srepair.preprocess.prompts_text import GroundedSAM
    from srepair.preprocess.dino import load_dino
    torch.set_num_threads(4);torch.manual_seed(manifest['seed'])
    detector_path=args.detector_path or args.weights/'grounding-dino-tiny'
    sam_path=args.sam_checkpoint or args.weights/'sam_vit_b_01ec64.pth'
    if args.sam_type!='vit_b' and args.sam_checkpoint is None: raise ValueError('Explicit --sam-checkpoint required for non-default SAM')
    from srepair.preprocess.prompt_rerun import model_provenance
    args.model_provenance=model_provenance(detector_path,sam_path,args.detector_id,args.detector_revision,args.sam_type,args.device,args.threshold,strict=False)
    models=(GroundedSAM(detector_path,sam_path,device=args.device,threshold=args.threshold,sam_type=args.sam_type,detector_id=args.detector_id,detector_revision=args.detector_revision),load_dino(args.dino_source,args.weights/'dinov2_vits14_pretrain.pth',device=args.device))
    items=manifest['objects'];items=[x for x in items if x['object_id']==args.only] if args.only else items
    if args.limit:items=items[:args.limit]
    results=[]
    for item in items:
        old=args.output/'objects'/item['object_id']/'quality.json'
        if args.resume and old.exists():
            saved_meta=json.loads((old.parent/'meta.json').read_text())
            if saved_meta.get('manifest_sha256') != hashlib.sha256(args.manifest.read_bytes()).hexdigest():
                raise ValueError('Resume refused: manifest changed; use a new output directory')
            if saved_meta.get('model_provenance') != args.model_provenance:
                raise ValueError('Resume refused: model provenance changed or missing; use a new output directory')
            results.append(json.loads(old.read_text()));continue
        try: result=build(item,args,manifest,models)
        except Exception as exc:
            result={'object_id':item['object_id'],'state':'failed','error':str(exc),'traceback':traceback.format_exc()};print(result['traceback'],flush=True)
        results.append(result);save_json(args.output/'batch_status.json',results);print('OBJECT',item['object_id'],result['state'],flush=True)
    save_json(args.output/'batch_status.json',results)
    return int(any(x['state']!='complete' for x in results))

if __name__=='__main__':sys.exit(main())
