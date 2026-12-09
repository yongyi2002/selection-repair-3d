"""Deterministic textured CPU rendering for PartNeXt GLB assets.

Diffuse/material colors only; transparent and multiply-instanced geometry are
rejected. This is not a photorealistic PBR renderer. Mesh order is preserved
for PartNeXt face annotations.
"""
from pathlib import Path
import json
import numpy as np
import trimesh
from PIL import Image
from numba import njit


def load_asset(mesh_path,annotation_path,n=2048,seed=20261124):
    scene = trimesh.load(mesh_path,force='scene',process=False)
    annotation = json.loads(Path(annotation_path).read_text())
    meshes=[]
    for name,geo in scene.geometry.items():
        nodes=scene.graph.geometry_nodes[name]
        if len(nodes)!=1: raise ValueError('Multiply-instanced geometry needs explicit annotation mapping')
        mesh=geo.copy();matrix,_=scene.graph[nodes[0]];mesh.apply_transform(matrix);meshes.append(mesh)
    counts=[len(m.faces) for m in meshes]
    expected=[annotation['mesh_face_num'][str(i)] for i in range(len(annotation['mesh_face_num']))]
    if counts!=expected: raise ValueError('Annotation/geometry face counts differ')
    merged=trimesh.util.concatenate(meshes)
    center=merged.bounds.mean(axis=0);scale=float(np.ptp(merged.vertices,axis=0).max())
    if scale<=0: raise ValueError('Degenerate asset')
    points,face_ids=trimesh.sample.sample_surface(merged,n,seed=seed)
    points=(points-center)/scale
    offsets=np.r_[0,np.cumsum(counts)]
    labels=np.full(len(merged.faces),-1,np.int32)
    for key,regions in annotation['masks'].items():
        for gi,faces in regions.items():
            gi=int(gi);local=np.asarray(faces,int)
            if np.any(local<0) or np.any(local>=counts[gi]): raise ValueError('Invalid face label index')
            ix=local+offsets[gi]
            if np.any(labels[ix]>=0): raise ValueError('Overlapping leaf labels')
            labels[ix]=int(key)
    visuals=[]
    for mesh in meshes:
        uv=np.zeros((len(mesh.vertices),2),np.float64)
        tex=np.full((1,1,3),180,np.uint8)
        colors=np.full((len(mesh.faces),3),180,np.uint8)
        textured=False
        if mesh.visual.kind=='texture':
            material=mesh.visual.material
            if getattr(material,'alphaMode','OPAQUE') not in (None,'OPAQUE'): raise ValueError('Transparent material not supported by opaque renderer')
            image=getattr(material,'baseColorTexture',None)
            if image is None: image=getattr(material,'image',None)
            if image is not None and mesh.visual.uv is not None:
                tex=np.array(image.convert('RGB'));uv=np.asarray(mesh.visual.uv,np.float64);textured=True
                factor=getattr(material,'baseColorFactor',None)
                if factor is not None: tex=(tex.astype(float)*np.asarray(factor)[:3]/255.).clip(0,255).astype(np.uint8)
            else:
                factor=getattr(material,'baseColorFactor',None)
                if factor is None: factor=getattr(material,'diffuse',None)
                if factor is not None:
                    colors[:]=np.asarray(factor)[:3].clip(0,255).astype(np.uint8)
                # An untextured PBR material may have no color factor. Keep the
                # documented neutral gray instead of calling to_color(), whose
                # detached ColorVisuals can have no associated face count.
        elif mesh.visual.kind in ('face','vertex'):
            colors=np.asarray(mesh.visual.face_colors[:,:3],np.uint8)
        mesh.vertices=(mesh.vertices-center)/scale
        visuals.append((mesh,uv,tex,colors,textured))
    return dict(meshes=visuals,vertices=(merged.vertices-center)/scale,faces=np.asarray(merged.faces),face_labels=labels,points=points,point_face_ids=face_ids,point_labels=labels[face_ids],annotation=annotation,normalization={'center':center.tolist(),'scale':scale})


def make_cameras(vertices,image_size=448,azimuths=(0,90,180,270),elevations=(25,-20),occupancy=.82):
    f=image_size*420/448
    radius=max(float(np.linalg.norm(vertices,axis=1).max()),1e-6)
    distance=radius/np.sin(np.arctan(occupancy*image_size/2/f))
    cameras=[]
    for elevation in elevations:
        for azimuth in azimuths:
            a,e=np.deg2rad([azimuth,elevation]);eye=distance*np.array([np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)])
            z=-eye/np.linalg.norm(eye);x=np.cross(z,[0.,1.,0.]);x/=np.linalg.norm(x);y=np.cross(z,x);R=np.stack([x,y,z]);t=-R@eye
            cameras.append({'view':len(cameras),'R':R.tolist(),'t':t.tolist(),'eye':eye.tolist(),'K':[[f,0,image_size/2],[0,f,image_size/2],[0,0,1]],'width':image_size,'height':image_size,'azimuth':azimuth,'elevation':elevation,'pixel_centers':'integer + 0.5','depth':'positive camera z; background 0'})
    return cameras


@njit(cache=True)
def _raster(screen,z,faces,uv,texture,colors,textured,light,offset,depth,face_map,rgb):
    height,width=depth.shape
    for j in range(len(faces)):
        ids=faces[j];a,b,c=screen[ids[0]],screen[ids[1]],screen[ids[2]];za,zb,zc=z[ids[0]],z[ids[1]],z[ids[2]]
        if min(za,zb,zc)<=0: continue
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-10: continue
        xmin=max(int(np.floor(min(a[0],b[0],c[0]))),0);xmax=min(int(np.ceil(max(a[0],b[0],c[0]))),width-1)
        ymin=max(int(np.floor(min(a[1],b[1],c[1]))),0);ymax=min(int(np.ceil(max(a[1],b[1],c[1]))),height-1)
        for iy in range(ymin,ymax+1):
            for ix in range(xmin,xmax+1):
                x,y=ix+.5,iy+.5
                w0=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/den
                w1=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/den;w2=1-w0-w1
                if min(w0,w1,w2)<-1e-8: continue
                inv=w0/za+w1/zb+w2/zc
                if inv<=0: continue
                zz=1/inv
                if zz>=depth[iy,ix]: continue
                depth[iy,ix]=zz;face_map[iy,ix]=offset+j
                if textured:
                    u=(w0/za*uv[ids[0],0]+w1/zb*uv[ids[1],0]+w2/zc*uv[ids[2],0])/inv
                    v=(w0/za*uv[ids[0],1]+w1/zb*uv[ids[1],1]+w2/zc*uv[ids[2],1])/inv
                    tx=min(int((u%1)*texture.shape[1]),texture.shape[1]-1);ty=min(int((1-v%1)*texture.shape[0]),texture.shape[0]-1)
                    color=texture[ty,tx]
                else: color=colors[j]
                for channel in range(3): rgb[iy,ix,channel]=np.uint8(color[channel]*light[j])


def render_asset(asset,out_dir,cameras):
    folder=Path(out_dir)
    for sub in ('rgb','depth','face_ids','gt_parts'): (folder/sub).mkdir(parents=True,exist_ok=True)
    rgb_views=[];depths=[];face_maps=[]
    palette=np.array([[220,60,50],[40,150,220],[60,180,80],[230,170,40],[165,80,200],[40,190,180],[200,90,150],[100,110,220]],np.uint8)
    for c in cameras:
        size=c['width'];R=np.asarray(c['R']);t=np.asarray(c['t']);K=np.asarray(c['K']);depth=np.full((size,size),np.inf);face=np.full((size,size),-1,np.int32);rgb=np.full((size,size,3),245,np.uint8);offset=0
        for mesh,uv,texture,colors,textured in asset['meshes']:
            cp=mesh.vertices@R.T+t;screen=cp[:,:2]/cp[:,2:]*K[0,0]+K[:2,2]
            light=.65+.35*np.abs(mesh.face_normals@(-R[2]))
            _raster(screen,cp[:,2],np.asarray(mesh.faces),uv,texture,colors,textured,light,offset,depth,face,rgb);offset+=len(mesh.faces)
        name=f"view_{c['view']:02d}"
        d=np.where(np.isfinite(depth),depth,0).astype(np.float32)
        np.save(folder/'depth'/f'{name}.npy',d);np.save(folder/'face_ids'/f'{name}.npy',face);Image.fromarray(rgb).save(folder/'rgb'/f'{name}.png')
        part=np.full_like(rgb,245);valid=face>=0;part[valid]=palette[asset['face_labels'][face[valid]]%len(palette)];Image.fromarray(part).save(folder/'gt_parts'/f'{name}.png')
        rgb_views.append(rgb);depths.append(d);face_maps.append(face)
    (folder/'cameras.json').write_text(json.dumps({'K':len(cameras),'views':cameras},indent=2))
    return rgb_views,depths,face_maps


def render_object(mesh_path,out_dir,num_views,image_size,annotation_path=None,elevations=(25,-20)):
    if annotation_path is None:
        annotation_path=Path(mesh_path).with_suffix('.json')
    if num_views%len(elevations): raise ValueError('num_views must be divisible by the number of elevations')
    asset=load_asset(mesh_path,annotation_path)
    azimuths=np.linspace(0,360,num_views//len(elevations),endpoint=False).tolist()
    cameras=make_cameras(asset['vertices'],image_size,azimuths,elevations)
    return render_asset(asset,out_dir,cameras)
