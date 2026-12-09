"""Frozen DINOv2 feature projection; no PCA is fitted during preprocessing."""
import numpy as np
import torch
from .visibility import project


def load_dino(source,checkpoint,device='cpu'):
    model=torch.hub.load(str(source),'dinov2_vits14',source='local',pretrained=False)
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    return model.to(device).eval()


def lift_dino(rgb_views,points,cameras,per_view_vis,model):
    device=next(model.parameters()).device
    total=np.zeros((len(points),384),np.float64);count=np.zeros(len(points),int)
    for vi,(rgb,camera) in enumerate(zip(rgb_views,cameras)):
        h,w=rgb.shape[:2]
        if h%14 or w%14: raise ValueError('DINO input dimensions must be multiples of 14; no implicit resize')
        x=torch.from_numpy(np.array(rgb)).permute(2,0,1).float()[None].to(device)/255
        x=(x-torch.tensor([.485,.456,.406],device=device)[None,:,None,None])/torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
        with torch.inference_mode():
            tokens=model.forward_features(x)['x_norm_patchtokens'];features=tokens.reshape(1,h//14,w//14,384).permute(0,3,1,2)
            xy,_,inside=project(points,camera)
            grid=torch.from_numpy((xy/np.array([w,h])*2-1).astype(np.float32))[None,None].to(device)
            sample=torch.nn.functional.grid_sample(features,grid,align_corners=False,padding_mode='border')[0,:,0].T.cpu().numpy()
        visible=np.asarray(per_view_vis[vi],bool)&inside
        total[visible]+=sample[visible];count[visible]+=1
    return (total/np.maximum(count[:,None],1)).astype(np.float32)
