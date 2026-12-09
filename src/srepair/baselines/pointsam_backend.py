"""Official ViT-L weights with explicit portable FPS, indexing and LayerNorm.

Portable ops implement the same operations, but CUDA tie/numerical equivalence
is NOT established. Source is unmodified. GT/Chamfer paths are disabled.
"""
from pathlib import Path
import sys
import types
import torch


def torch_fps(points,num_samples):
    if points.ndim!=3 or not 0<num_samples<=points.shape[1]:
        raise ValueError('Invalid FPS input/count')
    b,n,_=points.shape
    result=torch.empty(b,num_samples,dtype=torch.long,device=points.device)
    distance=torch.full((b,n),float('inf'),device=points.device)
    farthest=torch.zeros(b,dtype=torch.long,device=points.device)
    batch=torch.arange(b,device=points.device)
    for i in range(num_samples):
        result[:,i]=farthest
        center=points[batch,farthest][:,None,:]
        distance=torch.minimum(distance,((points-center)**2).sum(-1))
        farthest=distance.argmax(-1)
    return result


def batch_index_select(x,index,dim=1):
    if dim!=1 or x.shape[0]!=index.shape[0]:
        raise ValueError('Portable gather supports batched dim=1 only')
    batch=torch.arange(x.shape[0],device=x.device).reshape((-1,)+(1,)*(index.ndim-1))
    return x[batch,index]


def _no_gt_chamfer(*args,**kwargs):
    raise RuntimeError('GT-driven Point-SAM prompt sampling disabled in adapter')


def install_portable_ops():
    if any(k.startswith('pc_sam') for k in sys.modules) or 'torkit3d' in sys.modules:
        raise RuntimeError('Enable portable ops before importing Point-SAM/torkit3d')
    for name in ['torkit3d','torkit3d.nn','torkit3d.ops']:
        module=types.ModuleType(name);module.__path__=[];sys.modules[name]=module
    exports={
      'torkit3d.nn.functional':{'batch_index_select':batch_index_select},
      'torkit3d.ops.sample_farthest_points':{'sample_farthest_points':torch_fps},
      'torkit3d.ops.chamfer_distance':{'chamfer_distance':_no_gt_chamfer}}
    for name,attributes in exports.items():
        module=types.ModuleType(name);module.__dict__.update(attributes);sys.modules[name]=module


class OfficialPointSamBackend:
    def __init__(self,source,checkpoint,device='cpu',portable=False,num_groups=512,group_size=64,threads=4):
        sys.path.insert(0,str(Path(source).resolve()))
        if portable: install_portable_ops()
        import timm
        from safetensors.torch import load_model
        from pc_sam.model.pc_encoder import PatchEmbed,PointCloudEncoder
        from pc_sam.model.prompt_encoder import MaskEncoder
        from pc_sam.model.mask_decoder import MaskDecoder,AuxInputs
        from pc_sam.model.transformer import TwoWayTransformer
        from pc_sam.model.pc_sam import PointCloudSAM
        torch.set_num_threads(threads)
        transformer=timm.create_model('eva02_large_patch14_448',pretrained=False)
        encoder=PointCloudEncoder(PatchEmbed(6,512,num_groups,group_size),transformer,256)
        decoder=MaskDecoder(256,TwoWayTransformer(2,256,8,2048))
        self.model=PointCloudSAM(encoder,MaskEncoder(256),decoder,5)
        if not portable:
            from pc_sam.utils.torch_utils import replace_with_fused_layernorm
            self.model.apply(replace_with_fused_layernorm)
        load_model(self.model,str(checkpoint),strict=True)
        self.device=torch.device(device);self.model.to(self.device).eval();self.AuxInputs=AuxInputs
        self.info={'device':str(device),'portable_ops':portable,'num_groups':num_groups,
          'group_size':group_size,'threads':threads,'parameters':sum(p.numel() for p in self.model.parameters()),
          'normalization':'geometry_only_sample_mean; max_radius_over_sampled_points',
          'rgb_model_transform':'2 * rgb_0_1 - 1; official training and eval_kitti convention',
          'layernorm':'torch.nn.LayerNorm' if portable else 'Apex.FusedLayerNorm',
          'gt_prompt_sampling':False,'mask_selection':'predicted_quality_argmax',
          'point_sam_commit':'25f4fd9675479f3c951e830771595855ff7ed466'}

    @torch.inference_mode()
    def encode(self,coords,features):
        self.coords=torch.as_tensor(coords,device=self.device)[None]
        # Public adapter accepts RGB in [0,1]. Official training/evaluation
        # NormalizeColor uses (RGB/255 - .5)/.5, despite the older demo showing
        # only /255. Follow the checkpoint training/evaluation convention.
        rgb=(torch.as_tensor(features,device=self.device)[None]-.5)/.5
        self.embeddings,self.patches=self.model.pc_encoder(self.coords,rgb)
        self.position=self.model.point_encoder.pe_layer(self.patches['centers'])
        self.aux=self.AuxInputs(coords=self.coords,features=rgb,centers=self.patches['centers'])

    @torch.inference_mode()
    def predict(self,coords,labels,mask):
        coords=torch.as_tensor(coords,device=self.device)[None]
        labels=torch.as_tensor(labels,device=self.device)[None]
        mask=None if mask is None else torch.as_tensor(mask,device=self.device)[None]
        sparse=self.model.point_encoder(coords,labels)
        dense=self.model.mask_encoder(mask,self.coords,self.patches['centers'],self.patches['knn_idx'])
        logits,quality=self.model.mask_decoder(self.embeddings,self.position,sparse,dense,
                            aux_inputs=self.aux,multimask_output=True)
        return logits.cpu().numpy(),quality.cpu().numpy()
