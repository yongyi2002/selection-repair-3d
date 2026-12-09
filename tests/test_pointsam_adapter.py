import unittest
import json
import tempfile
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from srepair.baselines.pointsam_adapter import (exact_clicks,PointCloudNormalization,
    PointSamAdapter,text_prompts,select_predicted_quality)
from srepair.baselines.pointsam_backend import torch_fps,batch_index_select,OfficialPointSamBackend
from srepair.baselines.pointsam_predict import lifted_rgb,logits_to_probability


class FakeBackend:
    def encode(self,xyz,rgb): self.xyz,self.rgb=xyz,rgb
    def predict(self,xyz,labels,mask):
        self.last=xyz,labels,mask
        return np.array([[[-1,1,-1],[1,-1,1]]]),np.array([[.9,.1]])


class PointSamTests(unittest.TestCase):
    def setUp(self):
        self.doc={'instances':[{'instance_id':7,'views':[2],
          'per_view':[{'view':2,'clicks':[{'xyz':[.25,.4,.1],'point_index':99999}]}]}]}
        self.points=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32)

    def test_exact_xyz_never_index(self):
        np.testing.assert_allclose(exact_clicks(self.doc,7),[[.25,.4,.1]])
        del self.doc['instances'][0]['per_view'][0]['clicks'][0]['xyz']
        with self.assertRaises(KeyError): exact_clicks(self.doc,7)

    def test_common_transform_preserves_click(self):
        norm=PointCloudNormalization.fit(self.points)
        np.testing.assert_allclose(norm.apply(exact_clicks(self.doc,7))*norm.scale+norm.center,
                                  exact_clicks(self.doc,7),atol=1e-7)

    def test_predicted_quality_only(self):
        logits,record=select_predicted_quality(np.array([[1,0],[0,1]]),[.1,.8])
        np.testing.assert_array_equal(logits,[0,1]);self.assertEqual(record['selected_index'],1)

    def test_topk_only_visible_positive(self):
        xyz,labels,mask=text_prompts([.9,.2,.2],[0,1,1],self.points,'topk',2)
        np.testing.assert_array_equal(xyz,self.points[[1,2]])
        np.testing.assert_array_equal(labels,[1,1]);self.assertIsNone(mask)

    def test_mask_input_is_logit(self):
        xyz,labels,mask=text_prompts([.9,.25,.5],[0,1,1],self.points,'mask')
        self.assertEqual(xyz.shape,(0,3));self.assertEqual(labels.shape,(0,))
        np.testing.assert_allclose(mask[1:],[-np.log(3),0],rtol=1e-6);self.assertLess(mask[0],-9)

    def test_adapter_preserves_xyz_and_order(self):
        backend=FakeBackend();adapter=PointSamAdapter(backend)
        adapter.set_pointcloud(self.points,np.full((3,3),.5))
        logits,record=adapter.click(self.doc,7)
        np.testing.assert_allclose(backend.last[0],adapter.normalization.apply([[.25,.4,.1]]))
        np.testing.assert_array_equal(logits,[-1,1,-1]);self.assertEqual(record['prompt_count'],1)

    def test_empty_topk_not_hallucinated(self):
        backend=FakeBackend();adapter=PointSamAdapter(backend)
        adapter.set_pointcloud(self.points,np.full((3,3),.5))
        logits,record=adapter.text(np.zeros(3),np.ones(3),'topk')
        self.assertFalse(hasattr(backend,'last'));self.assertTrue((logits<0).all())

    def test_portable_fps_and_gather(self):
        x=torch.tensor([[[0.,0,0],[1.,0,0],[3.,0,0]]]);idx=torch_fps(x,3)
        torch.testing.assert_close(idx,torch.tensor([[0,2,1]]))
        torch.testing.assert_close(batch_index_select(x,idx),x[:,[0,2,1]])
        torch.testing.assert_close(batch_index_select(x,torch.tensor([2])),x[:,2])

    def test_normalization_uses_geometry_only(self):
        backend=FakeBackend();adapter=PointSamAdapter(backend)
        adapter.set_pointcloud(self.points,np.full((3,3),.5))
        original=backend.xyz.copy()
        self.doc['instances'][0]['per_view'][0]['clicks'][0]['xyz']=[100,20,30]
        adapter.click(self.doc,7)
        np.testing.assert_array_equal(backend.xyz,original)
        # Never clip or snap original coordinates to a sampled point.
        self.assertGreater(float(backend.last[0].max()),1)

    def test_rgb_pixel_centers_and_hidden_neutral(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'rgb').mkdir()
            camera={'R':np.eye(3).tolist(),'t':[0,0,0],'K':np.eye(3).tolist(),'width':2,'height':2}
            (folder/'cameras.json').write_text(json.dumps({'views':[camera]}))
            image=np.array([[[255,0,0],[0,255,0]],[[0,0,255],[255,255,255]]],np.uint8)
            Image.fromarray(image).save(folder/'rgb'/'view_00.png')
            np.save(folder/'visibility_by_view.npy',[[1,1,0]])
            rgb,record=lifted_rgb(folder,np.array([[.5,.5,1],[1.5,.5,1],[.5,1.5,1]]))
            np.testing.assert_allclose(rgb,[[1,0,0],[0,1,0],[.5,.5,.5]])
            self.assertEqual(record['unseen_points'],1)

    def test_export_threshold_preserves_official_strict_rule(self):
        logits=np.array([-1,-1e-10,0,1e-10,1],np.float32)
        np.testing.assert_array_equal(logits_to_probability(logits)>=.5,logits>0)

    def test_backend_model_color_convention_including_unseen_gray(self):
        observed={}
        def encoder(coords,rgb):
            observed['rgb']=rgb
            return coords,{'centers':coords,'knn_idx':None}
        backend=OfficialPointSamBackend.__new__(OfficialPointSamBackend)
        backend.device=torch.device('cpu')
        backend.model=SimpleNamespace(pc_encoder=encoder,point_encoder=SimpleNamespace(pe_layer=lambda x:x))
        backend.AuxInputs=lambda **kwargs:SimpleNamespace(**kwargs)
        backend.encode(self.points,np.array([[0,.5,1],[.5,.5,.5],[1,0,.5]],np.float32))
        torch.testing.assert_close(observed['rgb'],torch.tensor([[[-1.,0,1],[0,0,0],[1,-1,0]]]))


if __name__=='__main__': unittest.main()
