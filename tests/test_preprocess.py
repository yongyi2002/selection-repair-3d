"""Geometry and protocol regression tests using analytic fixtures."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from srepair.preprocess.visibility import subpixel_visibility,feat_vis,prompt_vis
from srepair.preprocess.lift import lift_soft_prob
from srepair.preprocess.prompts_click import choose_clicks,choose_views
from srepair.preprocess.simulate import simulate_prompt

class ProtocolTests(unittest.TestCase):
    def test_untextured_pbr_and_transparency_policy(self):
        import tempfile,json,trimesh
        from srepair.preprocess.render import load_asset
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);mesh=trimesh.creation.box()
            material=trimesh.visual.material.PBRMaterial()
            mesh.visual=trimesh.visual.TextureVisuals(material=material)
            annotation={'mesh_face_num':{'0':len(mesh.faces)},'masks':{'0':{'0':list(range(len(mesh.faces)))}}}
            (folder/'box.json').write_text(json.dumps(annotation))
            mesh.export(folder/'box.glb')
            asset=load_asset(folder/'box.glb',folder/'box.json',n=16)
            self.assertEqual(asset['meshes'][0][3].shape,(12,3))
            np.testing.assert_array_equal(asset['meshes'][0][3],np.full((12,3),180))
            material.alphaMode='BLEND';mesh.export(folder/'box.glb')
            with self.assertRaisesRegex(ValueError,'Transparent'):
                load_asset(folder/'box.glb',folder/'box.json',n=16)

    def test_occlusion_and_sloped_surface(self):
        # A slanted front triangle and a point hidden on a parallel rear triangle.
        vertices=np.array([[-1,-1,2],[1,-1,4],[0,1,3],[-1,-1,3],[1,-1,5],[0,1,4]],float)
        faces=np.array([[0,1,2],[3,4,5]])
        points=np.array([[0,0,3],[0,0,4],[.05,.05,3.05]])
        camera={'R':np.eye(3).tolist(),'t':[0,0,0],'K':[[100,0,100],[0,100,100],[0,0,1]],'width':200,'height':200}
        got=subpixel_visibility(points,vertices,faces,[camera])
        np.testing.assert_array_equal(got,[[True,False,True]])

    def test_zero_detection_is_counted_but_unobserved_is_not(self):
        camera={'R':np.eye(3).tolist(),'t':[0,0,0],'K':[[1,0,1],[0,1,1],[0,0,1]],'width':2,'height':2}
        points=np.array([[0,0,1],[0,0,1],[0,0,1]],float)
        visibility=np.array([[1,1,0],[1,0,0]],bool)
        maps=[np.ones((2,2)),np.zeros((2,2))]
        np.testing.assert_allclose(lift_soft_prob(maps,points,[camera,camera],visibility,[0,1],'logit_mean'),[.5,1,0])
        np.testing.assert_array_equal(feat_vis(visibility),[1,1,0])
        np.testing.assert_array_equal(prompt_vis(visibility,[1]),[1,0,0])

    def test_clicks_are_distinct_inside_and_deterministic(self):
        mask=np.zeros((20,20),bool);mask[3:17,3:17]=True
        a=choose_clicks(mask,3,2,np.random.default_rng(42));b=choose_clicks(mask,3,2,np.random.default_rng(42))
        np.testing.assert_array_equal(a,b)
        self.assertEqual(len(np.unique(a,axis=0)),3)
        self.assertTrue(all(mask[int(y),int(x)] for x,y in a))
        self.assertEqual(choose_views([4,8,8],2),[1,2])

    def test_simulator_preserves_unknown(self):
        target=np.array([1,0,1,0],bool);vis=np.array([0,1,1,0],bool)
        a=simulate_prompt(target,vis,np.random.default_rng(7))
        self.assertTrue(np.all(a[~vis]==0));self.assertTrue(np.all((a>=0)&(a<=1)))
        np.testing.assert_array_equal(a,simulate_prompt(target,vis,np.random.default_rng(7)))

if __name__=='__main__':unittest.main()
