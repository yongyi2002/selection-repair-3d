"""Prompt-only rerun tests with deterministic image-space predictions."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from srepair.preprocess.prompt_rerun import (
    PROMPTS, POLICY, infer, object_queries, read_queries, rerun_object,
    validate_intermediate, file_hashes, write_json, sha,
)


class FakeModel:
    def set_image(self, rgb):
        self.value = float(rgb[0,0,0])/255
    def text(self, text, **kwargs):
        return np.full((4,4),self.value,np.float32), {'text':text,'boxes':[]}
    def segment(self, clicks):
        np.testing.assert_array_equal(clicks, [[1,1]])
        return np.full((4,4),.75,np.float32), {'selected':0,'quality_scores':[1.]}


class PromptRerunTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.src=self.root/'v1';self.src.mkdir();(self.src/'rgb').mkdir()
        meta={'object_id':'fixture','category':'Chair','seen':True,'split':'train',
              'set_targets':[{'name':'leg','text':'legs.'}],
              'instance_targets':[{'instance_id':1}], 'models':{'dino':'unchanged'}}
        write_json(self.src/'meta.json',meta)
        camera={'K':[[1,0,2],[0,1,2],[0,0,1]],'R':np.eye(3).tolist(),'t':[0,0,0],'width':4,'height':4}
        # Camera schema uses image_size; include fixture keys explicitly.
        camera['image_size']=4
        write_json(self.src/'cameras.json',{'views':[camera,camera]})
        write_json(self.src/'clicks.json',{'instances':[{'instance_id':1,'views':[1],
                   'per_view':[{'view':1,'clicks':[{'pixel_xy':[1,1],'xyz':[0,0,1],'point_index':0}]}]}],
                   'SAM_outputs':[{'legacy':True}]})
        arrays={'points':np.array([[0,0,1],[.2,0,1],[.4,0,1]],np.float32),
                'visibility_by_view':np.array([[1,1,0],[1,0,0]],np.uint8),
                'feat_vis':np.array([1,1,0],np.uint8),
                'prompt_vis_click':np.array([[1,0,0]],np.uint8),
                'gt_mask_set':np.array([[1,0,0]],np.uint8),
                'gt_mask_instance':np.array([[1,0,0]],np.uint8),
                'dino_feat':np.zeros((3,384),np.float32),
                'sim_prompt_text':np.zeros((1,3),np.float32),'sim_prompt_click':np.zeros((1,3),np.float32)}
        for name,a in arrays.items():np.save(self.src/(name+'.npy'),a)
        for i,value in enumerate([51,204]):Image.fromarray(np.full((4,4,3),value,np.uint8)).save(self.src/'rgb'/f'view_{i:02d}.png')
        self.config={'prompt_version':'v2','text_policy':POLICY,'models':{'detector':'fake','sam':'fake'}}
    def tearDown(self):self.tmp.cleanup()
    def test_lifting_denominators_and_click_coordinates(self):
        arrays,_,_=infer(self.src,FakeModel(),['legs'],POLICY)
        np.testing.assert_allclose(arrays['raw_prompt_text_logit.npy'],[[.5,.2,0]],atol=1e-7)
        np.testing.assert_array_equal(arrays['raw_prompt_text_vote.npy'],[[.5,0,0]])
        np.testing.assert_array_equal(arrays['raw_prompt_click_logit.npy'],[[.75,0,0]])
        np.testing.assert_array_equal(arrays['raw_prompt_click_vote.npy'],[[1,0,0]])
    def test_copy_pending_and_resume(self):
        before=file_hashes(self.src);dest=self.root/'v2'
        self.assertEqual(rerun_object(self.src,dest,FakeModel(),self.config),'completed')
        self.assertEqual(before,file_hashes(self.src));self.assertTrue(validate_intermediate(dest))
        self.assertEqual(sha(self.src/'clicks.json'),sha(dest/'clicks.json'))
        self.assertFalse((dest/'sim_prompt_text.npy').exists())
        self.assertTrue((dest/'sim_prompt_legacy_text.npy').exists())
        self.assertEqual(rerun_object(self.src,dest,FakeModel(),self.config,resume=True),'reused')
        changed=copy.deepcopy(self.config);changed['threshold']=.3
        with self.assertRaises(ValueError):rerun_object(self.src,dest,FakeModel(),changed,resume=True)
        (dest/'dino_feat.npy').write_bytes(b'corrupt')
        with self.assertRaises(ValueError):rerun_object(self.src,dest,FakeModel(),self.config,resume=True)
    def test_failure_leaves_only_partial_and_matching_resume_recovers(self):
        class Broken(FakeModel):
            def segment(self,clicks):raise RuntimeError('simulated interruption')
        dest=self.root/'v2'
        with self.assertRaises(RuntimeError):rerun_object(self.src,dest,Broken(),self.config)
        self.assertFalse(dest.exists());self.assertTrue((self.root/'v2.partial').exists())
        with self.assertRaises(ValueError):rerun_object(self.src,dest,FakeModel(),self.config)
        self.assertEqual(rerun_object(self.src,dest,FakeModel(),self.config,resume=True),'completed')
    def test_duplicate_and_missing_queries(self):
        m=json.loads((self.src/'meta.json').read_text());m['set_targets'].append({'name':'other','text':' LEGS '})
        with self.assertRaises(ValueError):object_queries(m,None)
        with self.assertRaises(KeyError):object_queries(m,{('Chair','leg'):'legs'})
    def test_query_hash_and_unresolved_review(self):
        p=self.root/'queries.json';write_json(p,[{'category':'Chair','annotation_name':'leg','query':'legs','action':'review'}])
        with self.assertRaises(ValueError):read_queries(p,sha(p))
        write_json(p,[{'category':'Chair','annotation_name':'leg','query':'legs'}])
        self.assertEqual(read_queries(p,sha(p)),{('Chair','leg'):'legs'})
        with self.assertRaises(ValueError):read_queries(p,'0'*64)
    def test_changed_source_refuses_resume(self):
        dest=self.root/'v2'
        rerun_object(self.src,dest,FakeModel(),self.config)
        (self.src/'extra.txt').write_text('source changed')
        with self.assertRaises(ValueError):rerun_object(self.src,dest,FakeModel(),self.config,resume=True)
    def test_duplicate_click_views_rejected(self):
        clicks=json.loads((self.src/'clicks.json').read_text())
        clicks['instances'][0]['views']=[1,1]
        write_json(self.src/'clicks.json',clicks)
        with self.assertRaises(ValueError):infer(self.src,FakeModel(),['legs'],POLICY)
    def test_canonical_simulator_cannot_masquerade_as_v2(self):
        dest=self.root/'v2';rerun_object(self.src,dest,FakeModel(),self.config)
        np.save(dest/'sim_prompt_text.npy',np.zeros((1,3),np.float32))
        with self.assertRaises(ValueError):validate_intermediate(dest)
    def test_repeat_inference_is_exact(self):
        a,_,_=infer(self.src,FakeModel(),['legs.'],POLICY)
        b,_,_=infer(self.src,FakeModel(),['legs.'],POLICY)
        for name in PROMPTS:np.testing.assert_array_equal(a[name],b[name])

if __name__=='__main__':unittest.main()
