import sys,json,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from srepair.preprocess.e7_subsets import build,train_ids_sha256
from srepair.preprocess.dino_pca import pca_fit,project,fit_subset

class E7Tests(unittest.TestCase):
    def test_counts_nesting_and_order_invariance(self):
        counts={'Table':72,'Chair':72,'Lamp':50,'Sofa':36,'Mug':30,'Bookcase':30}
        rows=[{'object_id':f'{cat}_{i:03d}','category':cat,'split':'train','seen':True} for cat,n in counts.items() for i in range(n)]
        rows += [{'object_id':'excluded','category':'Bed','split':'test','seen':False}]
        a=build({'objects':rows});b=build({'objects':rows[::-1]})
        self.assertEqual(a,b);s=a['subsets'];self.assertEqual([len(s[k]) for k in ('p025','p050','p100')],[74,145,290]);self.assertTrue(set(s['p025'])<set(s['p050'])<set(s['p100']));self.assertNotIn('excluded',s['p100'])
    def test_canonical_hash_and_duplicate_rejection(self):
        self.assertEqual(train_ids_sha256(['b','a']),train_ids_sha256(['a','b']))
        with self.assertRaises(ValueError):train_ids_sha256(['a','a'])
    def test_pca_visible_only_matches_direct_covariance(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);f=root/'x';f.mkdir();r={'object_id':'x','category':'Chair','split':'train','seen':True};(f/'meta.json').write_text(json.dumps(r))
            rng=np.random.default_rng(8);a=rng.normal(size=(100,384)).astype('float32');v=np.ones(100,np.uint8);v[:20]=0;a[:20]=1e6
            np.save(f/'dino_feat.npy',a);np.save(f/'feat_vis.npy',v)
            mean,c,audit=pca_fit([r],root);np.testing.assert_allclose(mean,a[20:].astype('float64').mean(0),atol=1e-12)
            np.testing.assert_allclose(c@c.T,np.eye(64),atol=1e-10)
            self.assertTrue(np.all(c[np.arange(64),np.argmax(abs(c),axis=1)]>=0))
            eigen=np.linalg.eigvalsh(np.cov(a[20:].astype('float64'),rowvar=False));self.assertAlmostEqual(audit['explained_variance_ratio_64'],eigen[-64:].sum()/eigen.sum(),places=10)
            z=project(a,v,mean,c);self.assertTrue(np.all(z[:20]==0));np.testing.assert_allclose(z[20:],(a[20:]-mean)@c.T,atol=1e-6)
            with self.assertRaises(ValueError):pca_fit([{**r,'split':'val'}],root)
            with self.assertRaises(ValueError):pca_fit([{**r,'seen':False}],root)
    def test_manifest_mismatch_rejected_before_arrays(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);m=root/'manifest.json';m.write_text('{"objects":[]}');s=root/'subsets.json';s.write_text('{"manifest_sha256":"wrong"}')
            with self.assertRaises(ValueError):fit_subset(root,s,'p025',m)

if __name__=='__main__':unittest.main()
