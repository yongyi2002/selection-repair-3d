import unittest
import numpy as np
from srepair.preprocess import simulator_v21 as s

class SizeDonorTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual([s.size_bin(n) for n in (0,99,100,399,400)], ['small','small','medium','medium','large'])
    def test_same_bin_independent_and_train_only(self):
        rows=[dict(object_id=o,split='train',seen=True,protocol=p,summary={'visible_target_count':n}) for o in ('a','b') for p in ('text','click') for n in (50,200,500)]
        c=s.fit_records(rows)
        for p in ('text','click'):
            for n in (50,200,500):
                for seed in range(10):
                    t,o,j=s.choose_template(c,p,'a',np.random.default_rng(seed),n)
                    self.assertEqual(o,'b');self.assertEqual(t['visible_target_count'],n)
        with self.assertRaises(ValueError):s.fit_records(rows+[dict(rows[0],split='val')])
        c['protocols']['text']['b']=[{'visible_target_count':500}]
        with self.assertRaises(ValueError):s.choose_template(c,'text','a',np.random.default_rng(1),50)

if __name__=='__main__':unittest.main()
