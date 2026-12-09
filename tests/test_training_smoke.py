import unittest
import torch
from srepair.model.networks import RepairNet
from srepair.model.train import loss_fn, select_rows

class TrainingSmokeTests(unittest.TestCase):
    def test_point_permutation_equivariance(self):
        torch.manual_seed(7)
        model=RepairNet().eval()
        x=torch.randn(2,31,9); order=torch.randperm(31)
        torch.testing.assert_close(model(x[:,order]),model(x)[:,order],atol=1e-6,rtol=1e-5)

    def test_gradients_reach_all_parameters(self):
        torch.manual_seed(7)
        model=RepairNet(); x=torch.randn(2,31,9);y=torch.randint(0,2,(2,31)).float()
        loss_fn(model(x),y).backward()
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(),0)

    def test_selection_is_reproducible_unique_and_balanced(self):
        rows=[{'category':c,'object_id':f'{c}{i}'} for c in ('A','B','C') for i in range(20)]
        a=select_rows(rows,32,12)
        self.assertEqual(a,select_rows(list(reversed(rows)),32,12))
        self.assertEqual(len({r['object_id'] for r in a}),32)
        counts=[sum(r['category']==c for r in a) for c in ('A','B','C')]
        self.assertLessEqual(max(counts)-min(counts),1)

if __name__=='__main__':unittest.main()
