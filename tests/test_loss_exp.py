import unittest
import torch
from srepair.model.loss_exp import weighted_loss,loss_components
from srepair.model.train import loss_fn

class LossTests(unittest.TestCase):
    def test_original_objective_is_identical(self):
        torch.manual_seed(0);x=torch.randn(3,20);y=torch.randint(0,2,(3,20)).float()
        torch.testing.assert_close(weighted_loss(x,y,1),loss_fn(x,y),rtol=0,atol=0)
    def test_weight_changes_only_bce(self):
        x=torch.zeros(2,8,requires_grad=True);y=torch.zeros_like(x);y[0,:3]=1
        bce,dice=loss_components(x,y)
        torch.testing.assert_close(weighted_loss(x,y,0),dice)
        torch.testing.assert_close(weighted_loss(x,y,.25),.25*bce+dice)
        for w in [0,.25,1]:
            grad=torch.autograd.grad(weighted_loss(x,y,w),x)[0]
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(),0)

if __name__=='__main__':unittest.main()
