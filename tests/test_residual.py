import unittest
import torch
from srepair.model.networks import RepairNet, ResidualRepairNet
from srepair.model.train import loss_fn

class ResidualTests(unittest.TestCase):
    def test_initial_prediction_preserves_prompt_mask(self):
        x=torch.zeros(2,7,9);x[:,:,3]=torch.tensor([0.,.001,.1,.499,.5,.9,1.])
        model=ResidualRepairNet()
        torch.testing.assert_close(model(x).sigmoid(),x[:,:,3].clamp(.01,.99))
        self.assertTrue(torch.equal(model(x)>=0,x[:,:,3]>=.5))
        self.assertEqual(sum(p.numel() for p in model.parameters()),sum(p.numel() for p in RepairNet().parameters()))

    def test_matched_control_has_same_initial_tensors(self):
        torch.manual_seed(4);direct=RepairNet()
        torch.nn.init.zeros_(direct.head[-1].weight);torch.nn.init.zeros_(direct.head[-1].bias)
        torch.manual_seed(4);residual=ResidualRepairNet()
        for a,b in zip(direct.parameters(),residual.parameters()):
            torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_finite_endpoints_and_learning_from_zero_head(self):
        torch.manual_seed(0);x=torch.randn(2,16,9);x[:,:,3]=torch.randint(0,2,(2,16)).float()
        model=ResidualRepairNet();opt=torch.optim.Adam(model.parameters(),lr=.001)
        y=1-x[:,:,3]
        for _ in range(2):
            opt.zero_grad();loss=loss_fn(model(x),y);loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            opt.step()
        self.assertGreater(model.encoder[0].weight.grad.abs().sum().item(),0)

if __name__=='__main__':unittest.main()
