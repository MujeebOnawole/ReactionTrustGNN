import unittest
import numpy as np
import torch
from pipeline.stable_numerics import masked_log_variance,stable_loss
from loss import total_loss

class StableTests(unittest.TestCase):
    def test_finite_objective_and_gradients_match(self):
        c=torch.tensor([[.2,.5],[.8,-.1],[.3,.4]],dtype=torch.float64,requires_grad=True);l=torch.tensor([[.1,-.5],[.2,.8],[-.3,1.]],dtype=torch.float64,requires_grad=True);m=torch.ones_like(c);y=torch.tensor([.1,.5,-.2],dtype=torch.float64)
        old=total_loss(c.sum(1),(l.exp()*m).sum(1).clamp(min=1e-8),c,m,y);new=stable_loss(c.sum(1),masked_log_variance(l,m),c,m,y)
        self.assertTrue(torch.allclose(old,new,atol=1e-12,rtol=1e-12))
        a=torch.autograd.grad(old,(c,l),retain_graph=True);b=torch.autograd.grad(new,(c,l));self.assertTrue(all(torch.allclose(x,y,atol=1e-10,rtol=1e-10) for x,y in zip(a,b)))
    def test_masked_and_present_overflow_have_finite_gradients(self):
        l=torch.tensor([[177.,103.,0.],[95.,139.,-4.]],requires_grad=True);m=torch.tensor([[1.,0.,1.],[0.,1.,1.]]);c=torch.tensor([[.1,0.,.3],[0.,.2,.5]],requires_grad=True);y=torch.tensor([1.,.5])
        loss=stable_loss(c.sum(1),masked_log_variance(l,m),c,m,y);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(torch.isfinite(l.grad).all());self.assertTrue(torch.isfinite(c.grad).all());self.assertTrue((l.grad[m==0]==0).all())
    def test_variance_floor_and_empty_mask(self):
        l=torch.tensor([[-100.,-100.]],requires_grad=True);m=torch.ones_like(l);v=masked_log_variance(l,m);self.assertAlmostEqual(float(v.detach()),np.log(1e-8),places=5)
        with self.assertRaises(ValueError):masked_log_variance(l,torch.zeros_like(l))
if __name__=='__main__':unittest.main()
