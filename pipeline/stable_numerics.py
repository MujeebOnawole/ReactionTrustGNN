"""Equivalent masked variance/NLL arithmetic in the log domain."""
import math
import numpy as np
import torch
from model import ReactionTrustGNN
from loss import auxiliary_losses


def masked_log_variance(slot_logvariance,mask):
    if not (mask>.5).any(dim=1).all():raise ValueError('Reaction has no present precursor')
    active=torch.where(mask>.5,slot_logvariance,torch.full_like(slot_logvariance,-torch.inf))
    return torch.logsumexp(active,dim=1).clamp(min=math.log(1e-8))


def stable_loss(pred,log_variance,contrib,mask,labels,nll_weight=.1,alpha=1.,beta=.01,gamma=.01):
    # Same variance floor and epsilon as original loss; no changed objective weights or clipping.
    adjusted=torch.logaddexp(log_variance,torch.full_like(log_variance,math.log(1e-10)))
    mse=(pred-labels).square();nll=mse*torch.exp(-adjusted)+adjusted
    a,b,c=auxiliary_losses(contrib,mask,labels)
    return (1-nll_weight)*mse.mean()+nll_weight*nll.mean()+alpha*a+beta*b+gamma*c


class StableReactionTrustGNN(ReactionTrustGNN):
    """Same parameters/state layout. Second output is LOG variance in this branch."""
    def forward(self,slots,mask,product,scalars):
        embeds,context=self._encode_context(slots,mask,product,scalars)
        diff=embeds-context.unsqueeze(0).expand(self.n_slots,-1,-1)
        slot_type=self.slot_eye.unsqueeze(1).expand(-1,mask.shape[0],-1)
        out=self.predict(torch.cat([diff,slot_type],dim=-1)).permute(1,0,2)
        contrib=out[:,:,0]*mask
        return contrib.sum(1),masked_log_variance(out[:,:,1],mask),contrib
