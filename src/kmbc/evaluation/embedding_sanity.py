"""Training-free logit intervention and mathematical gradient diagnostics.

This module contains no optimizer, trainer, Reader fitting or checkpoint writes.
Logits guidance is a candidate sampler intervention, not a trained LoRA result.
"""
import math
import torch
from kmbc.features.feature_bank import FeatureBank


def feature_score(logits, kind, carrier, std, mean=None):
    """Conditional-independent expectation of F0/F1/F2/F3 in native dimensions."""
    if (logits.ndim!=5 or logits.shape[-1]!=2 or min(logits.shape)<1
            or torch.isnan(logits).any() or torch.isposinf(logits).any()
            or torch.isneginf(logits).all(-1).any()):
        raise ValueError('Expected valid [B,H,W,D,2] logits with nonempty support')
    if kind not in ('F0','F1','F2','F3'):
        raise ValueError('Unsupported sanity feature')
    p=logits.softmax(-1)[...,1]
    f=FeatureBank((kind,),cyclic=True,centered=False).extract([p],soft=True)[0].values
    u=torch.as_tensor(carrier,device=f.device,dtype=f.dtype)
    sigma=torch.as_tensor(std,device=f.device,dtype=f.dtype)
    mu=torch.zeros_like(sigma) if mean is None else torch.as_tensor(mean,device=f.device,dtype=f.dtype)
    if (u.shape!=(f.shape[-1],) or sigma.shape!=u.shape or mu.shape!=u.shape or not len(u)
            or not torch.isfinite(u).all() or not torch.isfinite(sigma).all()
            or not torch.isfinite(mu).all() or (sigma<=0).any()):
        raise ValueError('Feature/carrier/normalization contract mismatch')
    return ((f-mu)/sigma)@u


def guided_logits(logits,kind,carrier,std,strength,mean=None):
    """Bound the change in each log-odds by strength; preserve logit-pair sums.

    For h=l1-l0, use delta_h=kappa * (dS/dh)/max(abs(dS/dh)).
    A stationary point is reported explicitly, never labeled successful embedding.
    """
    if not math.isfinite(strength) or strength<0 or not torch.isfinite(logits).all():
        raise ValueError('Guidance needs finite logits and a nonnegative finite bound')
    with torch.enable_grad(), torch.autocast(logits.device.type,enabled=False):
        # Keep float64 for finite-difference tests; promote FP16/BF16 for stability.
        x=logits.detach().to(torch.float64 if logits.dtype==torch.float64 else torch.float32).requires_grad_(True)
        before=feature_score(x,kind,carrier,std,mean).mean()
        derivative=torch.autograd.grad(before,x)[0]
        gh=(derivative[...,1]-derivative[...,0])*.5
        maximum=gh.abs().max()
        stationary=bool(maximum<=1e-12)
        delta=torch.zeros_like(gh) if stationary else strength*gh/maximum
        out=x.detach()+torch.stack((-delta*.5,delta*.5),-1)
    after=feature_score(out,kind,carrier,std,mean).mean()
    if not torch.isfinite(out).all() or not torch.isfinite(derivative).all():
        raise ValueError('Nonfinite guidance result')
    receipt={'strength':float(strength),'soft_score_before':float(before.detach()),
             'soft_score_after':float(after.detach()),'gradient_l2':float(derivative.norm()),
             'gradient_max':float(maximum),'stationary':stationary,
             'changed_log_odds_max':float(delta.abs().max()),
             'predicted_first_order_gain':float((gh*delta).sum())}
    # Return FP32 for half inputs: the caller chooses the documented sampler dtype.
    return out.detach(),receipt


def gradient_probe(logits,kind,carrier,std,mean=None):
    """Central finite difference along a deterministic direction, no updates."""
    with torch.enable_grad(), torch.autocast(logits.device.type,enabled=False):
        x=logits.detach().double().requires_grad_(True)
        score=feature_score(x,kind,carrier,std,mean).mean()
        g=torch.autograd.grad(score,x)[0]
        d=torch.sin(torch.arange(x.numel(),device=x.device,dtype=x.dtype)+1).reshape_as(x)
        d=d/d.norm()
        eps=1e-5
        finite=(feature_score(x.detach()+eps*d,kind,carrier,std,mean).mean()
                -feature_score(x.detach()-eps*d,kind,carrier,std,mean).mean())/(2*eps)
        analytic=(g*d).sum()
        error=float(abs(finite-analytic)); relative=error/max(float(abs(finite)),float(abs(analytic)),1e-8)
        passed=bool(torch.isfinite(g).all() and (error<=1e-8 or relative<=1e-4))
    return {'status':'PASS' if passed else 'FAIL','finite_difference':float(finite),
            'autograd_directional':float(analytic),'absolute_error':error,'relative_error':relative,
            'gradient_l2':float(g.norm()),'gradient_max':float(g.abs().max()),
            'evidence_kind':'MATHEMATICAL_LOGIT_PROBE','optimizer_steps':0}
