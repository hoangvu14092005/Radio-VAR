"""Independent mathematical oracles; no trained model or private Reader fixtures."""
import pytest
import torch
from kmbc.evaluation.embedding_sanity import feature_score, guided_logits, gradient_probe


def test_f1_matches_closed_form_gradient_and_zero_gain():
    torch.manual_seed(4)
    x=torch.randn(1,2,2,4,2,dtype=torch.float64,requires_grad=True)
    u=torch.tensor([1.,-1.,1.,-1.],dtype=x.dtype)/2
    sigma=torch.tensor([.3,.7,.9,.5],dtype=x.dtype)
    score=feature_score(x,'F1',u,sigma)
    got=torch.autograd.grad(score.sum(),x)[0]
    m=2*x.softmax(-1)[...,1]-1
    d=u/sigma
    dh=.5*(1-m*m)*(d*m.roll(-1,-1)+d.roll(1,-1)*m.roll(1,-1))/4
    torch.testing.assert_close(got[...,1],dh,atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(got[...,0],-dh,atol=1e-12,rtol=1e-12)
    zero,receipt=guided_logits(x.detach(),'F1',u,sigma,0.)
    assert torch.equal(zero,x.detach()) and receipt['changed_log_odds_max']==0


@pytest.mark.parametrize('kind,width',[('F0',4),('F1',4),('F2',4),('F3',8)])
def test_double_precision_gradcheck(kind,width):
    torch.manual_seed(3)
    x=torch.randn(1,2,2,4,2,dtype=torch.float64,requires_grad=True)
    u=torch.linspace(-.7,.8,width,dtype=x.dtype)
    sigma=torch.linspace(.6,1.4,width,dtype=x.dtype)
    assert torch.autograd.gradcheck(lambda v:feature_score(v,kind,u,sigma), (x,),eps=1e-6,atol=1e-6,rtol=1e-4)


def test_guidance_ascent_is_key_specific_and_bounded():
    torch.manual_seed(20)
    x=torch.randn(1,4,4,32,2,dtype=torch.float64)
    u=torch.where(torch.rand(32)>.5,1.,-1.).double()/32**.5
    sigma=torch.ones(32,dtype=x.dtype)
    out,r=guided_logits(x,'F1',u,sigma,.01)
    assert r['soft_score_after']>r['soft_score_before']
    assert r['changed_log_odds_max']<=.010000000001
    torch.testing.assert_close(out.sum(-1),x.sum(-1),atol=1e-12,rtol=1e-12)
    other,_=guided_logits(x,'F1',-u,sigma,.01)
    assert not torch.equal(out,other)


def test_neutral_f1_gradient_is_stationary_not_a_false_pass():
    x=torch.zeros(1,2,2,32,2)
    out,r=guided_logits(x,'F1',torch.ones(32),torch.ones(32),.5)
    assert torch.equal(out,x) and r['stationary'] is True
    assert r['gradient_max']==0


def test_reject_invalid_contracts():
    x=torch.zeros(1,2,2,4,2)
    with pytest.raises(ValueError): guided_logits(x,'F1',torch.ones(4),torch.zeros(4),.1)
    with pytest.raises(ValueError): guided_logits(x,'F1',torch.ones(4),torch.ones(4),-.1)
    bad=x.clone();bad[0,0,0,0,0]=float('nan')
    with pytest.raises(ValueError): guided_logits(bad,'F1',torch.ones(4),torch.ones(4),.1)


def test_gradient_probe_checks_directional_derivative_without_updates():
    torch.manual_seed(2)
    x=torch.randn(1,2,2,4,2,dtype=torch.float64)
    r=gradient_probe(x,'F1',torch.ones(4)/2,torch.ones(4))
    assert r['status']=='PASS' and r['relative_error']<1e-5


def test_repeated_gradients_are_stable_and_saturation_is_reported():
    torch.manual_seed(110)
    x=torch.randn(1,4,4,32,2)
    u=torch.ones(32)/32**.5; sigma=torch.ones(32)
    before=x.clone()
    first,receipt=guided_logits(x,'F1',u,sigma,.25)
    for _ in range(3):
        again,r=guided_logits(x,'F1',u,sigma,.25)
        assert torch.equal(first,again)
        assert r['gradient_l2']==receipt['gradient_l2']
    assert torch.equal(x,before)
    saturated=torch.stack((torch.full_like(x[...,0],-1000),torch.full_like(x[...,0],1000)),-1)
    _,r=guided_logits(saturated,'F1',u,sigma,.25)
    assert r['stationary'] and r['gradient_l2']==0


def test_masked_top_p_support_has_no_gradient_to_a_pruned_class():
    x=torch.zeros(1,2,2,4,2,dtype=torch.float64)
    x[0,0,0,0,0]=-torch.inf
    x.requires_grad_(True)
    s=feature_score(x,'F0',torch.ones(4),torch.ones(4))
    grad=torch.autograd.grad(s.sum(),x)[0]
    assert torch.isfinite(grad).all()
    assert torch.equal(grad[0,0,0,0],torch.zeros(2,dtype=torch.float64))
