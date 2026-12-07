"""CUDA numerical checks only. No CPU numerical fallback or model training."""
import json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from kmbc.evaluation.embedding_sanity import feature_score,guided_logits,gradient_probe
assert torch.cuda.is_available()
torch.manual_seed(20261206);d=torch.device('cuda');rows=[]
start=time.perf_counter()
for kind,width in [('F0',32),('F1',32),('F2',32),('F3',64)]:
    x=torch.randn(1,4,4,32,2,device=d,dtype=torch.float64)
    u=torch.where(torch.rand(width,device=d)>.5,1.,-1.).double()/width**.5
    sigma=torch.linspace(.3,.9,width,device=d,dtype=x.dtype)
    probe=gradient_probe(x,kind,u,sigma)
    y,r=guided_logits(x,kind,u,sigma,.01)
    assert probe['status']=='PASS' and r['soft_score_after']>r['soft_score_before']
    zero,_=guided_logits(x,kind,u,sigma,0.)
    assert torch.equal(zero,x)
    again,_=guided_logits(x,kind,u,sigma,.01); assert torch.equal(again,y)
    rows.append({'kind':kind,'device':str(x.device),'gradient_probe':probe,'soft_gain':r['soft_score_after']-r['soft_score_before']})
with torch.autocast('cuda',dtype=torch.float16):
    x=torch.randn(1,4,4,32,2,device=d,dtype=torch.float32)
    y,r=guided_logits(x,'F1',torch.ones(32,device=d),torch.ones(32,device=d),.25)
    assert y.dtype==torch.float32 and torch.isfinite(y).all()
neutral=torch.zeros_like(x)
_,r=guided_logits(neutral,'F1',torch.ones(32,device=d),torch.ones(32,device=d),.25)
assert r['stationary'] and r['gradient_l2']==0
torch.cuda.synchronize()
result={'status':'PASS','device':torch.cuda.get_device_name(),'compute_device':'cuda','torch':str(torch.__version__),
        'scope':'SYNTHETIC_CUDA_MATH_PREFLIGHT_NOT_EMBEDDING_EFFICACY','rows':rows,
        'elapsed_seconds':time.perf_counter()-start,'optimizer_steps':0,'M1_training':False,'M2_training':False}
p=Path('/content/gpu_sanity_preflight.json');p.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
