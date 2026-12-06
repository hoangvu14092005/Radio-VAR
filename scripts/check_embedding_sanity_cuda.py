"""CUDA-only numerical replay of sanity receipts; host handles file I/O only."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import torch

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cache',type=Path,required=True)
parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
args=parser.parse_args();p=args.cache.resolve();root=args.root.resolve()
assert torch.cuda.is_available(),'CPU numerical fallback prohibited'
d=torch.device('cuda')
def read(name): return json.loads((p/name).read_text())
def tensor(value): return torch.tensor(value,device=d,dtype=torch.float64)
summary=read('public_summary.json');execution=read('execution.json')
config=root/'configs/sanity_embedding_gpu_v2.json'
assert summary['config_sha256']==hashlib.sha256(config.read_bytes()).hexdigest()
assert summary['M1_training']==summary['M2_training']=='NOT_EXECUTED'
assert summary['optimizer_steps']==0 and not summary['training_authorized'] and not execution['R2_executed']
assert summary['compute_devices']['CPU_numerical_fallback'] is False
for name,value in summary['compute_devices'].items():
    if name!='CPU_numerical_fallback': assert value=='cuda',(name,value)
result={'device':'cuda','execution_status':execution['status'],'training_authorized':False,'optimizer_steps':0}
if execution['status']=='COMPLETE':
    assert summary['zero_strength_parity']['status']=='PASS'
    assert summary['zero_strength_parity']['bit_mismatches']==summary['zero_strength_parity']['rgb_mismatches']==0
    records=read('per_pair.private.json');norm=read('normalization.private.json');keys=read('diagnostic_carriers.private.json')
    sigma=tensor(norm['std']);mu=tensor(norm['mean']);u=tensor(keys['true']);wrong=tensor(keys['wrong'])
    assert len(records)==16 and sigma.shape==mu.shape==u.shape==(32,) and wrong.shape==(5,32)
    assert torch.isfinite(sigma).all() and (sigma>=1e-6).all()
    maximum=torch.zeros((),device=d,dtype=torch.float64)
    for r in records:
        for label,file in [('base',r['id']+'-base.png'),('marked',r['id']+f"-k{r['strength']}.png")]:
            assert hashlib.sha256((p/file).read_bytes()).hexdigest()==r[label+'_rgb_sha256']
        with np.load(p/(r['id']+f"-k{r['strength']}.private.npz"),allow_pickle=False) as arrays:
            clean=torch.from_numpy(arrays['clean'].copy()).to(d,dtype=torch.float64)
            marked=torch.from_numpy(arrays['marked'].copy()).to(d,dtype=torch.float64)
        assert clean.shape==marked.shape==(32,) and torch.isfinite(clean).all() and torch.isfinite(marked).all()
        got=torch.stack((((clean-mu)/sigma)@u,((marked-mu)/sigma)@u,((marked-clean)/sigma)@u))
        expected=tensor([r['clean_true_score'],r['marked_true_score'],r['post_rgb_score_delta']])
        maximum=torch.maximum(maximum,(got-expected).abs().max())
        maximum=torch.maximum(maximum,((((clean-mu)/sigma)@wrong.T)-tensor(r['clean_wrong_scores'])).abs().max())
        maximum=torch.maximum(maximum,((((marked-mu)/sigma)@wrong.T)-tensor(r['marked_wrong_scores'])).abs().max())
    assert torch.isfinite(maximum) and maximum<=1e-5
    gradients=tensor([r['guidance']['gradient_l2'] for r in records])
    saturation=tensor([r['guidance']['saturated_probability_fraction'] for r in records])
    result.update(status='PASS_CUDA_RECEIPT_REPLAY',pair_count=16,max_abs_score_replay_error=float(maximum),
                  gradient_l2_min=float(gradients.min()),gradient_l2_max=float(gradients.max()),
                  saturation_fraction_mean=float(saturation.mean()),
                  stationary_pairs=sum(r['guidance']['stationary'] for r in records),
                  numerical_status=summary['numerical_status'],embedding_status=summary['embedding_status'])
else:
    result.update(status='PARTIAL_RECEIPT_ONLY',reason='Full embedding gates not completed')
(p/'cuda_receipt_check.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
