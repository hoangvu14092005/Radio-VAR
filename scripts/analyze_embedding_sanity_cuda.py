"""Post-run aggregate diagnostics on CUDA; no fitting or configuration selection."""
import argparse
import hashlib
import json
from pathlib import Path
import torch

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--cache',type=Path,required=True)
a=p.parse_args(); cache=a.cache.resolve()
assert torch.cuda.is_available(),'CPU numerical fallback prohibited'
source=cache/'per_pair.private.json'
rows=json.loads(source.read_text())
summary=json.loads((cache/'public_summary.json').read_text())
assert summary['execution_status']=='COMPLETE' and len(rows)==16
d=torch.device('cuda')
def t(values): return torch.tensor(values,device=d,dtype=torch.float64)
result={'scope':'POST_RUN_DESCRIPTIVE_DIAGNOSTICS_NOT_NEW_ACCEPTANCE_GATES',
        'device':'cuda','input_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'optimizer_steps':0,'training_authorized':False,'results':[]}
for k in (.25,.5):
    rr=[r for r in rows if r['strength']==k]
    post=t([r['post_rgb_score_delta'] for r in rr])
    pre=t([r['pre_rgb_score_delta'] for r in rr])
    soft=t([r['guidance']['soft_score_after']-r['guidance']['soft_score_before'] for r in rr])
    before=t([r['guidance']['soft_score_before'] for r in rr])
    filtered=t([r['guidance']['post_filter_soft_score'] for r in rr])
    mae=t([r['pixel_mae_8bit'] for r in rr])
    psnr=t([r['pixel_psnr_db'] for r in rr])
    wrong=t([r['marked_wrong_scores'] for r in rr])-t([r['clean_wrong_scores'] for r in rr])
    margin=post-wrong.max(1).values
    result['results'].append({'strength':k,'paired_groups':len(rr),
        'soft_prefilter_positive_pairs':int((soft>0).sum()),'soft_prefilter_gain_mean':float(soft.mean()),
        'filtered_vs_unfiltered_baseline_mean':float((filtered-before).mean()),
        'filter_comparison_scope':'Includes original filtering effect; not isolated causal effect of top-p',
        'pre_rgb_positive_pairs':int((pre>0).sum()),
        'post_rgb_positive_pairs':int((post>0).sum()),
        'pre_positive_post_nonpositive_pairs':int(((pre>0)&(post<=0)).sum()),
        'post_rgb_min':float(post.min()),'post_rgb_max':float(post.max()),
        'post_rgb_sample_std':float(post.std(unbiased=True)),
        'mae_over_15_pairs':int((mae>15).sum()),'psnr_below_25_pairs':int((psnr<25).sum()),
        'mae_min':float(mae.min()),'mae_max':float(mae.max()),
        'psnr_min':float(psnr.min()),'psnr_max':float(psnr.max()),
        'true_minus_max_wrong_shift_mean':float(margin.mean()),
        'mean_soft_gain_is_not_full_AR_or_PNG_expectation':True})
(cache/'cuda_additional_diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
