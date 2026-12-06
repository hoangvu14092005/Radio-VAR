"""Bounded frozen-Infinity embedding/gradient diagnostics, never model training."""
from pathlib import Path
import argparse,copy,hashlib,json,math,os,secrets,subprocess,sys,time,traceback
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,required=True)
args=parser.parse_args(); ROOT=args.root.resolve()
sys.path.insert(0,str(ROOT/'src'))
from kmbc.config import load_config
from kmbc.adapters.infinity import InfinityRuntime
from kmbc.adapters.infinity_codec import as_codec_bits
from kmbc.evaluation.embedding_sanity import feature_score,guided_logits,gradient_probe
from kmbc.features.feature_bank import FeatureBank
from kmbc.reader.projection import projection
from kmbc.training.lora import LoRALinear
from kmbc.utils.checkpoint import sha256
from kmbc.utils.reproducibility import seed_all

C=json.loads((ROOT/'configs/sanity_embedding_v1.json').read_text()); START=time.monotonic()
OUT=ROOT/'outputs/embedding_sanity'; OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(C['cpu_threads']); seed_all(C['seed'])
state={'status':'RUNNING','stage':'EMBEDDING_SANITY','protocol_id':C['protocol_id'],
       'M1_training':'NOT_EXECUTED','M2_training':'NOT_EXECUTED','optimizer_steps':0,
       'R2_executed':False,'models_updated':False,'completed_pairs':0}
public={}; records=[]; cal=[]; probe_rows=[]

def save(name,value):
    target=OUT/name; temporary=target.with_suffix(target.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n'); temporary.replace(target)

def cutoff():
    if time.monotonic()-START>C['worker_cutoff_seconds']: raise TimeoutError('Worker cutoff, preserve partial receipts')

def features(codes,kind='F1',scale=2):
    return FeatureBank((kind,),cyclic=True,centered=False).extract(codes)[scale].values[0].cpu().float()

def mc_probe(x,kind,u,sigma):
    """Measure independent-bit expectation against sampling, with SE guard."""
    x=x.detach().cpu().double(); u=u.cpu().double(); sigma=sigma.cpu().double()
    p=x.softmax(-1)[...,1]; generator=torch.Generator().manual_seed(92817)
    draws=torch.bernoulli(p.expand(8192,*p.shape[1:]),generator=generator)
    f=FeatureBank((kind,)).extract([draws],soft=False)[0].values
    score=(f/sigma)@u
    expected=float(feature_score(x,kind,u,sigma))
    observed=float(score.mean()); se=float(score.std(unbiased=True)/len(score)**.5)
    return {'expected':expected,'observed':observed,'standard_error':se,'samples':8192,
            'absolute_error':abs(observed-expected),
            'status':'PASS' if abs(observed-expected)<=6*se+1e-6 else 'FAIL'}


def head_probe(head,activation,u,sigma):
    """FP32 shadow of actual frozen head, real activations, no optimizer step."""
    layer=LoRALinear(copy.deepcopy(head).float().cpu(),C['rank_probe'])
    x=activation.detach().float().cpu(); before={n:p.detach().clone() for n,p in layer.named_parameters()}
    sigma=sigma.cpu().float();u=u.cpu().float()
    def loss():
        raw=layer(x); guided=3*raw[:1]-2*raw[1:2] if len(raw)==2 else raw
        grid=guided.reshape(1,4,4,32,2)
        return torch.nn.functional.softplus(.5-feature_score(grid,'F1',u,sigma)).mean()
    value=loss(); ga,gb=torch.autograd.grad(value,(layer.a,layer.b))
    initial={'loss':float(value),'grad_A_norm':float(ga.norm()),'grad_B_norm':float(gb.norm()),
             'expected_A_zero_at_B_zero':bool(torch.count_nonzero(ga)==0),
             'finite':bool(torch.isfinite(ga).all() and torch.isfinite(gb).all())}
    # Perturb the diagnostic shadow only, never the loaded Infinity model.
    with torch.no_grad(): layer.b.copy_(torch.sin(torch.arange(layer.b.numel()).reshape_as(layer.b))*.001)
    value=loss();ga,gb=torch.autograd.grad(value,(layer.a,layer.b))
    direction=gb/(gb.norm()+1e-30); original=layer.b.detach().clone(); eps=.001
    with torch.no_grad(): layer.b.copy_(original+eps*direction)
    plus=float(loss())
    with torch.no_grad(): layer.b.copy_(original-eps*direction)
    minus=float(loss())
    with torch.no_grad(): layer.b.copy_(original)
    numeric=(plus-minus)/(2*eps); analytic=float((gb*direction).sum())
    relative=abs(numeric-analytic)/max(abs(numeric),abs(analytic),1e-8)
    nonzero={'grad_A_norm':float(ga.norm()),'grad_B_norm':float(gb.norm()),
             'finite_difference':numeric,'autograd_directional':analytic,'relative_error':relative}
    # Restore all shadow params to prove no learned state is retained.
    with torch.no_grad():
        for n,p in layer.named_parameters(): p.copy_(before[n])
    unchanged=all(torch.equal(p,before[n]) for n,p in layer.named_parameters())
    good=initial['finite'] and initial['expected_A_zero_at_B_zero'] and initial['grad_B_norm']>0
    good=good and float(ga.norm())>0 and relative<.05 and unchanged
    return {'status':'PASS' if good else 'FAIL','scope':'FP32_SHADOW_REAL_HEAD_REAL_ACTIVATIONS_ONLY',
            'initial':initial,'nonzero_B_probe':nonzero,'restored':unchanged,'optimizer_steps':0,
            'full_transformer_backprop':'NOT_EXECUTED','full_G3_gate':'NOT_SATISFIED_BY_THIS_PROBE'}


def main():
    cal=[]
    assert C['training_allowed'] is False and C['R2_allowed'] is False
    assert torch.cuda.is_available() and torch.cuda.get_device_capability(0)==(7,5)
    assert str(torch.__version__)=='2.11.0+cu130'
    cfg=load_config(ROOT/'configs/alt_t4_fp16.yaml')
    assert (cfg.cfg,cfg.temperature,cfg.top_k,cfg.top_p)==(3.,1.,900,.97)
    # Fresh prompt IDs: refuse exact overlap with any existing public corpus prompt.
    prompts=C['calibration_prompts']+C['evaluation_prompts']
    assert len(set(p.strip().casefold() for p in prompts))==16
    ledger=[{'id':f'sanity-v1-{i:02}','role':'normalization' if i<8 else 'evaluation',
             'group':f'sanity-v1-source-{i:02}','prompt':p,'seed':C['seed']+1000+i} for i,p in enumerate(prompts)]
    save('ledger.private.json',ledger)
    secret=secrets.token_bytes(32); (OUT/'diagnostic_key.private.bin').write_bytes(secret)
    u=torch.tensor(projection(secret,2,32)[1],dtype=torch.float32)
    wrong=[torch.tensor(projection(secrets.token_bytes(32),2,32)[1],dtype=torch.float32) for _ in range(5)]
    save('diagnostic_carriers.private.json',{'true':u.tolist(),'wrong':[w.tolist() for w in wrong]})
    public.update(protocol_id=C['protocol_id'],config_sha256=sha256(ROOT/'configs/sanity_embedding_v1.json'),
        worker_sha256=sha256(Path(__file__)),module_sha256=sha256(ROOT/'src/kmbc/evaluation/embedding_sanity.py'),
        source_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        python=sys.version.split()[0],torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
        checkpoint_hash_verification='performed_by_InfinityRuntime_ensure_gpu',
        baseline_modified=False,M1_training='NOT_EXECUTED',M2_training='NOT_EXECUTED',optimizer_steps=0)
    save('runtime.json',public)
    torch.cuda.reset_peak_memory_stats(); t=time.monotonic()
    rt=InfinityRuntime(cfg,ROOT)
    public['model_load_seconds']=time.monotonic()-t
    public['codec_id']=rt.codec_id;public['vae_encoder_dtype']=rt.vae.args.encoder_dtype
    assert rt.vae.args.encoder_dtype=='fp32'
    # Freeze/fingerprint a tensor from each named parameter, plus entire output head.
    head_before={n:p.detach().cpu().clone() for n,p in rt.model.head.named_parameters()}
    parameter_markers={n:(p._version,float(p.detach().flatten()[0])) for n,p in rt.model.named_parameters() if p.numel()}
    public['all_model_parameters_frozen']=all(not p.requires_grad for p in rt.model.parameters())
    for row in ledger[:8]:
        cutoff(); image,trace,timing=rt.generate(row['prompt'],row['seed'])
        image.save(OUT/(row['id']+'.png'))
        rgb=rt.encode(image); cal.append(features(rgb))
        print('SANITY_CAL',len(cal),'/8',flush=True)
        save('execution.json',{**state,'normalization_rows':len(cal),'elapsed_seconds':time.monotonic()-START})
    cal=torch.stack(cal).double();mu=cal.mean(0);sigma=cal.std(0,unbiased=True)
    if (sigma<C['minimum_std']).any(): raise ValueError('Independent F1 normalization has degenerate coordinates; do not choose another feature silently')
    save('normalization.private.json',{'n':8,'mean':mu.tolist(),'std':sigma.tolist(),'independent_roles':True})
    public['normalization']={'n':8,'retained_dimensions':32,'min_std':float(sigma.min()),'max_std':float(sigma.max())}
    sigma=sigma.float(); mu=mu.float()
    active={}; head_inputs=[]
    original_sample=rt.sampler.sample_with_top_k_top_p_also_inplace_modifying_logits_
    def head_hook(module,inputs):
        if inputs[0].shape[1]==16: head_inputs.append(inputs[0].detach().cpu().clone())
    handle=rt.model.head.register_forward_pre_hook(head_hook)
    @contextmanager
    def intervention(strength):
        calls=0
        def sample(value,*a,**kw):
            nonlocal calls
            index=calls;calls+=1
            if index==2:
                grid=value.detach().float().reshape(1,4,4,32,2)
                active['guided_input']=grid.cpu().clone()
                before=value.detach().float().clone()
                out,r=guided_logits(grid,'F1',u,sigma,strength,mu)
                # kappa=0 must preserve exact dtype and original upstream RNG path.
                if strength:
                    value.copy_(out.reshape_as(value).to(value))
                pre=value.detach().float().clone()
                bits=original_sample(value,*a,**kw)
                post=value.detach().float().reshape(1,4,4,32,2)
                r['post_filter_soft_score']=float(feature_score(post,'F1',u,sigma,mu))
                r['saturated_probability_fraction']=float(((post.softmax(-1)[...,1]<1e-6)|(post.softmax(-1)[...,1]>1-1e-6)).float().mean())
                r['actual_fp16_logit_change_max']=float((pre-before).abs().max())
                active['guidance']=r
                return bits
            return original_sample(value,*a,**kw)
        with patch.object(rt.sampler,'sample_with_top_k_top_p_also_inplace_modifying_logits_',sample): yield
        assert calls==13
    def generate(row,strength):
        active.clear()
        with intervention(strength): image,trace,timing=rt.generate(row['prompt'],row['seed'])
        return image,trace,timing,dict(active)
    def score(f,carrier): return float(((f-mu)/sigma)@carrier)
    for index,row in enumerate(ledger[8:]):
        cutoff(); base,bt,tm,ba=generate(row,0.)
        base.save(OUT/(row['id']+'-base.png')); brgb=rt.encode(base)
        bf=features(brgb); bpre=features([as_codec_bits(x) for x in bt.codec_bits])
        if index==0:
            # Compare against the original sampler with no custom context at all.
            exact,et,_=rt.generate(row['prompt'],row['seed'])
            zero_bits=sum(int((a!=b).sum()) for a,b in zip(bt.codec_bits,et.codec_bits))
            zero_rgb=int(np.count_nonzero(np.asarray(base)!=np.asarray(exact)))
            public['zero_strength_parity']={'bit_mismatches':zero_bits,'rgb_mismatches':zero_rgb,
                'status':'PASS' if zero_bits==zero_rgb==0 else 'FAIL'}
            if zero_bits or zero_rgb: raise ValueError('Zero-strength changed the upstream generation')
            x=ba['guided_input']
            for kind,width in [('F0',32),('F1',32),('F2',32),('F3',64)]:
                uu=torch.tensor(projection(secret,2,width)[1]);ss=torch.ones(width)
                probe_rows.append({'feature':kind,'gradient':gradient_probe(x,kind,uu,ss),
                                   'monte_carlo':mc_probe(x,kind,uu,ss)})
            probe_rows.append({'feature':'F1_normalized','gradient':gradient_probe(x,'F1',u,sigma,mu),
                               'monte_carlo':mc_probe(x,'F1',u,sigma)})
            public['math_probes']=probe_rows
            if not all(p['gradient']['status']=='PASS' and p['monte_carlo']['status']=='PASS' for p in probe_rows):
                raise ValueError('Gradient or conditional-independent expectation parity failed')
            public['head_gradient_probe']=head_probe(rt.model.head,head_inputs[0],u,sigma)
            save('public_summary.json',public)
        for strength in C['strengths']:
            cutoff(); marked,mt,timing,ma=generate(row,strength)
            marked.save(OUT/(row['id']+f'-k{strength}.png'))
            mrgb=rt.encode(marked);mf=features(mrgb);mpre=features([as_codec_bits(x) for x in mt.codec_bits])
            delta=((mf-bf)/sigma)*u; arr=np.abs(delta.numpy()); denom=float(arr.sum())
            a=np.asarray(base,dtype=float);b=np.asarray(marked,dtype=float);mse=float(np.mean((a-b)**2))
            receipt={'id':row['id'],'group':row['group'],'strength':strength,
              'clean_true_score':score(bf,u),'marked_true_score':score(mf,u),
              'clean_wrong_scores':[score(bf,w) for w in wrong],
              'marked_wrong_scores':[score(mf,w) for w in wrong],
              'pre_rgb_score_delta':score(mpre,u)-score(bpre,u),'post_rgb_score_delta':float(delta.sum()),
              'positive_coordinate_fraction':float((delta>0).float().mean()),
              'top2_abs_shift_share':float(np.sort(arr)[-2:].sum()/denom) if denom else None,
              'pixel_mae_8bit':float(np.abs(a-b).mean()),
              'pixel_psnr_db':10*math.log10(255**2/mse) if mse>0 else None,
              'guidance':ma['guidance'],'timing':timing,
              'base_rgb_sha256':sha256(OUT/(row['id']+'-base.png')),
              'marked_rgb_sha256':sha256(OUT/(row['id']+f'-k{strength}.png'))}
            records.append(receipt)
            np.savez_compressed(OUT/(row['id']+f'-k{strength}.private.npz'),
                                clean=bf.numpy(),marked=mf.numpy(),signed_delta=delta.numpy())
            state['completed_pairs']=len(records)
            save('per_pair.private.json',records);save('execution.json',state)
            print('SANITY_PAIR',len(records),'/16','k',strength,'delta',receipt['post_rgb_score_delta'],flush=True)
        head_inputs.clear()
    handle.remove()
    public['head_parameters_unchanged']=all(torch.equal(p.detach().cpu(),head_before[n]) for n,p in rt.model.head.named_parameters())
    public['model_parameter_markers_unchanged']=all((p._version,float(p.detach().flatten()[0]))==parameter_markers[n] for n,p in rt.model.named_parameters() if p.numel())
    public['results']=[]
    for strength in C['strengths']:
        rr=[r for r in records if r['strength']==strength]
        def mean(k): return float(np.mean([r[k] for r in rr]))
        shifts=np.array([r['post_rgb_score_delta'] for r in rr])
        wrong_shift=np.array([[m-c for m,c in zip(r['marked_wrong_scores'],r['clean_wrong_scores'])] for r in rr])
        public['results'].append({'strength':strength,'paired_groups':len(rr),
          'positive_post_rgb_pairs':int((shifts>0).sum()),'mean_post_rgb_delta':mean('post_rgb_score_delta'),
          'median_post_rgb_delta':float(np.median(shifts)),'mean_pre_rgb_delta':mean('pre_rgb_score_delta'),
          'mean_clean_true_score':mean('clean_true_score'),'mean_marked_true_score':mean('marked_true_score'),
          'mean_wrong_key_shift':float(wrong_shift.mean()),'true_shift_above_all_wrong_keys_groups':int((shifts>wrong_shift.max(1)).sum()),
          'positive_coordinate_fraction_mean':mean('positive_coordinate_fraction'),
          'top2_abs_shift_share_mean':mean('top2_abs_shift_share'),
          'pixel_mae_8bit_mean':mean('pixel_mae_8bit'),
          'pixel_psnr_db_mean':float(np.mean([r['pixel_psnr_db'] for r in rr if r['pixel_psnr_db'] is not None])),
          'generation_seconds_mean':float(np.mean([r['timing']['seconds'] for r in rr]))})
    public['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
    public['peak_reserved_bytes']=torch.cuda.max_memory_reserved()
    public['n_normalization']=8;public['n_evaluation_groups']=8;public['n_wrong_keys']=5
    public['efficacy_scope']='EXPLORATORY_TRAINING_FREE_INTERVENTION_NOT_M1_OR_M2'
    public['FPR_TPR']='NOT_ESTIMATED_NO_INDEPENDENT_THRESHOLD_CALIBRATION'
    good=public['head_parameters_unchanged'] and public['model_parameter_markers_unchanged']
    good=good and public['head_gradient_probe']['status']=='PASS'
    public['numerical_status']='PASS' if good else 'FAIL'
    public['embedding_status']='EXPLORATORY_SIGNAL' if any(r['positive_post_rgb_pairs']>=6 for r in public['results']) else 'INCONCLUSIVE'
    public['training_authorized']=False
    state['status']='COMPLETE'


try:
    save('execution.json',state);main()
except Exception:
    state.update(status='BLOCKED',error=traceback.format_exc());print(state['error'],flush=True)
finally:
    state['elapsed_seconds']=time.monotonic()-START
    public.update(execution_status=state['status'],completed_pairs=len(records),elapsed_worker_seconds=state['elapsed_seconds'],
                  M1_training='NOT_EXECUTED',M2_training='NOT_EXECUTED',optimizer_steps=0,training_authorized=False)
    save('public_summary.json',public);save('execution.json',state)
    print('SANITY_FINAL',state['status'],'PAIRS',len(records),flush=True)
raise SystemExit(0 if state['status']=='COMPLETE' else 2)
