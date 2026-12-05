"""R1-only codec cache producer. Frozen Reader anchors are checked locally.

Uses a private input plan with PNG hashes. It does not load keys, detector
directions, Transformer/T5 weights, optimizers or any M1/M2 trainer.
"""
from pathlib import Path
import argparse,hashlib,importlib,json,os,sys,time,traceback,zipfile,io,subprocess
import numpy as np
from PIL import Image
import torch

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,required=True,help='Checkout of the pinned baseline source')
parser.add_argument('--data',type=Path,required=True,help='Restored clean_bundle containing roles.json and cases/')
parser.add_argument('--vae',type=Path,required=True,help='Pinned infinity_vae_d32reg.pth')
parser.add_argument('--input-plan',type=Path,required=True,help='Private JSON containing expected codec/bundle/roles/PNG hashes')
parser.add_argument('--output',type=Path,required=True,help='Private cache destination outside Git')
args_run=parser.parse_args()
ROOT=args_run.root.resolve(); OUT=args_run.output.resolve()
if not OUT.is_relative_to(ROOT/'outputs'):
 raise ValueError('Cache must remain under private outputs of the selected checkout')
EXPECTED=json.loads(args_run.input_plan.read_text())['expected']
BASELINE_REV='4d718d0d3ce2d9f30692b2da37000146ca1de751'
UPSTREAM_REV='9f9fcd1de7ead377ddf1106db1249a35f3a59143'
if subprocess.check_output(['git','-C',str(ROOT/'third_party/Infinity'),'rev-parse','HEAD'],text=True).strip()!=UPSTREAM_REV:
 raise ValueError('Infinity upstream revision mismatch')
for relative in ('src/kmbc/adapters/infinity.py','src/kmbc/adapters/infinity_codec.py',
                 'src/kmbc/features/base.py','src/kmbc/features/feature_bank.py','src/kmbc/features/first_order.py'):
 original=subprocess.check_output(['git','-C',str(ROOT),'show',BASELINE_REV+':'+relative])
 if (ROOT/relative).read_bytes().replace(b'\r\n',b'\n')!=original.replace(b'\r\n',b'\n'):
  raise ValueError('Baseline dependency source drift')
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'src'))
from kmbc.config import load_config
from kmbc.adapters.infinity import InfinityRuntime,arguments
from kmbc.adapters.infinity_codec import vae_schedule
from kmbc.features.feature_bank import FeatureBank
from kmbc.utils.logging import write_json
from kmbc.utils.reproducibility import seed_all

START=time.monotonic()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as stream:
  for chunk in iter(lambda:stream.read(4*1024**2),b''): h.update(chunk)
 return h.hexdigest()
def canonical(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
state={'stage':'R1','status':'RUNNING','reencoded':0,'training':'NOT_EXECUTED','R2_executed':False,
       'source_revision':'4d718d0d3ce2d9f30692b2da37000146ca1de751','worker_sha256':sha(__file__)}
def run():
 assert torch.cuda.is_available() and torch.cuda.get_device_capability(0)==(7,5)
 assert str(torch.__version__)=='2.11.0+cu130', 'Use the recorded baseline PyTorch build'
 torch.set_num_threads(2); seed_all(42)
 data=args_run.data.resolve()
 roles=json.loads((data/'roles.json').read_text()); assert canonical(roles)==EXPECTED['roles_sha256']
 cfg=load_config(ROOT/'configs/alt_t4_fp16.yaml')
 vae_file=args_run.vae.resolve(); assert sha(vae_file)==EXPECTED['vae_sha256']
 # Same upstream loader, model shape and transform as InfinityRuntime; no Transformer/T5 instantiation.
 from transformers import AutoTokenizer,T5EncoderModel,T5TokenizerFast
 from kmbc.adapters.t4_attention import install_flash_attn_import_shim,restore_flash_attn_import
 previous=install_flash_attn_import_shim(); sys.path.insert(0,str(ROOT/'third_party/Infinity'))
 try: entry=importlib.import_module('tools.run_infinity')
 finally:
  sys.path.pop(0); restore_flash_attn_import(previous)
 assert Path(entry.__file__).resolve().is_relative_to((ROOT/'third_party/Infinity').resolve())
 parser=argparse.ArgumentParser(); entry.add_common_arguments(parser); args=parser.parse_args(arguments(cfg,ROOT)); args.vae_path=str(vae_file)
 schedule=entry.dynamic_resolution_h_w[cfg.pn_ratio][cfg.pn]
 rt=InfinityRuntime.__new__(InfinityRuntime)
 rt.entry=entry; rt.cfg=cfg; rt.device=torch.device('cuda:0'); rt.height,rt.width=schedule['pixel']
 rt.schedule=[(1,h,w) for _,h,w in schedule['scales']]; rt.codec_schedule=vae_schedule(rt.schedule,cfg.patchify)
 rt.codec_id=f'infinity-2b-reg/d32reg/e7108923/{cfg.pn}/{cfg.pn_ratio}/patchify={cfg.patchify}/{cfg.experiment_tag}'
 assert rt.codec_id==EXPECTED['codec_id']
 rt.vae=entry.load_visual_tokenizer(args).eval().requires_grad_(False)
 assert rt.vae.args.encoder_dtype=='fp32' and next(rt.vae.encoder.parameters()).dtype==torch.float32
 rt.vae.decoder.cpu(); torch.cuda.empty_cache()
 bank=FeatureBank(('F0',)); ids=[]; labels=[]; features=[]; manifest=[]; repeat=None
 code_zip=OUT/'post_rgb_codes.private.zip'
 with torch.no_grad(),zipfile.ZipFile(code_zip,'w',compression=zipfile.ZIP_STORED) as archive:
  for role,rows in roles.items():
   for row in rows:
    if time.monotonic()-START>1400: raise TimeoutError('R1 worker cutoff before overall 1800s session limit')
    p=data/'cases'/row['id']/'images'/(row['id']+'.png'); rgb_hash=sha(p)
    assert rgb_hash==EXPECTED['png_sha256'][row['id']]
    with Image.open(p) as image: codes=rt.encode(image)
    assert len(codes)==13
    cpu=[x.cpu().to(torch.uint8) for x in codes]
    if repeat is None:
     with Image.open(p) as image: again=[x.cpu().to(torch.uint8) for x in rt.encode(image)]
     repeat={'id':row['id'],'bit_mismatches':sum(int((a!=b).sum()) for a,b in zip(cpu,again))}
     assert repeat['bit_mismatches']==0
    f=torch.stack([x.values[0] for x in bank.extract(cpu)]).numpy()
    assert f.shape==(13,32) and np.isfinite(f).all()
    payload=io.BytesIO(); np.savez_compressed(payload,**{f'scale_{i}':x.numpy() for i,x in enumerate(cpu)})
    raw=payload.getvalue(); archive.writestr(row['id']+'.npz',raw)
    ids.append(row['id']); labels.append(role); features.append(f)
    manifest.append({'id':row['id'],'role':role,'group':row['group'],'seed':row['seed'],'rgb_sha256':rgb_hash,'codes_member':row['id']+'.npz','codes_sha256':hashlib.sha256(raw).hexdigest()})
    state['reencoded']=len(ids)
    if len(ids)%20==0:
     write_json(OUT/'execution.json',state); print('R1 encoded',len(ids),'/376',flush=True)
    del codes,cpu
 f=np.stack(features); assert len(ids)==376
 np.savez_compressed(OUT/'post_rgb_features.private.npz',ids=np.array(ids),roles=np.array(labels),features=f)
 anchors={'status':'CHECK_LOCALLY_WITH_FROZEN_READER'}
 passed=True
 write_json(OUT/'cache_manifest.private.json',{'schema_version':1,'origin':'post-rgb-encode','codec_id':rt.codec_id,
    'baseline_bundle_sha256':EXPECTED['bundle_sha256'],'roles_sha256':EXPECTED['roles_sha256'],
    'vae_sha256':EXPECTED['vae_sha256'],'encoder_dtype':'fp32','outer_autocast':False,
    'source_revision':state['source_revision'],'worker_sha256':state['worker_sha256'],
    'entries':manifest,'archive_sha256':sha(code_zip),'feature_cache_sha256':sha(OUT/'post_rgb_features.private.npz')},private=True)
 summary={'stage':'R1','status':'PASS_REENCODE' if passed else 'BASELINE_REPLAY_MISMATCH','n':376,
    'profile':cfg.experiment_tag,'codec_id':rt.codec_id,'encoder_dtype':'fp32','batch_size':1,
    'torch':torch.__version__,'python':sys.version.split()[0],'gpu':torch.cuda.get_device_name(0),
    'gpu_count_allocated':torch.cuda.device_count(),'repeat_check':repeat,'baseline_anchors':anchors,
    'train_m1':'NOT_EXECUTED','train_m2':'NOT_EXECUTED','R2':'NOT_EXECUTED',
    'diagnostic_cohort_policy':'hard32 only; other roles cached without selecting/tuning Reader',
    'elapsed_worker_seconds':time.monotonic()-START}
 write_json(OUT/'reencode_summary.json',summary)
 state.update(status='COMPLETE' if passed else 'BLOCKED',result=summary['status'])
try:
 write_json(OUT/'execution.json',state); run()
except Exception:
 state.update(status='BLOCKED',error=traceback.format_exc()); print(state['error'],flush=True)
finally:
 state['elapsed_worker_seconds']=time.monotonic()-START
 write_json(OUT/'execution.json',state); print('R1 final',state['status'],state.get('result'),flush=True)
if state['status']!='COMPLETE':
 raise SystemExit(2)
