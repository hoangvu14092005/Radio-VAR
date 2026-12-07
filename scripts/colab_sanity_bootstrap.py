"""Provision pinned public dependencies/checkpoints, then run sanity only.

Execute in a disposable free Colab T4 session. No account tokens are required.
The parent timeout applies to downloads, installation and the worker together.
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time,zipfile
from concurrent.futures import ThreadPoolExecutor

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,required=True)
args=parser.parse_args()
ROOT=args.root.resolve(); START=time.monotonic()
OUT=ROOT/'outputs/embedding_sanity_gpu_v2'; OUT.mkdir(parents=True,exist_ok=True)
if (OUT/'execution.json').exists():
    raise RuntimeError('Existing sanity receipt found: preserve it; use a fresh runtime for a new authorized attempt')
CFG=json.loads((ROOT/'configs/sanity_embedding_gpu_v2.json').read_text())
LIMIT=CFG['job_cutoff_seconds']

def command(*values):
    remaining=LIMIT-(time.monotonic()-START)
    if remaining<1: raise TimeoutError('Colab total job cutoff')
    subprocess.run([str(x) for x in values],check=True,timeout=remaining)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()

status='BLOCKED'
try:
    command('git','-C',ROOT,'submodule','update','--init','--depth','1','third_party/Infinity')
    command(sys.executable,'-m','pip','install','--quiet','--no-input',
            'transformers==4.55.4','timm==0.9.6','typed-argument-parser','easydict',
            'omegaconf','kornia','gputil','colorama','sentencepiece','torch-fidelity==0.3.0')
    command(sys.executable,'-m','pip','install','--quiet','--no-input','torch==2.11.0',
            'torchvision==0.26.0','torchaudio==2.11.0','--index-url','https://download.pytorch.org/whl/cu130')
    manifest=json.loads((ROOT/'manifests/checkpoints.json').read_text())
    # Use a child interpreter after replacing Torch imported by notebook kernels.
    from huggingface_hub import hf_hub_download,snapshot_download
    def fetch(item):
        target=ROOT/item['path']; target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists() or sha(target)!=item['sha256']:
            path=hf_hub_download('FoundationVision/infinity',target.name,revision=item['revision'],
                                 local_dir=target.parent)
            assert Path(path).resolve()==target.resolve()
        assert sha(target)==item['sha256']
        print('Pinned checkpoint PASS',target.name,flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch,manifest['files']))
    text=manifest['text_encoder']
    snapshot_download(text['repo'],revision=text['revision'],local_dir=ROOT/text['path'],
                      allow_patterns=text['allow_patterns'],max_workers=2)
    for name,digest in text['sha256'].items(): assert sha(ROOT/text['path']/name)==digest
    print('Pinned T5 hashes PASS',flush=True)
    env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
         'MPLBACKEND':'Agg','PYTORCH_ALLOC_CONF':'expandable_segments:True'}
    subprocess.run([sys.executable,str(ROOT/'scripts/gpu_sanity_preflight.py')],
                   env=env,check=True,timeout=max(1,LIMIT-(time.monotonic()-START)))
    remaining=LIMIT-(time.monotonic()-START)
    result=subprocess.run([sys.executable,'-u',str(ROOT/'scripts/run_embedding_sanity.py'),
                           '--root',str(ROOT),'--gpu-only'],env=env,timeout=max(1,remaining))
    status='COMPLETE' if result.returncode==0 else 'WORKER_BLOCKED_OR_FAILED'
    if result.returncode==0:
        subprocess.run([sys.executable,str(ROOT/'scripts/check_embedding_sanity_cuda.py'),
                        '--root',str(ROOT),'--cache',str(OUT)],env=env,check=True,
                       timeout=max(1,LIMIT-(time.monotonic()-START)))
finally:
    (OUT/'colab_session.json').write_text(json.dumps({'status':status,'elapsed_seconds':time.monotonic()-START,
        'total_timeout_seconds':LIMIT,'M1_training':False,'M2_training':False,'optimizer_steps':0}))
    artifact=Path('/content/Sanity_GPU_v2_results.private.zip')
    with zipfile.ZipFile(artifact,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob('*'):
            if p.is_file(): z.write(p,str(p.relative_to(OUT)))
    print('SANITY_ARTIFACT',artifact,artifact.stat().st_size,flush=True)
if status!='COMPLETE': raise SystemExit(2)
