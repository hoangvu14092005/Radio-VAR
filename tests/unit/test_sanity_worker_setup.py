"""Exercise calibration control flow without provisioning or importing the CLI."""
import ast
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os
import secrets
import time
import torch
from PIL import Image


def test_worker_collects_eight_clean_rows_before_sampler_eval(tmp_path,monkeypatch):
    device=torch.device(os.environ.get('KMBC_TEST_DEVICE','cpu'))
    root=Path(__file__).resolve().parents[2]
    source=ast.parse((root/'scripts/run_embedding_sanity.py').read_text())
    main=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    module=ast.Module(body=[main],type_ignores=[])
    config=json.loads((root/'configs/sanity_embedding_v1.json').read_text())
    saved={}
    class ReachedEval(Exception): pass
    class Runtime:
        count=0
        def __init__(self,*args):
            self.model=torch.nn.Module()
            self.model.head=torch.nn.Linear(1,1,device=device).requires_grad_(False)
            self.codec_id='fixture'
            self.vae=SimpleNamespace(args=SimpleNamespace(encoder_dtype='fp32'))
        def generate(self,*args):
            Runtime.count+=1
            return Image.new('RGB',(1,1)),None,{}
        def encode(self,image): return Runtime.count
        @property
        def sampler(self): raise ReachedEval()
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'get_device_capability',lambda *_:(7,5))
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda *_:'fixture')
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda:None)
    monkeypatch.setattr(torch,'__version__','2.11.0+cu130')
    cfg=SimpleNamespace(cfg=3.,temperature=1.,top_k=900,top_p=.97)
    env={'C':config,'torch':torch,'ROOT':root,'OUT':tmp_path,'time':time,'sys':SimpleNamespace(version='fixture'),
         'secrets':secrets,'projection':lambda *_:(None,[1/32**.5]*32),
         'save':lambda name,value:saved.update({name:value}),'sha256':lambda _:hashlib.sha256(b'fixture').hexdigest(),
         'Path':Path,'__file__':str(root/'scripts/run_embedding_sanity.py'),
         'subprocess':SimpleNamespace(check_output=lambda *a,**kw:'fixture'),
         'public':{},'head_inputs':[],'load_config':lambda _:cfg,'InfinityRuntime':Runtime,
         'DEVICE':device,'args':SimpleNamespace(gpu_only=False),
         'CONFIG_PATH':root/'configs/sanity_embedding_v1.json',
         'cutoff':lambda:None,'features':lambda value:torch.arange(1,33,device=device).float()*value,
         'state':{'status':'RUNNING'},'START':time.monotonic()}
    exec(compile(module,'worker-calibration-fixture','exec'),env)
    import pytest
    with pytest.raises(ReachedEval): env['main']()
    assert Runtime.count==8
    assert saved['normalization.private.json']['n']==8
    assert min(saved['normalization.private.json']['std'])>0
