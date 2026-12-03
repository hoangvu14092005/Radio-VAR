"""Audit the upstream VAR tokenizer on RGB independently of Infinity BSQ."""
import importlib
import json
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps
import torch

from kmbc.adapters.var import from_var_tokenizer
from kmbc.utils.checkpoint import pinned_checkout, verify
from kmbc.utils.device import Blocked
from kmbc.utils.logging import write_json


def tokenizer_class(source):
    # Import only the tokenizer and its relative modules. VAR's package root also
    # imports dev-time Transformer kernels and shadows the generic "models" name.
    package = "_kmbc_pinned_var_tokenizer"
    if package in sys.modules and sys.modules[package].__path__ != [str(source / "models")]:
        raise ValueError("A different VAR tokenizer checkout is already imported")
    if package not in sys.modules:
        module = ModuleType(package)
        module.__path__ = [str(source / "models")]
        sys.modules[package] = module
    distributed = importlib.util.spec_from_file_location("dist", source / "dist.py")
    module = importlib.util.module_from_spec(distributed)
    distributed.loader.exec_module(module)
    # VAR quant.py imports its own dist.py by absolute name.
    with patch.dict(sys.modules, {"dist": module}):
        predictor = importlib.import_module(package + ".vqvae").VQVAE
        imported = {k: v for k, v in sys.modules.items() if k.startswith(package + ".")}
    sys.modules.update(imported)
    return predictor


@torch.inference_mode()
def audit(root, examples, output, device_name):
    spec = json.loads((root / "manifests/var_checkpoint.json").read_text())
    source = root / "third_party/VAR"
    upstream = json.loads((root / "manifests/upstream_revisions.json").read_text())["VAR"]
    pinned_checkout(source, upstream["commit"])
    if not examples:
        raise ValueError("VAR tokenizer audit requires RGB samples")
    checkpoint = root / spec["path"]
    verify(checkpoint, spec["sha256"])
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise Blocked("CUDA unavailable for VAR tokenizer audit")
    vae = tokenizer_class(source)(vocab_size=4096, z_channels=32, ch=160, test_mode=True, share_quant_resi=4)
    vae.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    vae = vae.eval().to(device)
    schedule = vae.quantize.v_patch_nums
    size = schedule[-1] * vae.downsample
    rows = []
    for row in examples:
        if row.rgb is None:
            raise ValueError(f"{row.sample_id} needs an RGB path")
        with Image.open(row.rgb) as im:
            img = ImageOps.fit(im.convert("RGB"), (size, size), method=Image.Resampling.BICUBIC)
        data = torch.from_numpy(np.array(img)).movedim(-1, 0).unsqueeze(0).to(device, dtype=torch.float32)
        features = from_var_tokenizer(vae, data / 127.5 - 1, schedule)
        rows.append({"id": row.sample_id, "per_scale": [{k: v[0].cpu().tolist() for k, v in scale.items()}
                                                       for scale in features]})
    write_json(output / "var_features.json", {"checkpoint": spec["sha256"], "schedule": list(schedule), "rows": rows})
    return {"n": len(rows), "scope": "VAR tokenizer feature audit", "scale_count": len(schedule)}
