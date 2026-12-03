"""Generate quality features from RGB manifests and local metric weights."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize

from kmbc.data.splits import verify_matched
from kmbc.utils.checkpoint import sha256
from kmbc.utils.device import Blocked
from .experiments import validate_independence


def local_models(inception_path, clip_path, lpips_path, device_name):
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise Blocked("CUDA unavailable for quality extraction. Use quality_device: cpu.")
    try:
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
        from transformers import AutoProcessor, CLIPModel
    except (ImportError, RuntimeError) as exc:
        raise Blocked(f"Install the optional quality dependencies: {exc}") from exc
    inception = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"], str(inception_path)).eval().to(device)
    processor = AutoProcessor.from_pretrained(clip_path, local_files_only=True, trust_remote_code=False)
    clip = CLIPModel.from_pretrained(clip_path, local_files_only=True, use_safetensors=True).eval().to(device)
    lpips = torch.jit.load(str(lpips_path), map_location=device).eval() if lpips_path else None
    clip_digest = hashlib.sha256()
    for file in sorted(clip_path.rglob("*")):
        if file.is_file() and file.suffix in {".json", ".safetensors", ".txt", ".model"}:
            stamp = f"{file.relative_to(clip_path).as_posix()}:{sha256(file)}"
            clip_digest.update(stamp.encode())
    identity = f"torch-fidelity-0.3.0:2048:{sha256(inception_path)};CLIP:{clip_digest.hexdigest()}"
    if lpips_path:
        identity += f";LPIPS:{sha256(lpips_path)}"
    return inception, processor, clip, lpips, device, identity


@torch.inference_mode()
def extract(clean, marked, reference, out: Path, inception, processor, clip, lpips, device, identity):
    verify_matched(clean, marked)
    validate_independence({"candidate_pairs": clean + marked, "reference": reference})
    if min(len(clean), len(reference)) < 2:
        raise ValueError("Quality requires at least two pairs and two independent reference images")

    def rgb(row):
        if row.rgb is None:
            raise ValueError(f"Missing RGB file for {row.sample_id}")
        with Image.open(row.rgb) as img:
            return img.convert("RGB")

    def tensor(image):
        return torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0).to(device)

    def row_feature(x):
        (vector,) = inception(x)
        if vector.shape != (1, 2048):
            raise ValueError("Expected a single 2048-dimensional Inception pool feature")
        return vector.float().cpu().numpy()[0]

    def alignment(image, prompt):
        inputs = processor(images=image, text=[prompt], return_tensors="pt", truncation=True)
        output = clip(**{k: v.to(device) for k, v in inputs.items()})
        return float((normalize(output.image_embeds.float()) * normalize(output.text_embeds.float())).sum())

    results = {key: [] for key in ("inception_clean", "inception_marked", "inception_reference",
                                   "clip_clean", "clip_marked")}
    if lpips is not None:
        results["lpips"] = []
    for a, b in zip(clean, marked, strict=True):
        first, second = rgb(a), rgb(b)
        x, y = tensor(first), tensor(second)
        results["inception_clean"].append(row_feature(x))
        results["inception_marked"].append(row_feature(y))
        results["clip_clean"].append(alignment(first, a.prompt))
        results["clip_marked"].append(alignment(second, b.prompt))
        if lpips is not None:
            if x.shape != y.shape:
                raise ValueError("LPIPS needs same-size paired images")
            results["lpips"].append(float(lpips(x.float() / 127.5 - 1, y.float() / 127.5 - 1).mean()))
    results["inception_reference"] = [row_feature(tensor(rgb(row))) for row in reference]
    out.mkdir(parents=True, exist_ok=True)
    target = out / "quality_features.npz"
    temporary = out / "quality_features.tmp.npz"
    np.savez_compressed(temporary, **results, image_ids=[r.sample_id for r in clean], extractor_id=identity)
    temporary.replace(target)
    return {"features": str(target), "pair_count": len(clean), "reference_count": len(reference),
            "extractor_id": identity}
