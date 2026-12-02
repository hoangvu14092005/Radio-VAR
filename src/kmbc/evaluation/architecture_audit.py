"""Derive expected schedule dimensions from the pinned source without CUDA."""
import importlib.util
import json
from pathlib import Path

from kmbc.utils.checkpoint import pinned_checkout
from .codec_retention import spatial_edges


def source_schedule(root: Path, cfg) -> list[dict]:
    manifest = json.loads((root / "manifests/upstream_revisions.json").read_text())
    infinity = root / "third_party/Infinity"
    pinned_checkout(infinity, manifest["Infinity"]["commit"])
    spec = importlib.util.spec_from_file_location(
        "kmbc_infinity_schedule", infinity / "infinity/utils/dynamic_resolution.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    entry = module.dynamic_resolution_h_w.get(cfg.pn_ratio, {}).get(cfg.pn)
    if not entry:
        raise ValueError("Scale schedule missing for the requested shape")
    factor = 2 if cfg.patchify else 1
    return [
        {"scale_id": i, "prediction_height": h, "prediction_width": w, "tokens": h * w,
         "codec_height": h * factor, "codec_width": w * factor,
         "configured_codec_bits": cfg.vae_bits, "expected_predictor_bits": cfg.vae_bits * factor**2,
         "valid_spatial_edges": spatial_edges(h * factor, w * factor), "evidence": "source-derived"}
        for i, (_, h, w) in enumerate(entry["scales"])
    ]
