"""Adapter for the pinned official Infinity-2B runtime."""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image
import torch
from torch import nn

from kmbc.reader.soft_reader import bit_probability
from kmbc.utils.checkpoint import checkpoints, pinned_checkout
from kmbc.utils.device import Blocked
from .infinity_codec import as_codec_bits, prediction_to_codec, vae_schedule
from .infinity_sampler import capture


def ensure_gpu(cfg, root: Path) -> Path:
    if not torch.cuda.is_available():
        raise Blocked("CUDA runtime unavailable; Infinity upstream loads the text encoder and Transformer on CUDA")
    if not torch.cuda.is_bf16_supported():
        raise Blocked("Selected Infinity upstream inference path requires CUDA bfloat16 support")
    manifest = json.loads((root / "manifests/upstream_revisions.json").read_text())
    path = root / "third_party/Infinity"
    pinned_checkout(path, manifest["Infinity"]["commit"])
    pinned = json.loads((root / "manifests/checkpoints.json").read_text())
    if [cfg.model, cfg.tokenizer, cfg.text_encoder] != [
        pinned["files"][0]["path"], pinned["files"][1]["path"], pinned["text_encoder"]["path"],
    ]:
        raise Blocked("Checkpoint overrides must be separately verified and added as a pinned profile")
    if cfg.vae_bits != 32 or cfg.patchify:
        raise Blocked("The selected 2B-reg checkpoint profile pairs with the 32-bit unpatchified VAE")
    checkpoints(root)
    return path


def arguments(cfg, root: Path) -> list[str]:
    return [
        "--model_path", str(root / cfg.model), "--vae_path", str(root / cfg.tokenizer),
        "--text_encoder_ckpt", str(root / cfg.text_encoder), "--pn", cfg.pn,
        "--h_div_w_template", str(cfg.pn_ratio), "--vae_type", str(cfg.vae_bits),
        "--apply_spatial_patchify", str(int(cfg.patchify)), "--model_type", "infinity_2b",
        "--add_lvl_embeding_only_first_block", "1", "--use_bit_label", "1",
        "--cfg", str(cfg.cfg), "--tau", str(cfg.temperature), "--cfg_insertion_layer", "0",
    ]


def official_inference(cfg, root: Path, output: Path, prompt: str) -> dict:
    source = ensure_gpu(cfg, root)
    if (cfg.top_k, cfg.top_p) != (900, 0.97):
        raise ValueError("Official CLI has fixed sampler arguments. Use generate for configured sampling.")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / "official.png"
    target.unlink(missing_ok=True)
    env = {**os.environ, "PYTHONPATH": str(source)}
    command = [sys.executable, "-m", "tools.run_infinity", *arguments(cfg, root),
               "--save_file", str(target), "--prompt", prompt, "--seed", str(cfg.seed)]
    with (output / "official.log").open("wb") as log:
        result = subprocess.run(command, env=env, cwd=source, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode or not target.is_file():
        raise Blocked(f"Official Infinity inference exited {result.returncode}; inspect {output / 'official.log'}")
    with Image.open(target) as image:
        image.verify()
    return {"image": target.name, "command": command, "exit_code": result.returncode}


class InfinityRuntime:
    def __init__(self, cfg, root: Path, *, full_model: Path | None = None):
        source = ensure_gpu(cfg, root)
        for package in ("infinity", "tools"):
            current = sys.modules.get(package)
            if current is not None:
                spec = getattr(current, "__spec__", None)
                origin = getattr(spec, "submodule_search_locations", ()) or ()
                if not all(Path(p).resolve().is_relative_to(source.resolve()) for p in origin):
                    raise Blocked(f"Another {package} implementation is already imported")
        sys.path.insert(0, str(source))
        try:
            entry = importlib.import_module("tools.run_infinity")
            self.sampler = importlib.import_module("infinity.models.infinity")
            if not all(Path(x.__file__).resolve().is_relative_to(source.resolve()) for x in (entry, self.sampler)):
                raise Blocked("Upstream module path mismatch")
            from infinity.models.bitwise_self_correction import BitwiseSelfCorrection
        except (ImportError, OSError) as exc:
            raise Blocked(f"Pinned Infinity dependencies cannot load: {exc}") from exc
        finally:
            sys.path.remove(str(source))
        parser = argparse.ArgumentParser()
        entry.add_common_arguments(parser)
        args = parser.parse_args(arguments(cfg, root))
        if full_model is not None:
            args.model_path = str(full_model)
        try:
            schedule = entry.dynamic_resolution_h_w[cfg.pn_ratio][cfg.pn]
        except KeyError as exc:
            raise ValueError("Resolution or aspect ratio is absent from the upstream schedule") from exc
        self.schedule = [(1, h, w) for _, h, w in schedule["scales"]]
        self.codec_schedule = vae_schedule(self.schedule, cfg.patchify)
        self.height, self.width = schedule["pixel"]
        self.entry, self.cfg = entry, cfg
        self.codec_id = f"infinity-2b-reg/d32reg/e7108923/{cfg.pn}/{cfg.pn_ratio}/patchify={cfg.patchify}"
        self.text_tokenizer, self.text_encoder = entry.load_tokenizer(args.text_encoder_ckpt)
        self.vae = entry.load_visual_tokenizer(args).eval().requires_grad_(False)
        self.model = entry.load_transformer(self.vae, args).eval().requires_grad_(False)
        self.model.cond_drop_rate = 0.0
        self.bsc_cls = BitwiseSelfCorrection
        self.device = next(self.model.parameters()).device
        if self.vae.codebook_dim != cfg.vae_bits:
            raise ValueError("Configured bit width disagrees with loaded VAE")

    def modules(self) -> dict:
        return {name: [layer.in_features, layer.out_features] for name, layer in self.model.named_modules()
                if isinstance(layer, nn.Linear)}

    @torch.no_grad()
    def text(self, prompt):
        return self.entry.encode_prompt(self.text_tokenizer, self.text_encoder, prompt, False)

    @torch.no_grad()
    def pixels(self, image):
        return self.entry.transform(image.convert("RGB"), self.height, self.width).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def encode(self, image):
        encoded = self.vae.encode(self.pixels(image), scale_schedule=self.codec_schedule)
        return [as_codec_bits(x) for x in encoded[3]]

    @torch.no_grad()
    def generate(self, prompt: str, seed: int, *, record: bool = True):
        label = self.text(prompt)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        from contextlib import nullcontext
        context = capture(self.model, self.sampler, self.vae.quantizer.lfq) if record else nullcontext()
        try:
            with context as traces, torch.autocast("cuda", dtype=torch.bfloat16):
                _, _, bgr = self.model.autoregressive_infer_cfg(
                    vae=self.vae, scale_schedule=self.schedule, label_B_or_BLT=label,
                    g_seed=seed, B=1, cfg_list=[self.cfg.cfg] * len(self.schedule),
                    tau_list=[self.cfg.temperature] * len(self.schedule), top_k=self.cfg.top_k,
                    top_p=self.cfg.top_p, cfg_insertion_layer=[0], returns_vemb=1,
                    vae_type=self.cfg.vae_bits, ret_img=True, inference_mode=True, gt_leak=0,
                )
        finally:
            for layer in self.model.unregistered_blocks:
                (layer.sa if hasattr(layer, "sa") else layer.attn).kv_caching(False)
        torch.cuda.synchronize()
        timing = {"seconds": time.perf_counter() - start,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "instrumented": record}
        image = Image.fromarray(bgr[0].flip(-1).cpu().numpy())
        if traces is not None:
            names = ("raw_logits", "guided_temperature_logits", "filtered_logits", "sampler_bits", "codec_bits")
            for name in names:
                if len(getattr(traces, name)) != len(self.schedule):
                    raise ValueError(f"Trace for {name} did not cover every generated scale")
            for i, (_, height, width) in enumerate(self.schedule):
                sampled = traces.sampler_bits[i][..., 0].reshape(1, height * width, -1)
                expected = prediction_to_codec(sampled, height, width, self.cfg.patchify)
                if not torch.equal(as_codec_bits(traces.codec_bits[i]), expected):
                    raise ValueError(f"Sampler-to-codec ordering mismatch at scale {i}")
        return image, traces, timing

    def probabilities(self, trace, field="filtered_logits"):
        return [prediction_to_codec(bit_probability(logits).reshape(1, h * w, -1), h, w, self.cfg.patchify)
                for logits, (_, h, w) in zip(getattr(trace, field), self.schedule, strict=True)]

    def runtime_shapes(self, trace):
        return [{
            "scale_id": i, "height": code.shape[2], "width": code.shape[3], "number_of_tokens": h * w,
            "codec_bit_width": code.shape[-1], "prediction_bit_width": guided.shape[1] // (h * w),
            "logits_shape": list(raw.shape), "filtered_logits_shape": list(guided.shape),
            "sampled_bits_shape": list(sample.shape), "codec_bits_shape": list(code.shape),
            "valid_spatial_edges": int(code.shape[2] * (code.shape[3] - 1) + (code.shape[2] - 1) * code.shape[3]),
            "dtype": str(raw.dtype), "device": str(self.device), "capture_storage_device": str(raw.device),
        } for i, ((_, h, w), raw, guided, sample, code) in enumerate(zip(
            self.schedule, trace.raw_logits, trace.filtered_logits, trace.sampler_bits, trace.codec_bits, strict=True))]
