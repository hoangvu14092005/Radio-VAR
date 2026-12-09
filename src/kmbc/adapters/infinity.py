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
    if cfg.experiment_tag == "alt-t4-fp16":
        capability = torch.cuda.get_device_capability(0)
        if capability != (7, 5):
            raise Blocked(f"alt-t4-fp16 is restricted to Tesla T4/SM75; observed SM{capability[0]}{capability[1]}")
    elif not torch.cuda.is_bf16_supported():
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
        "--bf16", "0" if cfg.runtime_precision == "fp16" else "1",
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
        flash_shim_previous = None
        if cfg.experiment_tag == "alt-t4-fp16":
            # Transformers probes importlib metadata for flash_attn; load its
            # modules before exposing the temporary Infinity-only shim.
            from transformers import AutoTokenizer, T5EncoderModel, T5TokenizerFast
            from .t4_attention import install_flash_attn_import_shim
            flash_shim_previous = install_flash_attn_import_shim()
        try:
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
        finally:
            if cfg.experiment_tag == "alt-t4-fp16":
                from .t4_attention import restore_flash_attn_import
                restore_flash_attn_import(flash_shim_previous)
        if cfg.experiment_tag == "alt-t4-fp16":
            basic = importlib.import_module("infinity.models.basic")
            from .t4_attention import flash_attn_varlen_kvpacked_func, slow_attn
            basic.flash_attn_varlen_kvpacked_func = flash_attn_varlen_kvpacked_func
            basic.slow_attn = slow_attn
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
        self.autocast_dtype = torch.float16 if cfg.runtime_precision == "fp16" else torch.bfloat16
        if cfg.experiment_tag != "main":
            self.codec_id += f"/{cfg.experiment_tag}"
        if cfg.experiment_tag == "alt-t4-fp16":
            # Defer T5 weights until Infinity is loaded. Keeping T5 on either
            # device while materializing the 2.2B checkpoint can exceed Colab RAM.
            self.text_tokenizer = entry.AutoTokenizer.from_pretrained(
                args.text_encoder_ckpt, revision=None, legacy=True,
            )
            self.text_tokenizer.model_max_length = 512
            self.text_encoder = None
        else:
            self.text_tokenizer, self.text_encoder = entry.load_tokenizer(args.text_encoder_ckpt)
        self.vae = entry.load_visual_tokenizer(args).eval().requires_grad_(False)
        if cfg.experiment_tag == "alt-t4-fp16":
            # Pinned loader maps the 2.2B checkpoint to CUDA by default. Keep the
            # state dict on CPU while copying it into the model, then cast the
            # resulting model blocks to FP16 to fit T4 inference.
            autocast_original = torch.cuda.amp.autocast
            torch_load_original = torch.load
            def fp16_autocast(*call_args, **call_kwargs):
                if call_kwargs.get("dtype") == torch.bfloat16:
                    call_kwargs["dtype"] = torch.float16
                return autocast_original(*call_args, **call_kwargs)
            model_path = Path(args.model_path).resolve()
            def cpu_model_checkpoint(checkpoint, *load_args, **load_kwargs):
                try:
                    is_model_checkpoint = Path(os.fspath(checkpoint)).resolve() == model_path
                except (TypeError, ValueError):
                    is_model_checkpoint = False
                if is_model_checkpoint:
                    load_kwargs["map_location"] = "cpu"
                    load_kwargs["mmap"] = True
                return torch_load_original(checkpoint, *load_args, **load_kwargs)
            torch.cuda.amp.autocast = fp16_autocast
            torch.load = cpu_model_checkpoint
            try:
                self.model = entry.load_transformer(self.vae, args).eval().requires_grad_(False)
            finally:
                torch.cuda.amp.autocast = autocast_original
                torch.load = torch_load_original
            self.model.half()
            for block in self.model.unregistered_blocks:
                block.half()
            # The pinned sampler explicitly feeds FP32 conditioning into this
            # layer (`cond_BD.float()`). Keep its weights FP32 to match.
            self.model.shared_ada_lin.float()
            # get_logits likewise explicitly casts h and cond_BD to FP32
            # before calling head_nm (AdaLNBeforeHead).
            self.model.head_nm.float()
            # get_logits feeds head_nm's result directly to the (FP16) head.
            # Cast at that boundary so both Linear layers receive matching dtypes.
            def cast_head_norm_output(_module, _inputs, output):
                return output.to(dtype=self.model.head.weight.dtype)
            self._head_norm_dtype_hook = self.model.head_nm.register_forward_hook(
                cast_head_norm_output,
            )
            # Infinity.forward disables autocast while preparing FP32 T5 and
            # prefix features. Keep these input projections FP32 so their
            # linear operations match those inputs. Backbone blocks stay FP16.
            self.model.text_norm.float()
            self.model.text_proj_for_sos.float()
            self.model.text_proj_for_ca.float()
            self.model.word_embed.float()
            torch.cuda.empty_cache()
            # Load the FP16 text encoder only after checkpoint deserialization
            # has finished; keep it on CPU so generation fits the T4 VRAM.
            self.text_encoder = entry.T5EncoderModel.from_pretrained(
                args.text_encoder_ckpt, torch_dtype=torch.float16,
            ).eval().requires_grad_(False)
        else:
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
        cache = getattr(self, "_text_cache", None)
        if cache is None:
            cache = {}
            self._text_cache = cache
        if prompt in cache:
            return cache[prompt]
        if self.cfg.experiment_tag == "alt-t4-fp16":
            tokens = self.text_tokenizer(
                text=[prompt], max_length=512, padding="max_length", truncation=True,
                return_tensors="pt",
            )
            input_ids = tokens.input_ids
            mask = tokens.attention_mask
            text_features = self.text_encoder(
                input_ids=input_ids, attention_mask=mask,
            )["last_hidden_state"].float()
            lens = mask.sum(dim=-1).tolist()
            cu_seqlens_k = torch.nn.functional.pad(
                mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0),
            )
            compact = torch.cat(
                [feat[:length] for length, feat in zip(lens, text_features.unbind(0), strict=True)],
                dim=0,
            ).to(self.device)
            result = (compact, lens, cu_seqlens_k.to(self.device), max(lens))
        else:
            result = self.entry.encode_prompt(self.text_tokenizer, self.text_encoder, prompt, False)
        if len(cache) >= 64:
            cache.clear()
        cache[prompt] = result
        return result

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
            with context as traces, torch.autocast("cuda", dtype=self.autocast_dtype):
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
        shapes = [{
            "scale_id": i, "height": code.shape[2], "width": code.shape[3], "number_of_tokens": h * w,
            "codec_bit_width": code.shape[-1], "prediction_bit_width": guided.shape[1] // (h * w),
            "logits_shape": list(raw.shape), "filtered_logits_shape": list(guided.shape),
            "sampled_bits_shape": list(sample.shape), "codec_bits_shape": list(code.shape),
            "valid_spatial_edges": int(code.shape[2] * (code.shape[3] - 1) + (code.shape[2] - 1) * code.shape[3]),
            "dtype": str(raw.dtype), "device": str(self.device), "capture_storage_device": str(raw.device),
        } for i, ((_, h, w), raw, guided, sample, code) in enumerate(zip(
            self.schedule, trace.raw_logits, trace.filtered_logits, trace.sampler_bits, trace.codec_bits, strict=True))]
        if self.cfg.experiment_tag != "main":
            for item in shapes:
                item["experiment_tag"] = self.cfg.experiment_tag
                item["runtime_precision"] = self.cfg.runtime_precision
                item["attention_backend"] = self.cfg.attention_backend
        return shapes
