"""Resumable P2 frozen Infinity generation. Numerical work requires CUDA."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.io import ImageReadMode, decode_jpeg, encode_jpeg


COMPONENTS = {"F1_s2": ("F1", 2), "F2_s2": ("F2", 2),
              "F1_s12": ("F1", 12), "F2_s12": ("F2", 12)}
TRANSFORMS = ("clean", "jpeg", "resize", "crop", "blur", "noise")
SAMPLE_FUNCTION = "sample_with_top_k_top_p_also_inplace_modifying_logits_"
SUBJECTS = (
    "a ceramic teapot beside a plate of figs", "a bicycle near a stone wall",
    "a small boat moored at a wooden dock", "a bridge across a narrow river",
    "a fox seated near a fallen log", "a market stall selling colorful fruit",
    "a reading nook with a wool blanket", "a mountain cabin beside birch trees",
    "an antique camera on a wooden table", "a quiet street lined with bakeries",
    "a cactus in a blue pot", "a field of sunflowers beyond a wooden fence",
    "a glass vase holding white flowers", "a train waiting beside a brick platform",
    "a heron standing in shallow water", "a lighthouse on a rocky coast",
    "a bowl of noodles garnished with herbs", "a pair of boots beside a raincoat",
    "an observatory on a low hill", "a sculpture in an open courtyard",
    "a record player next to a stack of albums", "a camper van parked near trees",
    "a basket of wool yarn on a stool", "a sailing ship visible through an archway",
)
STYLES = (
    "soft morning light", "warm evening light", "overcast daylight",
    "a cool color palette", "a warm color palette", "subtle film grain",
    "a shallow depth of field", "a crisp documentary style",
    "a balanced composition", "gentle shadows", "muted colors", "vivid natural colors",
)


class DeadlineReached(Exception):
    pass


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda handle: handle.write(
        (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
    ))


def write_tensor(path, value):
    atomic_write(path, lambda handle: torch.save(value, handle))


def read_tensor(path):
    return torch.load(path, map_location="cuda", weights_only=True)


def pin_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Saved {path.name} differs from the current protocol; use its original revision")
    else:
        write_json(path, value)


def build_ledger(config):
    pairs = [(subject, style) for subject in SUBJECTS for style in STYLES]
    random.Random(config["seed"]).shuffle(pairs)
    ledger = []
    for role in ("norm", "cal", "eval"):
        for index in range(config["counts"][role]):
            subject, style = pairs[len(ledger)]
            ledger.append({"id": f"{role}-{index:03}", "role": role,
                           "prompt": f"A photograph of {subject}, with {style}.",
                           "seed": config["seed"] + len(ledger) + 1})
    return ledger


@contextmanager
def cuda_text_cache(runtime):
    """Pinned text model, with CUDA forwards and CPU weights between prompt batches."""
    cache = {}

    @torch.no_grad()
    def text(prompt):
        if prompt in cache:
            return cache[prompt]
        cache.clear()
        runtime.text_encoder.to(runtime.device)
        try:
            tokens = runtime.text_tokenizer(text=[prompt], max_length=512,
                                            padding="max_length", truncation=True, return_tensors="pt")
            mask = tokens.attention_mask.to(runtime.device)
            hidden = runtime.text_encoder(input_ids=tokens.input_ids.to(runtime.device),
                                          attention_mask=mask)["last_hidden_state"].float()
            lengths = mask.sum(-1, dtype=torch.int32)
            lens = lengths.tolist()
            offsets = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
            compact = torch.cat([row[:n] for row, n in zip(hidden, lens, strict=True)])
            cache[prompt] = (compact, lens, offsets, max(lens))
        finally:
            runtime.text_encoder.cpu()
            torch.cuda.empty_cache()
        return cache[prompt]

    with patch.object(runtime, "text", text):
        yield


def attack_pixels(rgb, transform, params, seed):
    if transform == "clean":
        return rgb
    if transform == "jpeg":
        encoded = encode_jpeg(rgb, quality=params["quality"])
        decoded = decode_jpeg(encoded.cpu(), mode=ImageReadMode.RGB, device=rgb.device)
        if not decoded.is_cuda or decoded.shape != rgb.shape:
            raise RuntimeError("CUDA nvJPEG roundtrip changed the device or image dimensions")
        return decoded
    pixels = rgb.unsqueeze(0).float()
    height, width = rgb.shape[-2:]
    if transform in ("resize", "crop"):
        if transform == "resize":
            fraction = params["fraction"]
            pixels = F.interpolate(pixels, size=(int(height * fraction), int(width * fraction)),
                                   mode="bicubic", align_corners=False, antialias=True)
        else:
            y = int(height * params["margin_fraction_each_side"])
            x = int(width * params["margin_fraction_each_side"])
            pixels = pixels[..., y:height-y, x:width-x]
        pixels = F.interpolate(pixels, size=(height, width), mode="bicubic",
                               align_corners=False, antialias=True)
    elif transform == "blur":
        radius = params["kernel"] // 2
        grid = torch.arange(-radius, radius + 1, dtype=pixels.dtype, device=rgb.device)
        kernel = (-0.5 * (grid / params["sigma"]).square()).exp()
        kernel = kernel / kernel.sum()
        weight = (kernel[:, None] * kernel[None, :]).expand(3, 1, -1, -1).contiguous()
        pixels = F.conv2d(F.pad(pixels, (radius,) * 4, mode=params["padding"]), weight, groups=3)
    elif transform == "noise":
        rng = torch.Generator(device=rgb.device).manual_seed(seed)
        pixels = pixels + params["sigma_8bit"] * torch.randn(
            pixels.shape, dtype=pixels.dtype, device=rgb.device, generator=rng)
    else:
        raise ValueError(f"Unknown transform: {transform}")
    return pixels.squeeze(0).round().clamp_(0, 255).to(torch.uint8)


def sampler_guidance(value, shape, components, norms, key, strength, feature_score):
    if not value.is_cuda or not torch.isfinite(value).all():
        raise ValueError("Guidance requires finite CUDA logits")
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        grid = value.detach().float().reshape(1, *shape, 32, 2).requires_grad_()
        objectives = [feature_score(grid, COMPONENTS[name][0], key, norms[name][1], norms[name][0])
                      for name in components]
        gradient, = torch.autograd.grad(torch.stack(objectives).mean(), grid)
        odds_gradient = (gradient[..., 1] - gradient[..., 0]) * 0.5
        if not torch.isfinite(odds_gradient).all():
            raise ValueError("Nonfinite sampler gradient")
        bound = odds_gradient.abs().max()
        delta = strength * odds_gradient / bound.clamp_min(1e-12)
        delta = torch.where(bound > 1e-12, delta, 0.0)
        shifted = grid.detach() + torch.stack((-delta * 0.5, delta * 0.5), dim=-1)
    value.copy_(shifted.reshape_as(value).to(value.dtype))


@contextmanager
def capture_codes_and_guide(runtime, components, norms, key, strength, feature_score):
    sampler = getattr(runtime.sampler, SAMPLE_FUNCTION)
    lfq = runtime.vae.quantizer.lfq
    original_codes = lfq.indices_to_codes
    sampled = {}
    scale = 0
    codec_scale = 0
    by_scale = {s: [name for name in components if COMPONENTS[name][1] == s] for s in (2, 12)}

    def sample(value, *args, **kwargs):
        nonlocal scale
        if by_scale.get(scale):
            _, height, width = runtime.schedule[scale]
            sampler_guidance(value, (height, width), by_scale[scale], norms, key, strength, feature_score)
        scale += 1
        return sampler(value, *args, **kwargs)

    def codes(value, label_type="int_label", *args, **kwargs):
        nonlocal codec_scale
        if label_type == "bit_label":
            if codec_scale in (2, 12):
                sampled[codec_scale] = value.detach().clone()
            codec_scale += 1
        return original_codes(value, label_type, *args, **kwargs)

    with patch.object(runtime.sampler, SAMPLE_FUNCTION, sample), patch.object(lfq, "indices_to_codes", codes):
        yield sampled
        if scale != len(runtime.schedule) or set(sampled) != {2, 12}:
            raise ValueError("Unexpected Infinity sampler or decoder schedule")


def extract(runtime, image, seed, config, sampled, as_codec_bits, feature_bank, cutoff):
    # Infinity already quantizes to RGB uint8. Array conversion only transfers those bytes.
    rgb = torch.from_numpy(np.array(image)).to(runtime.device).permute(2, 0, 1).contiguous()
    if tuple(rgb.shape) != (3, runtime.height, runtime.width) or rgb.dtype != torch.uint8:
        raise ValueError("Expected quantized RGB at the pinned codec resolution")
    vectors = {name: [] for name in COMPONENTS}
    agreements = {}
    for transform in TRANSFORMS:
        cutoff()
        pixels = attack_pixels(rgb, transform, config["transform_parameters"].get(transform, {}), seed)
        # Exact-size input follows the pinned Infinity uint8 -> [-1, 1] normalization on GPU.
        vae_input = pixels.unsqueeze(0).float().div_(255.0).mul_(2.0).sub_(1.0)
        with torch.no_grad():
            encoded = runtime.vae.encode(vae_input, scale_schedule=runtime.codec_schedule)[3]
            for scale in (2, 12):
                bits = as_codec_bits(encoded[scale])
                if not bits.is_cuda or bits.shape[-1] != 32:
                    raise ValueError("P2 requires 32 CUDA codec channels")
                if transform == "clean" and sampled is not None:
                    original = as_codec_bits(sampled[scale])
                    if original.shape != bits.shape:
                        raise ValueError("Generated and re-encoded codec shapes differ")
                    agreements[f"agreement_s{scale}"] = (original == bits).float().mean((0, 1, 2))
                features = feature_bank.extract([bits])[0].values[0]
                if features.shape != (64,) or not torch.isfinite(features).all():
                    raise ValueError("Expected finite F1 and F2 feature blocks of width 32")
                vectors[f"F1_s{scale}"].append(features[:32])
                vectors[f"F2_s{scale}"].append(features[32:])
    return {**{name: torch.stack(rows).cpu() for name, rows in vectors.items()},
            **{name: values.cpu() for name, values in agreements.items()}}


def worker(args, config, ledger, keys, state, report, cutoff):
    sys.path.insert(0, str(args.root / "src"))
    from kmbc.adapters.infinity import InfinityRuntime
    from kmbc.adapters.infinity_codec import as_codec_bits
    from kmbc.config import load_config
    from kmbc.evaluation.embedding_sanity import feature_score
    from kmbc.features.feature_bank import FeatureBank

    configs = config["configs"]
    enabled = config.get("enabled_configs", list(configs))
    if (not enabled or len(set(enabled)) != len(enabled) or set(enabled) - set(configs)
            or any(not configs[name] or set(configs[name]) - set(COMPONENTS) for name in enabled)):
        raise ValueError("Invalid P2 configuration IDs or feature components")

    def path(row, variant):
        return args.out / "features" / row["id"] / f"{variant}.pt"

    def variants(row):
        return ["clean", *enabled] if row["role"] == "eval" else ["clean"]

    expected = [(row, v) for row in ledger for v in variants(row)]
    state["total_variants"] = len(expected)
    state["completed_variants"] = sum(path(row, v).exists() for row, v in expected)
    report()
    if state["completed_variants"] == len(expected):
        return
    cutoff()
    profile = load_config(args.root / "configs/alt_t4_fp16.yaml")
    if any(getattr(profile, name) != value for name, value in config["sampling"].items()):
        raise ValueError("P2 sampling profile differs from pinned Infinity profile")

    # Probe both nvJPEG operations before the more expensive model load.
    attack_pixels(torch.zeros((3, 32, 32), device="cuda", dtype=torch.uint8), "jpeg",
                  config["transform_parameters"]["jpeg"], 0)
    runtime = InfinityRuntime(profile, args.root)
    if (runtime.device.type != "cuda" or runtime.vae.args.encoder_dtype != "fp32"
            or profile.patchify or len(runtime.schedule) != 13
            or any(p.requires_grad for model in (runtime.model, runtime.vae, runtime.text_encoder)
                   for p in model.parameters())):
        raise ValueError("Expected frozen CUDA Infinity and FP32 13-scale VAE")
    state["codec_id"] = runtime.codec_id
    report()
    banks = FeatureBank(("F1", "F2"), cyclic=True, centered=False)
    norms = {}

    def build_guidance_norms():
        clean = [read_tensor(path(row, "clean")) for row in ledger if row["role"] == "norm"]
        for name in COMPONENTS:
            data = torch.stack([record[name][0] for record in clean]).double()
            median = torch.quantile(data, 0.5, dim=0)
            std = data.std(dim=0, correction=1)
            if not torch.isfinite(std).all() or (std < config["min_std"]).any():
                raise ValueError(f"Degenerate clean guidance normalization: {name}")
            norms[name] = (median.float(), std.float())

    with cuda_text_cache(runtime):
        for row, variant in expected:
            if path(row, variant).exists():
                continue
            cutoff()
            is_clean = variant == "clean"
            if not is_clean and not norms:
                build_guidance_norms()
            components = [] if is_clean else configs[variant]
            with capture_codes_and_guide(runtime, components, norms, keys[0], config["strength"],
                                         feature_score) as sampled:
                image, _, timing = runtime.generate(row["prompt"], row["seed"], record=False)
            features = extract(runtime, image, row["seed"], config, sampled if row["role"] == "norm" else None,
                               as_codec_bits, banks, cutoff)
            write_tensor(path(row, variant), features)
            state["completed_variants"] += 1
            state["last_completed"] = {"id": row["id"], "variant": variant,
                                       "generation_seconds": timing["seconds"]}
            report()
            print("P2_FEATURE", state["completed_variants"], "/", len(expected), row["id"], variant, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True, help="Absolute Unix timestamp in seconds")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    config_path = args.config or args.root / "configs/p2_word.json"
    config = json.loads(config_path.read_text())
    ledger = build_ledger(config)
    identity = {
        "protocol_id": config["protocol_id"],
        "config_sha256": sha256(config_path),
        "worker_sha256": sha256(Path(__file__)),
        "runtime_profile_sha256": sha256(args.root / "configs/alt_t4_fp16.yaml"),
        "upstream_sha256": sha256(args.root / "manifests/upstream_revisions.json"),
        "checkpoints_sha256": sha256(args.root / "manifests/checkpoints.json"),
        "runtime_module_sha256": {
            name: sha256(args.root / "src/kmbc" / name)
            for name in ("adapters/infinity.py", "adapters/infinity_codec.py", "adapters/t4_attention.py",
                         "evaluation/embedding_sanity.py", "features/feature_bank.py", "features/base.py",
                         "features/spatial.py", "features/intra.py")
        },
    }

    # The authorized run has one Colab runtime. Lock its local competing processes
    # independently of the persistence filesystem's POSIX lock support.
    lock_id = hashlib.sha256(os.fsencode(args.out)).hexdigest()
    with (Path(tempfile.gettempdir()) / f"radio-var-p2-{lock_id}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pin_json(args.out / "identity.json", identity)
        pin_json(args.out / "ledger.json", ledger)
        status_path = args.out / "execution.json"
        state = json.loads(status_path.read_text()) if status_path.exists() else {}
        state.pop("error", None)
        state.update(status="RUNNING", start_epoch=time.time(), deadline_epoch=args.deadline,
                     source_revision=subprocess.check_output(
                         ["git", "-C", str(args.root), "rev-parse", "HEAD"], text=True).strip(),
                     M1_training="NOT_EXECUTED", M2_training="NOT_EXECUTED",
                     optimizer_steps=0, training_authorized=False, compute_device="cuda")

        def cutoff():
            if time.time() >= args.deadline:
                raise DeadlineReached

        def report():
            state["updated_epoch"] = time.time()
            write_json(status_path, state)

        report()
        try:
            cutoff()
            if (config["training_allowed"] is not False or config["compute_device"] != "cuda"
                    or config["strength"] != 0.25 or config["wrong_keys"] != 5
                    or tuple(config["transforms"]) != TRANSFORMS
                    or config["counts"] != {"norm": 32, "cal": 100, "eval": 100}):
                raise ValueError("P2 requires the locked Word execution profile")
            if (not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (7, 5)
                    or str(torch.__version__) != "2.11.0+cu130"):
                raise RuntimeError("P2 requires the locked Colab T4 CUDA runtime (torch 2.11.0+cu130)")
            state["gpu"] = torch.cuda.get_device_name()
            state["torch"] = str(torch.__version__)
            state["cuda"] = torch.version.cuda
            keys_path = args.out / "keys.private.pt"
            if keys_path.exists():
                keys = read_tensor(keys_path)
            else:
                if any((args.out / "features").glob("*/*.pt")):
                    raise ValueError("Persisted feature files exist without their original keys")
                key_rng = torch.Generator(device="cuda").manual_seed(int.from_bytes(os.urandom(8), "big"))
                keys = torch.randint(0, 2, (6, 32), device="cuda", generator=key_rng).float().mul_(2).sub_(1)
                write_tensor(keys_path, keys.cpu())
            if keys.shape != (6, 32) or not ((keys == -1) | (keys == 1)).all():
                raise ValueError("Malformed private key state")
            worker(args, config, ledger, keys, state, report, cutoff)
            state["status"] = "COMPLETE"
            return 0
        except DeadlineReached:
            state["status"] = "CHECKPOINT_DEADLINE"
            return 75
        except Exception as error:
            state.update(status="FAILED", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            report()
            print("P2_FINAL", state["status"], state.get("completed_variants", 0), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
