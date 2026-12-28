"""Continuous EOT perturbations (`resize_512`, `blur07_noise015`), LR schedule, and test attacks."""
from __future__ import annotations

import math
import random
from typing import Any, Mapping

from PIL import Image
import torch
import torch.nn.functional as F


def get_warmup_cosine_lr(
    step_1based: int,
    max_steps: int,
    lr_max: float,
    lr_min: float,
    warmup_steps: int = 5,
) -> float:
    """Linear warmup `1..warmup_steps` to `lr_max`, followed by cosine decay to `lr_min`."""
    if warmup_steps > 0 and step_1based <= warmup_steps:
        return float(lr_max) * (float(step_1based) / float(warmup_steps))
    rem = max(int(max_steps) - int(warmup_steps), 1)
    prog = min(max(float(step_1based - warmup_steps) / float(rem), 0.0), 1.0)
    return float(lr_min) + 0.5 * float(lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def diff_gaussian_blur_f32(img_f32: torch.Tensor, sigma: float = 0.7, ksize: int = 5) -> torch.Tensor:
    coords = torch.arange(ksize, device=img_f32.device, dtype=torch.float32) - (ksize - 1) / 2.0
    g1d = torch.exp(-(coords ** 2) / (2.0 * float(sigma) * float(sigma)))
    g1d = g1d / g1d.sum()
    k2d = torch.outer(g1d, g1d).view(1, 1, ksize, ksize).repeat(3, 1, 1, 1)
    return F.conv2d(img_f32, k2d, padding=ksize // 2, groups=3)


def apply_post_vae_aug_m11(
    img_u8_ste: torch.Tensor,
    aug_mode: str,
    rng_seed: int = 0,
    cfg: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    """Differentiable Post-VAE EOT on `[-1, 1]` images (with `2.0 * std_01` noise scaling)."""
    if aug_mode == "clean":
        return img_u8_ste
    cfg_d = cfg or {}
    x = img_u8_ste.float()
    py_rng = random.Random(int(rng_seed))
    use_cont = bool(cfg_d.get("aug_eot_continuous", True))

    if aug_mode == "resize_512":
        r_lo, r_hi = cfg_d.get("aug_resize_range", [512, 768])
        if use_cont and int(r_hi) > int(r_lo):
            cands = list(range(int(r_lo), int(r_hi) + 1, 16))
            hw = py_rng.choice(cands)
        else:
            hw = int(r_lo)
        lo = F.interpolate(x, size=(hw, hw), mode="bilinear", align_corners=False)
        hi = F.interpolate(lo, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return hi.clamp(-1.0, 1.0).to(img_u8_ste.dtype)

    if aug_mode == "blur07_noise015":
        b_lo, b_hi = cfg_d.get("aug_blur_sigma_range", [0.5, 0.9])
        n_lo, n_hi = cfg_d.get("aug_noise_std_01_range", [0.010, 0.020])
        sigma_now = py_rng.uniform(float(b_lo), float(b_hi)) if use_cont else 0.5 * (float(b_lo) + float(b_hi))
        std_01 = py_rng.uniform(float(n_lo), float(n_hi)) if use_cont else 0.5 * (float(n_lo) + float(n_hi))
        xb = diff_gaussian_blur_f32(x, sigma=sigma_now, ksize=int(cfg_d.get("aug_blur_ksize", 5)))
        std_m11 = 2.0 * std_01
        gen = torch.Generator(device=x.device).manual_seed(int(rng_seed) + 17)
        noise = torch.randn(xb.shape, generator=gen, device=x.device, dtype=torch.float32) * std_m11
        return (xb + noise).clamp(-1.0, 1.0).to(img_u8_ste.dtype)

    raise ValueError(f"Unsupported aug_mode: {aug_mode}")


def apply_image_attack(pil_img: Image.Image, atk_name: str, seed: int = 0) -> Image.Image:
    """Standard evaluation geometric attacks (`none`, `crop_07`, `rotate_15`)."""
    del seed
    img = pil_img.convert("RGB")
    w, h = img.size
    if atk_name in ("none", "clean"):
        return img
    if atk_name.startswith("crop_"):
        frac = float(atk_name.split("_")[1])
        frac = frac / 10.0 if frac > 1.0 else frac
        nw, nh = int(w * frac), int(h * frac)
        left, top = (w - nw) // 2, (h - nh) // 2
        return img.crop((left, top, left + nw, top + nh)).resize((w, h), Image.BICUBIC)
    if atk_name.startswith("rotate_"):
        deg = float(atk_name.split("_")[1])
        return img.rotate(deg, resample=Image.BICUBIC, fillcolor=(0, 0, 0))
    raise ValueError(f"Unsupported attack: {atk_name}")
