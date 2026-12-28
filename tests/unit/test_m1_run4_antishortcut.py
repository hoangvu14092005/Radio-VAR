"""Unit tests for Teacher M1 Run 4 (2-Phase Anti-Shortcut) modules."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from radio_var.common import read_json
from radio_var.m1.eot import apply_image_attack, apply_post_vae_aug_m11, get_warmup_cosine_lr
from radio_var.m1.gated_lora import ScaleGatedLoRALinear, inject_lora, load_lora_ckpt, save_lora_ckpt, set_lora_enabled
from radio_var.m1.losses import (
    bit_logits_to_pm1_maps,
    compute_hinge_from_pm1_maps,
    compute_latent_dc_anchor,
    compute_per_scale_active_kl,
    compute_rgb_chroma_contrast_guard,
)
from radio_var.m1.pipeline import resolve_phase_cfg
from radio_var.protocol import build_scale_offsets, compute_phi_from_pm1_maps, get_core_7_pairs, make_keyed_spec

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_keyed_spec_determinism_and_phase_parity() -> None:
    spec_p1 = make_keyed_spec(get_core_7_pairs("phase1_from_base"), key_seed=20261220)
    spec_p2 = make_keyed_spec(get_core_7_pairs("phase2_refine"), key_seed=20261220)
    spec_b = make_keyed_spec(get_core_7_pairs("phase1_from_base"), key_seed=99991220)

    assert list(spec_p1.keys()) == list(spec_p2.keys())
    assert spec_p1["s6->s6_identity"]["w_loss"] == 0.90
    assert spec_p2["s6->s6_identity"]["w_loss"] == 0.75

    for pk in spec_p1:
        perm = spec_p1[pk]["perm"]
        signs = spec_p1[pk]["signs"]
        assert np.all(perm != np.arange(32))
        assert int((signs > 0).sum()) == 16 and int((signs < 0).sum()) == 16
        assert np.array_equal(perm, spec_p2[pk]["perm"])
        assert np.array_equal(signs, spec_p2[pk]["signs"])
    assert not np.array_equal(spec_p1["s6->s6_identity"]["signs"], spec_b["s6->s6_identity"]["signs"])


def test_scale_gated_lora_bf16_linear_with_bias_and_zero_prefix(tmp_path: Path) -> None:
    torch.manual_seed(7)
    base = nn.Linear(32, 96, bias=False)
    qkv_bias = torch.randn(96, dtype=torch.float32)

    gated = ScaleGatedLoRALinear(base, r=8, alpha=16.0, gate_prefix_tokens=121, total_tokens=200, max_gated_hw=64)
    with torch.no_grad():
        gated.lora_B.normal_(0.0, 0.05)
    gated.eval()

    x_fp32 = torch.randn(1, 200, 32, dtype=torch.float32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        ref_out = F.linear(x_fp32, base.weight, qkv_bias)
        wm_out = gated.linear_with_bias(x_fp32, qkv_bias)
        coarse_step = gated.linear_with_bias(x_fp32[:, :64, :], qkv_bias)
        coarse_ref = F.linear(x_fp32[:, :64, :], base.weight, qkv_bias)

    assert wm_out.dtype == torch.bfloat16
    assert float((wm_out[:, :121, :] - ref_out[:, :121, :]).abs().max().item()) == 0.0
    assert float((wm_out[:, 121:, :] - ref_out[:, 121:, :]).abs().max().item()) > 1e-2
    assert float((coarse_step - coarse_ref).abs().max().item()) == 0.0

    # Dummy model injection + checkpoint save/load round-trip
    class _ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mat_qkv = nn.Linear(16, 48, bias=False)
            self.proj = nn.Linear(16, 16)
            self.text_proj_for_ca = nn.Linear(16, 16)
            self.head = nn.Linear(16, 32)

    toy = _ToyBlock()
    adapters = inject_lora(toy, r=4, alpha=8.0, expected_count=2)
    assert set(adapters.keys()) == {"mat_qkv", "proj"}
    for m in adapters.values():
        m.lora_B.data.fill_(0.25)
    ckpt_p = tmp_path / "lora.pt"
    save_lora_ckpt(adapters, ckpt_p, meta={"step": 20})
    set_lora_enabled(adapters, False)
    assert all(m.scaling == 0.0 for m in adapters.values())
    set_lora_enabled(adapters, True)
    for m in adapters.values():
        m.lora_B.data.zero_()
    meta = load_lora_ckpt(adapters, ckpt_p)
    assert meta["step"] == 20
    assert all(torch.allclose(m.lora_B, torch.full_like(m.lora_B, 0.25)) for m in adapters.values())


def test_zero_mean_cov_dc_invariance_and_rgb_guard_flat_safety() -> None:
    spec = make_keyed_spec(get_core_7_pairs("phase1_from_base"), key_seed=20261220)
    offsets, total_tokens = build_scale_offsets()
    needed = sorted({int(c["sc"]) for c in spec.values()} | {int(c["sf"]) for c in spec.values()})

    torch.manual_seed(11)
    logits = torch.randn(1, total_tokens, 32)
    pm_base = bit_logits_to_pm1_maps(logits, needed, temp=0.5, scale_offsets=offsets)
    pm_dc = {s: pm_base[s] + 0.40 for s in needed}

    phi_a = compute_phi_from_pm1_maps(pm_base, spec, spatial_demean=True)
    phi_b = compute_phi_from_pm1_maps(pm_dc, spec, spatial_demean=True)
    max_leak = max(float((phi_a[k] - phi_b[k]).abs().max().item()) for k in spec)
    assert max_leak < 1e-6

    dc_pen = float(compute_latent_dc_anchor(pm_dc, pm_base, needed).item())
    assert abs(dc_pen - 0.16) < 1e-5

    loss_h, _ = compute_hinge_from_pm1_maps(pm_base, spec, margin=0.15, spatial_demean=True)
    assert float(loss_h.item()) > 0.0

    # Step-0 exact 0.0 match & flat-region gradient safety (`eps=1e-5` inside sqrt)
    flat_base = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
    flat_wm = flat_base.clone().requires_grad_(True)
    l_zero, parts = compute_rgb_chroma_contrast_guard(flat_wm, flat_base)
    assert float(l_zero.item()) == 0.0 and parts["rgb_tot"] == 0.0
    l_zero.backward()
    assert flat_wm.grad is not None and torch.isfinite(flat_wm.grad).all()

    # Per-scale active KL
    kl_sc, kl_raw, per_s = compute_per_scale_active_kl(logits + 0.2, logits, {"5": 0.85, "6": 0.85}, first_active_scale=5)
    assert float(kl_sc.item()) > 0.0 and kl_raw > 0.0 and 6 in per_s and 8 in per_s


def test_eot_and_run4_config_phases() -> None:
    base_cfg = read_json(REPO_ROOT / "configs/m1_run4_twophase.json")
    p1 = resolve_phase_cfg(base_cfg, "phase1_from_base")
    p2 = resolve_phase_cfg(base_cfg, "phase2_refine")

    assert p1["max_steps"] == 56 and p1["rgb_w_contrast"] == 0.0 and p1["rgb_w_lum_lowfreq"] == 0.0 and p1["lambda_dc_pre"] == 0.15
    assert p1["active_scale_kl_weights"]["6"] == 0.85
    assert p2["max_steps"] == 24 and p2["rgb_w_contrast"] == 1.4 and p2["rgb_w_lum_lowfreq"] == 0.25 and p2["lambda_dc_pre"] == 0.25
    assert p2["active_scale_kl_weights"]["6"] == 1.15

    x = torch.rand(1, 3, 64, 64, dtype=torch.bfloat16) * 2.0 - 1.0
    for mode in ("clean", "resize_512", "blur07_noise015"):
        y = apply_post_vae_aug_m11(x, mode, rng_seed=123, cfg={"aug_resize_range": [32, 48]})
        assert y.shape == x.shape and y.dtype == x.dtype
        assert float(y.min().item()) >= -1.0 and float(y.max().item()) <= 1.0

    assert abs(get_warmup_cosine_lr(1, 56, 4e-5, 2e-5, warmup_steps=5) - 8e-6) < 1e-12
    assert abs(get_warmup_cosine_lr(5, 56, 4e-5, 2e-5, warmup_steps=5) - 4e-5) < 1e-12
    assert abs(get_warmup_cosine_lr(56, 56, 4e-5, 2e-5, warmup_steps=5) - 2e-5) < 1e-12

    from PIL import Image

    im = Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))
    for atk in ("none", "crop_07", "rotate_15"):
        out_im = apply_image_attack(im, atk)
        assert out_im.size == (64, 64)
