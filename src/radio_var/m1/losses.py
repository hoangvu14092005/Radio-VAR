"""Anti-Shortcut M1 Losses: Zero-Mean Spatial Cov, Per-Scale Active KL, Chroma/Contrast Guard, BSQ Bridge."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from radio_var.m1.eot import apply_post_vae_aug_m11
from radio_var.protocol import (
    INFINITY_1M_SCALE_SCHEDULE,
    build_scale_offsets,
    compute_phi_from_pm1_maps,
)


def extract_bit_logits(logits_blv: torch.Tensor) -> torch.Tensor:
    if logits_blv.shape[-1] == 64:
        l2 = logits_blv.view(logits_blv.shape[0], -1, 32, 2)
        return l2[..., 1] - l2[..., 0]
    return logits_blv.view(logits_blv.shape[0], -1, 32)


def bit_logits_to_pm1_maps(
    bit_logits: torch.Tensor,
    needed_scales: Sequence[int],
    temp: float = 0.5,
    scale_offsets: Sequence[tuple[int, int, int, int]] | None = None,
) -> dict[int, torch.Tensor]:
    offsets = list(scale_offsets) if scale_offsets is not None else build_scale_offsets()[0]
    pm1_maps: dict[int, torch.Tensor] = {}
    denom = max(2.0 * float(temp), 1e-6)
    for s in needed_scales:
        st, ed, h, w = offsets[int(s)]
        soft_pm1 = torch.tanh(bit_logits[:, st:ed, :].float() / denom)
        pm1_maps[int(s)] = soft_pm1.reshape(1, h, w, 32).permute(0, 3, 1, 2).contiguous()
    return pm1_maps


def compute_hinge_from_pm1_maps(
    pm1_maps: Mapping[int, torch.Tensor],
    spec: Mapping[str, Mapping[str, Any]],
    margin: float = 0.145,
    detach_parent: bool = True,
    spatial_demean: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    phi_dict = compute_phi_from_pm1_maps(
        pm1_maps, spec, detach_parent=detach_parent, spatial_demean=bool(spatial_demean)
    )
    first_val = next(iter(phi_dict.values()))
    total_loss = torch.zeros((), device=first_val.device, dtype=torch.float32)
    w_sum = 0.0
    for pk, cfg in spec.items():
        signs_t = torch.as_tensor(cfg["signs"], device=phi_dict[pk].device, dtype=torch.float32)
        loss_p = F.relu(float(margin) - phi_dict[pk] * signs_t).mean()
        total_loss = total_loss + float(cfg["w_loss"]) * loss_p
        w_sum += float(cfg["w_loss"])
    return total_loss / max(w_sum, 1e-8), phi_dict


def compute_latent_dc_anchor(
    pm1_wm_maps: Mapping[int, torch.Tensor],
    pm1_base_maps: Mapping[int, torch.Tensor],
    scales: Sequence[int],
) -> torch.Tensor:
    """Anchor per-channel spatial mean of WM soft bits to Base soft bits (`mean_hw(U_wm) == mean_hw(U_base)`)."""
    first_s = int(scales[0])
    acc = torch.zeros((), device=pm1_wm_maps[first_s].device, dtype=torch.float32)
    for s in scales:
        si = int(s)
        mu_w = pm1_wm_maps[si].mean(dim=(2, 3))
        mu_b = pm1_base_maps[si].detach().mean(dim=(2, 3))
        acc = acc + F.mse_loss(mu_w, mu_b)
    return acc / float(max(len(scales), 1))


def compute_per_scale_active_kl(
    wm_l: torch.Tensor,
    base_l: torch.Tensor,
    active_weights_map: Mapping[int | str, float],
    first_active_scale: int = 5,
    scale_offsets: Sequence[tuple[int, int, int, int]] | None = None,
) -> tuple[torch.Tensor, float, dict[int, float]]:
    """Weighted per-scale Bernoulli KL across active scales `s5..s12` (preventing `s12` token dilution)."""
    offsets = list(scale_offsets) if scale_offsets is not None else build_scale_offsets()[0]
    p_wm = torch.sigmoid(wm_l).clamp(1e-6, 1.0 - 1e-6)
    p_base = torch.sigmoid(base_l).clamp(1e-6, 1.0 - 1e-6)
    kl_tok = (
        p_wm * (torch.log(p_wm) - torch.log(p_base))
        + (1.0 - p_wm) * (torch.log(1.0 - p_wm) - torch.log(1.0 - p_base))
    ).mean(dim=-1)

    seq_len = wm_l.shape[1]
    act_start = offsets[first_active_scale][0] if first_active_scale < len(offsets) else 0
    kl_raw_act = float(kl_tok[:, act_start:seq_len].mean().detach().item()) if seq_len > act_start else float(kl_tok.mean().detach().item())

    num = torch.zeros((), device=wm_l.device, dtype=torch.float32)
    den = 0.0
    per_s: dict[int, float] = {}
    for s_idx, (st, ed, _, _) in enumerate(offsets):
        if st >= seq_len:
            break
        ed_c = min(ed, seq_len)
        s_mean = kl_tok[:, st:ed_c].mean()
        per_s[s_idx] = float(s_mean.detach().item())
        if s_idx < first_active_scale:
            continue
        w_s = float(active_weights_map.get(s_idx, active_weights_map.get(str(s_idx), 1.0)))
        num = num + w_s * s_mean
        den += w_s
    return num / max(den, 1e-8), kl_raw_act, per_s


def _patch_std_safe(t_f32: torch.Tensor, k: int = 32, eps: float = 1e-5) -> torch.Tensor:
    """Differentiable patch standard deviation with `eps=1e-5` INSIDE `sqrt` (zero NaN on flat regions)."""
    kh = min(int(k), t_f32.shape[-2])
    kw = min(int(k), t_f32.shape[-1])
    m1 = F.avg_pool2d(t_f32, kernel_size=(kh, kw), stride=(kh, kw))
    m2 = F.avg_pool2d(t_f32 * t_f32, kernel_size=(kh, kw), stride=(kh, kw))
    return torch.sqrt((m2 - m1 * m1).clamp_min(0.0) + float(eps))


def compute_rgb_chroma_contrast_guard(
    img_wm_m11: torch.Tensor,
    img_base_m11: torch.Tensor,
    w_chroma: float = 3.0,
    w_contrast: float = 1.4,
    w_lum_lowfreq: float = 0.25,
    w_pix_smoothl1: float = 0.08,
) -> tuple[torch.Tensor, dict[str, float]]:
    """RGB Chroma & Contrast Guard on `[-1, 1]` decoded tensors against `x_base_rec` (`L == 0` at Step 0)."""
    w = img_wm_m11.float()
    b = img_base_m11.detach().float()

    rw, gw, bw = w[:, 0:1], w[:, 1:2], w[:, 2:3]
    rb, gb, bb = b[:, 0:1], b[:, 1:2], b[:, 2:3]

    yw = 0.299 * rw + 0.587 * gw + 0.114 * bw
    yb = 0.299 * rb + 0.587 * gb + 0.114 * bb

    cw = torch.cat([0.5 * (rw + gw) - bw, rw - bw, gw - 0.5 * (rw + bw)], dim=1)
    cb = torch.cat([0.5 * (rb + gb) - bb, rb - bb, gb - 0.5 * (rb + bb)], dim=1)

    k32 = min(32, cw.shape[-1])
    k128 = min(128, cw.shape[-1])
    k64 = min(64, yw.shape[-1])

    c32_w, c32_b = F.avg_pool2d(cw, k32, k32), F.avg_pool2d(cb, k32, k32)
    c128_w, c128_b = F.avg_pool2d(cw, k128, k128), F.avg_pool2d(cb, k128, k128)
    cg_w, cg_b = cw.mean(dim=(-2, -1)), cb.mean(dim=(-2, -1))
    l_chroma = F.mse_loss(c32_w, c32_b) + F.mse_loss(c128_w, c128_b) + 2.0 * F.mse_loss(cg_w, cg_b)

    std32_w, std32_b = _patch_std_safe(w, k=32, eps=1e-5), _patch_std_safe(b, k=32, eps=1e-5)
    stdy_w, stdy_b = _patch_std_safe(yw, k=32, eps=1e-5), _patch_std_safe(yb, k=32, eps=1e-5)
    gstd_w = torch.sqrt(w.var(dim=(-2, -1), unbiased=False) + 1e-5)
    gstd_b = torch.sqrt(b.var(dim=(-2, -1), unbiased=False) + 1e-5)
    over_inflate = F.relu(stdy_w - stdy_b).pow(2).mean()
    l_contrast = F.mse_loss(std32_w, std32_b) + F.mse_loss(stdy_w, stdy_b) + F.mse_loss(gstd_w, gstd_b) + over_inflate

    l_lum = F.mse_loss(F.avg_pool2d(yw, k64, k64), F.avg_pool2d(yb, k64, k64))
    l_pix = F.smooth_l1_loss(w, b, beta=0.02)

    total_rgb = (
        float(w_chroma) * l_chroma
        + float(w_contrast) * l_contrast
        + float(w_lum_lowfreq) * l_lum
        + float(w_pix_smoothl1) * l_pix
    )
    parts = {
        "rgb_tot": float(total_rgb.detach().item()),
        "chroma": float(l_chroma.detach().item()),
        "contrast": float(l_contrast.detach().item()),
        "pix": float(l_pix.detach().item()),
    }
    return total_rgb, parts


def enable_vae_subblock_checkpointing(vae_model: nn.Module) -> int:
    """Wrap VAE ResNet/Attention sub-blocks with `use_reentrant=False` checkpointing (~15 GB peak on L4)."""
    patched = 0
    for mod in vae_model.modules():
        cls_name = mod.__class__.__name__
        if any(k in cls_name for k in ("ResnetBlock", "ResBlock", "AttnBlock", "Attention")):
            if not getattr(mod, "_grad_ckpt_wrapped", False):
                orig_fwd = mod.forward

                def _make_ckpt_fwd(fn):
                    def _wrapped(*args, **kwargs):
                        if torch.is_grad_enabled() and any(isinstance(a, torch.Tensor) and a.requires_grad for a in args):
                            return grad_ckpt(lambda *xs: fn(*xs, **kwargs), *args, use_reentrant=False)
                        return fn(*args, **kwargs)

                    return _wrapped

                mod.forward = _make_ckpt_fwd(orig_fwd)
                mod._grad_ckpt_wrapped = True
                patched += 1
    return patched


class BSQBridge:
    """Differentiable Multi-Scale BSQ Quantizer/Requantizer & Decoupled Post-VAE Backward Bridge."""

    def __init__(
        self,
        vae: Any,
        scale_schedule: Sequence[tuple[int, int, int]] = INFINITY_1M_SCALE_SCHEDULE,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.vae = vae
        self.scale_schedule = list(scale_schedule)
        self.scale_offsets, self.total_tokens = build_scale_offsets(self.scale_schedule)
        self.device = torch.device(device)
        self.dtype = dtype

        with torch.no_grad():
            q = vae.quantizer
            lfq = q.lfq
            probe_rng = torch.Generator(device=self.device).manual_seed(1234)
            probe_bits = torch.randint(0, 2, (1, 1, 4, 4, 32), generator=probe_rng, device=self.device, dtype=torch.long)
            probe_codes = lfq.indices_to_codes(probe_bits, label_type="bit_label").float()
            self.code_scale = float(probe_codes.abs().mean().item())
            self.grow_5d = getattr(q, "z_interplote_up", "trilinear")
            self.shrink_5d = getattr(q, "z_interplote_down", "area")
            self.has_project_out = hasattr(lfq, "project_out") and not isinstance(lfq.project_out, nn.Identity)
            self.has_project_in = hasattr(lfq, "project_in") and not isinstance(lfq.project_in, nn.Identity)

            pm1_test = probe_bits.float() * 2.0 - 1.0
            spherical = F.normalize(pm1_test, dim=-1)
            cand_proj = (
                lfq.project_out(spherical).permute(0, 4, 1, 2, 3).contiguous()
                if self.has_project_out
                else (pm1_test * self.code_scale).permute(0, 4, 1, 2, 3).contiguous()
            )
            cand_scale = (pm1_test * self.code_scale).permute(0, 4, 1, 2, 3).contiguous()
            self.use_spherical_proj_out = float((cand_proj - probe_codes).abs().max().item()) <= float(
                (cand_scale - probe_codes).abs().max().item()
            )
            self.code_err = float(
                ((cand_proj if self.use_spherical_proj_out else cand_scale) - probe_codes).abs().max().item()
            )
            if self.code_err >= 1e-4:
                raise RuntimeError(f"BSQ code probe mismatch exceeds 1e-4: {self.code_err}")

    def pm1_map_to_bsq_5d(self, pm1_b32hw: torch.Tensor) -> torch.Tensor:
        pm1_last = pm1_b32hw.permute(0, 2, 3, 1).unsqueeze(1)
        if self.use_spherical_proj_out:
            vec = F.normalize(pm1_last, dim=-1, eps=1e-6)
            if self.has_project_out:
                vec = self.vae.quantizer.lfq.project_out(vec)
            return vec.permute(0, 4, 1, 2, 3).contiguous()
        return (pm1_last * self.code_scale).permute(0, 4, 1, 2, 3).contiguous()

    def apply_quant_resi_5d(self, up_5d: torch.Tensor, si: int, sn: int) -> torch.Tensor:
        q = self.vae.quantizer
        if not (hasattr(q, "quant_resi") and q.quant_resi is not None):
            return up_5d
        key = si / max(sn - 1, 1)
        try:
            qr = q.quant_resi[key]
        except Exception:
            return up_5d
        try:
            return qr(up_5d)
        except Exception:
            return qr(up_5d.squeeze(2)).unsqueeze(2)

    def vae_decode_step(self, f_hat_bf16: torch.Tensor, uint8_ste: bool = True) -> torch.Tensor:
        img_rec = self.vae.decode(f_hat_bf16).clamp(-1.0, 1.0)
        if uint8_ste:
            pix = (img_rec.float() + 1.0) * 127.5
            pix_ste = pix.round().clamp(0.0, 255.0).detach() + (pix - pix.detach())
            img_rec = (pix_ste / 127.5 - 1.0).to(f_hat_bf16.dtype)
        return img_rec

    def vae_encode_step(self, img_rec_bf16: torch.Tensor) -> torch.Tensor:
        raw = self.vae.encode_for_raw_features(img_rec_bf16, scale_schedule=self.scale_schedule)
        h = raw[0] if isinstance(raw, (tuple, list)) else raw
        return h.unsqueeze(2) if h.ndim == 4 else h

    def build_soft_fhat_4d(
        self,
        wm_l: torch.Tensor,
        gt_idx_bl: Sequence[torch.Tensor],
        soft_scales_set: set[int],
        soft_temp: float = 0.5,
    ) -> torch.Tensor:
        lfq = self.vae.quantizer.lfq
        sn = len(self.scale_schedule)
        _, h_full, w_full = self.scale_schedule[-1]
        f_hat_5d = torch.zeros((1, 32, 1, h_full, w_full), device=self.device, dtype=torch.float32)
        denom = max(2.0 * float(soft_temp), 1e-6)
        for si, (_, ph, pw) in enumerate(self.scale_schedule):
            if si in soft_scales_set:
                st, ed, h, w = self.scale_offsets[si]
                soft_pm1 = torch.tanh(wm_l[:, st:ed, :].float() / denom)
                pm1_4d = soft_pm1.reshape(1, h, w, 32).permute(0, 3, 1, 2).contiguous()
                q_5d = self.pm1_map_to_bsq_5d(pm1_4d)
            else:
                with torch.no_grad():
                    b_in = gt_idx_bl[si].to(self.device, dtype=torch.long)
                    b_in = b_in.unsqueeze(1) if b_in.ndim == 4 else b_in
                    q_5d = lfq.indices_to_codes(b_in, label_type="bit_label").float()
                    if q_5d.ndim == 4:
                        q_5d = q_5d.unsqueeze(2)
            up_5d = F.interpolate(q_5d, size=(1, h_full, w_full), mode=self.grow_5d) if (ph != h_full or pw != w_full) else q_5d
            up_5d = self.apply_quant_resi_5d(up_5d, si, sn)
            f_hat_5d = f_hat_5d + up_5d
        return f_hat_5d.squeeze(2)

    def differentiable_requant_5d(
        self,
        h_5d: torch.Tensor,
        needed_scales: set[int],
        requant_tau_mult: float = 0.35,
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
        lfq = self.vae.quantizer.lfq
        sn = len(self.scale_schedule)
        _, h_full, w_full = self.scale_schedule[-1]
        rest = h_5d.float().unsqueeze(2) if h_5d.ndim == 4 else h_5d.float()
        pm1_post: dict[int, torch.Tensor] = {}
        tau_unit = max(float(requant_tau_mult), 1e-4)
        max_needed = max(needed_scales)
        hard_pm1_s = rest.squeeze(2)
        for si in range(max_needed + 1):
            _, ph, pw = self.scale_schedule[si]
            z_5d = F.interpolate(rest, size=(1, ph, pw), mode=self.shrink_5d) if (ph != h_full or pw != w_full) else rest
            if self.has_project_in:
                if getattr(lfq, "channel_first", False):
                    try:
                        z_proj = lfq.project_in(z_5d)
                    except Exception:
                        z_proj = lfq.project_in(z_5d.squeeze(2)).unsqueeze(2)
                else:
                    z_proj = lfq.project_in(z_5d.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
            else:
                z_proj = z_5d
            z_4d = z_proj.squeeze(2)
            z_norm = F.normalize(z_4d, dim=1, eps=1e-6) * math.sqrt(32.0)
            soft_pm1_s = torch.tanh(z_norm / tau_unit)
            hard_pm1_s = torch.where(z_4d >= 0, torch.ones_like(z_4d), -torch.ones_like(z_4d))
            ste_pm1_s = hard_pm1_s + (soft_pm1_s - soft_pm1_s.detach())
            if si in needed_scales:
                pm1_post[si] = soft_pm1_s
            q_5d = self.pm1_map_to_bsq_5d(ste_pm1_s)
            up_5d = F.interpolate(q_5d, size=(1, h_full, w_full), mode=self.grow_5d) if (ph != h_full or pw != w_full) else q_5d
            up_5d = self.apply_quant_resi_5d(up_5d, si, sn)
            rest = rest - up_5d
        return pm1_post, hard_pm1_s

    def decoupled_post_vae_loss_and_grad(
        self,
        f_hat_4d: torch.Tensor,
        spec: Mapping[str, Mapping[str, Any]],
        needed_scales: set[int],
        cfg: Mapping[str, Any],
        x_base_rec: torch.Tensor | None = None,
        post_weight: float = 1.0,
        rgb_weight: float = 0.0,
        aug_mode: str = "clean",
        rng_seed: int = 0,
    ) -> tuple[float, dict[str, float], torch.Tensor]:
        uint8_ste = bool(cfg.get("post_vae_uint8_ste", True))
        f_leaf = f_hat_4d.detach().to(self.dtype).requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=self.dtype):
            img_u8_ste = grad_ckpt(lambda t: self.vae_decode_step(t, uint8_ste=uint8_ste), f_leaf, use_reentrant=False)
            if x_base_rec is not None and float(rgb_weight) > 0.0:
                l_rgb, rgb_parts = compute_rgb_chroma_contrast_guard(
                    img_u8_ste,
                    x_base_rec,
                    w_chroma=float(cfg.get("rgb_w_chroma", 3.0)),
                    w_contrast=float(cfg.get("rgb_w_contrast", 0.0)),
                    w_lum_lowfreq=float(cfg.get("rgb_w_lum_lowfreq", 0.0)),
                    w_pix_smoothl1=float(cfg.get("rgb_w_pix_smoothl1", 0.0)),
                )
            else:
                l_rgb = torch.zeros((), device=f_leaf.device, dtype=torch.float32)
                rgb_parts = {"rgb_tot": 0.0, "chroma": 0.0, "contrast": 0.0, "pix": 0.0}
            img_aug = apply_post_vae_aug_m11(img_u8_ste, aug_mode=aug_mode, rng_seed=rng_seed, cfg=cfg)
            h_rec_5d = grad_ckpt(self.vae_encode_step, img_aug, use_reentrant=False).float()

        pm1_post, _ = self.differentiable_requant_5d(
            h_rec_5d, needed_scales, requant_tau_mult=float(cfg.get("post_vae_requant_tau", 0.35))
        )
        l_post, _ = compute_hinge_from_pm1_maps(
            pm1_post,
            spec,
            margin=float(cfg.get("margin_post", 0.145)),
            detach_parent=True,
            spatial_demean=bool(cfg.get("train_spatial_demean_phi", True)),
        )
        total_obj = l_post * float(post_weight) + l_rgb * float(rgb_weight)
        total_obj.backward()
        g_fhat = f_leaf.grad.detach().float()
        l_val = float(l_post.detach().item())
        del f_leaf, img_u8_ste, img_aug, h_rec_5d, pm1_post, l_post, l_rgb, total_obj
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return l_val, rgb_parts, g_fhat
