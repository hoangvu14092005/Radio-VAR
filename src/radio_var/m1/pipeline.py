"""Stage-isolated CLI pipeline for Teacher M1 Run 4 (2-Phase Anti-Shortcut).

Usage:
  bash run_m1_teacher.sh all --root /path/to/run_dir --drive-root /path/to/Radio-VAR-F1
  python -m radio_var.m1.pipeline phase1 --root ... --drive-root ...
  python -m radio_var.m1.pipeline phase2 --root ... --drive-root ... --init-ckpt .../m1_unified_AB_step056.pt
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from radio_var.common import code_identity, freeze, read_json, require, run_stages_isolated, sha256, sha256_json, write_json
from radio_var.m1.eot import get_warmup_cosine_lr
from radio_var.m1.gated_lora import (
    inject_lora,
    install_sdpa_flash_attn_shim,
    iter_active_lora_modules,
    load_lora_ckpt,
    patch_infinity_self_attention_and_ffn,
    reset_infinity_kv_cache,
    save_lora_ckpt,
    set_lora_enabled,
    unwrap_lora,
)
from radio_var.m1.losses import (
    BSQBridge,
    bit_logits_to_pm1_maps,
    compute_hinge_from_pm1_maps,
    compute_latent_dc_anchor,
    compute_per_scale_active_kl,
    enable_vae_subblock_checkpointing,
    extract_bit_logits,
)
from radio_var.protocol import (
    INFINITY_1M_SCALE_SCHEDULE,
    UnifiedPhiReader,
    build_coarse_heavy_w_read,
    build_scale_offsets,
    get_core_7_pairs,
    make_keyed_spec,
    pil_to_vae_tensor,
    vae_encode_bit_indices,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CFG_PATH = REPO_ROOT / "configs/m1_run4_twophase.json"
STAGES = ("prepare", "phase1", "phase2")


def resolve_phase_cfg(base_cfg: dict[str, Any], phase_mode: str) -> dict[str, Any]:
    require(phase_mode in base_cfg["phases"], f"Unknown phase_mode: {phase_mode}")
    merged = dict(base_cfg)
    merged.update(base_cfg["phases"][phase_mode])
    merged["phase_mode"] = phase_mode
    return merged


def load_infinity_stack(cfg: dict[str, Any], drive_root: Path, infinity_repo: Path, load_t5: bool = True):
    """Load pinned Infinity-2B, VAE d32reg (FP32), and optional Flan-T5-XL with Run 4 BF16 QKV fix."""
    if str(infinity_repo) not in sys.path:
        sys.path.insert(0, str(infinity_repo))
    install_sdpa_flash_attn_shim()
    patch_infinity_self_attention_and_ffn(None)

    from tools.run_infinity import load_tokenizer, load_transformer, load_visual_tokenizer

    model_path = drive_root / "checkpoints/infinity_2b_reg.pth"
    vae_path = drive_root / "checkpoints/infinity_vae_d32reg.pth"
    t5_path = drive_root / "checkpoints/flan-t5-xl"
    require(model_path.is_file() and vae_path.is_file(), f"Missing Infinity checkpoints under {drive_root / 'checkpoints'}")

    inf_args = argparse.Namespace(
        pn=cfg["pn"],
        model_path=str(model_path),
        cfg_insertion_layer=0,
        vae_type=32,
        vae_path=str(vae_path),
        add_lvl_embeding_only_first_block=1,
        use_bit_label=1,
        model_type="infinity_2b",
        rope2d_each_sa_layer=1,
        rope2d_normalized_by_hw=2,
        use_scale_schedule_embedding=0,
        sampling_per_bits=1,
        text_encoder_ckpt=str(t5_path),
        text_channels=2048,
        apply_spatial_patchify=0,
        h_div_w_template=1.000,
        use_flex_attn=0,
        cache_dir="/dev/shm",
        checkpoint_type="torch",
        seed=int(cfg["seed"]),
        bf16=1,
        enable_model_cache=0,
    )
    text_tokenizer, text_encoder = (None, None)
    if load_t5:
        text_tokenizer, text_encoder = load_tokenizer(t5_path=inf_args.text_encoder_ckpt)
        text_encoder.eval().requires_grad_(False)
    vae = load_visual_tokenizer(inf_args)
    vae.eval().requires_grad_(False)
    infinity = load_transformer(vae, inf_args)
    infinity.eval().requires_grad_(False)
    infinity.cond_drop_rate = 0.0
    patch_infinity_self_attention_and_ffn(infinity)
    return inf_args, text_tokenizer, text_encoder, vae, infinity


@torch.no_grad()
def generate_pil_image_gated(
    infinity: Any,
    vae: Any,
    text_tokenizer: Any,
    text_encoder: Any,
    inf_args: Any,
    prompt_text: str,
    seed: int,
    cfg_scale: float = 3.0,
    tau: float = 0.5,
    first_active_scale: int = 5,
    gate_coarse_off: bool = True,
    capture_point_a: bool = False,
    scale_schedule=INFINITY_1M_SCALE_SCHEDULE,
):
    """Two-layer `s0..s4` scale-gated generation matching Notebook 15 v2."""
    from tools.run_infinity import gen_one_img

    reset_infinity_kv_cache(infinity)
    lora_mods = [m for m in iter_active_lora_modules(infinity) if m.scaling != 0.0]
    use_scale_hook = bool(gate_coarse_off) and len(lora_mods) > 0

    captured_bits: list[torch.Tensor] = []
    scale_step_counter = [0]
    lfq = vae.quantizer.lfq
    orig_fn = lfq.indices_to_codes
    need_hook = capture_point_a or use_scale_hook

    if use_scale_hook:
        for m in lora_mods:
            m.force_bypass = True

    if need_hook:
        def _wrapped_indices_to_codes(*args, **kwargs):
            idx_t = args[0] if len(args) > 0 else kwargs.get("indices", None)
            if isinstance(idx_t, torch.Tensor) and idx_t.shape[-1] == 32:
                if capture_point_a:
                    captured_bits.append(idx_t[0:1].detach().cpu())
                scale_step_counter[0] += 1
                if use_scale_hook and scale_step_counter[0] >= int(first_active_scale):
                    for m in lora_mods:
                        m.force_bypass = False
            return orig_fn(*args, **kwargs)

        lfq.indices_to_codes = _wrapped_indices_to_codes

    try:
        img_np = gen_one_img(
            infinity,
            vae,
            text_tokenizer,
            text_encoder,
            prompt=prompt_text,
            g_seed=int(seed),
            gt_leak=0,
            gt_ls_Bl=None,
            cfg_list=float(cfg_scale),
            tau_list=float(tau),
            scale_schedule=list(scale_schedule),
            cfg_insertion_layer=[inf_args.cfg_insertion_layer],
            vae_type=inf_args.vae_type,
            sampling_per_bits=inf_args.sampling_per_bits,
            enable_positive_prompt=0,
        )
    finally:
        if need_hook:
            lfq.indices_to_codes = orig_fn
        for m in lora_mods:
            m.force_bypass = False
        reset_infinity_kv_cache(infinity)

    if isinstance(img_np, torch.Tensor):
        img_np = img_np.cpu().numpy()
    pil_img = Image.fromarray(img_np[:, :, ::-1].astype(np.uint8))
    return (pil_img, captured_bits) if capture_point_a else pil_img


@torch.no_grad()
def encode_prompt_t5(text_tokenizer: Any, text_encoder: Any, prompt_text: str, device: torch.device) -> tuple:
    tokens = text_tokenizer(text=[prompt_text], max_length=512, padding="max_length", truncation=True, return_tensors="pt")
    input_ids = tokens.input_ids.to(device)
    mask = tokens.attention_mask.to(device)
    text_features = text_encoder(input_ids=input_ids, attention_mask=mask)["last_hidden_state"].float()
    lens = mask.sum(dim=-1).tolist()
    cu_seqlens_k = F.pad(mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
    return (text_features[0, : lens[0]], lens, cu_seqlens_k, max(lens))


@torch.no_grad()
def get_gt_bits_and_tf_input(vae: Any, x: torch.Tensor, device: torch.device, scale_schedule=INFINITY_1M_SCALE_SCHEDULE):
    gt_idx_bl, _ = vae_encode_bit_indices(vae, x, scale_schedule=scale_schedule)
    gt_bits = torch.cat([g.reshape(1, -1, 32) for g in gt_idx_bl], dim=1).float()
    q = vae.quantizer
    lfq = q.lfq
    sn = len(scale_schedule)
    _, h_full, w_full = scale_schedule[-1]
    grow_5d = getattr(q, "z_interplote_up", "trilinear")
    f_hat_5d = torch.zeros((1, 32, 1, h_full, w_full), device=device, dtype=torch.float32)
    next_scales = []
    use_official_step = hasattr(q, "get_next_autoregressive_input")
    for si in range(sn - 1):
        b_in = gt_idx_bl[si]
        if b_in.ndim == 4:
            b_in = b_in.unsqueeze(1)
        codes = lfq.indices_to_codes(b_in, label_type="bit_label").float()
        if codes.ndim == 4:
            codes = codes.unsqueeze(2)
        if use_official_step:
            f_hat_5d, next_in = q.get_next_autoregressive_input(si, sn, f_hat_5d, codes)
            next_4d = next_in.squeeze(2) if next_in.ndim == 5 else next_in
        else:
            up_c = F.interpolate(codes, size=(1, h_full, w_full), mode=grow_5d)
            if hasattr(q, "quant_resi") and q.quant_resi is not None:
                up_c = q.quant_resi[si / max(sn - 1, 1)](up_c.squeeze(2)).unsqueeze(2)
            f_hat_5d = f_hat_5d + up_c
            _, nh, nw = scale_schedule[si + 1]
            next_4d = F.interpolate(f_hat_5d, size=(1, nh, nw), mode=grow_5d).squeeze(2)
        _, nh, nw = scale_schedule[si + 1]
        next_scales.append(next_4d.permute(0, 2, 3, 1).reshape(1, nh * nw, 32))
    return gt_bits, torch.cat(next_scales, dim=1), gt_idx_bl


def stage_prepare(root: Path, base_cfg: dict[str, Any], drive_root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    spec_a = make_keyed_spec(get_core_7_pairs("phase1_from_base"), base_cfg["key_A_seed"])
    w_read = build_coarse_heavy_w_read(spec_a)
    freeze(
        root / "experiment.json",
        {
            "method": base_cfg["method"],
            "config_sha256": sha256_json(base_cfg),
            "code": code_identity(REPO_ROOT / "src/radio_var"),
            "drive_root": str(drive_root),
            "w_read": w_read,
        },
    )
    print(f"[PREPARE OK] {root / 'experiment.json'}", flush=True)


def run_phase_training(
    root: Path,
    base_cfg: dict[str, Any],
    phase_mode: str,
    drive_root: Path,
    infinity_repo: Path,
    init_ckpt_path: Path | None = None,
) -> Path:
    cfg = resolve_phase_cfg(base_cfg, phase_mode)
    out_dir = root / phase_mode
    out_dir.mkdir(parents=True, exist_ok=True)
    if phase_mode != "phase1_from_base":
        if init_ckpt_path is None:
            init_ckpt_path = root / "phase1_from_base/m1_unified_AB_step056.pt"
        require(init_ckpt_path.is_file(), f"Phase '{phase_mode}' requires valid --init-ckpt: {init_ckpt_path}")

    ckpt_set = {int(s) for s in cfg["ckpt_steps"]}
    final_ckpt = out_dir / f"m1_unified_AB_step{int(cfg['max_steps']):03d}.pt"
    if final_ckpt.is_file() and all((out_dir / f"m1_unified_AB_step{s:03d}.pt").is_file() for s in ckpt_set):
        print(f"[SKIP] Completed all {len(ckpt_set)} checkpoints for {phase_mode} in {out_dir}", flush=True)
        return final_ckpt

    device = torch.device("cuda")
    dtype = torch.bfloat16
    _, text_tokenizer, text_encoder, vae, infinity = load_infinity_stack(cfg, drive_root, infinity_repo, load_t5=True)
    enable_vae_subblock_checkpointing(vae)
    bridge = BSQBridge(vae, scale_schedule=INFINITY_1M_SCALE_SCHEDULE, device=device, dtype=dtype)

    exp_dir = drive_root / "experiments_minh/arm1_s6_8_10_12_official"
    m1_meta_jsonl = exp_dir / "radioactivity_m2_phase4/m1_train_meta_256.jsonl"
    known_manifest = drive_root / "experiments_minh/frozen_bank_bf16/manifests/cal_clean_1000.jsonl"
    cl_orig_dir = drive_root / "experiments_minh/frozen_bank_bf16/cal_clean_1000"

    all_id_to_prompt = {}
    for ln in known_manifest.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            oid = obj.get("id", obj.get("image_id", ""))
            pr = obj.get("prompt", obj.get("caption", obj.get("text", "")))
            if oid and pr:
                all_id_to_prompt[str(oid)] = str(pr)

    m1_records = [json.loads(ln) for ln in m1_meta_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_items = [
        {"idx": i, "id": rec["id"], "prompt": all_id_to_prompt[rec["id"]], "cl_orig_path": cl_orig_dir / f"{rec['id']}.png"}
        for i, rec in enumerate(m1_records)
    ]
    require(len(train_items) == 256, f"Expected 256 train items, got {len(train_items)}")

    prompt_cache = {}
    for it in train_items:
        if it["prompt"] not in prompt_cache:
            kv_c, lens, cu_k, ltxt = encode_prompt_t5(text_tokenizer, text_encoder, it["prompt"], device)
            prompt_cache[it["prompt"]] = (kv_c.cpu(), lens, cu_k.cpu(), ltxt)
    del text_encoder, text_tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    tf_cache = {}
    for i, it in enumerate(train_items):
        x = pil_to_vae_tensor(Image.open(it["cl_orig_path"]).convert("RGB")).unsqueeze(0).to(device)
        gb, xtf, gidx = get_gt_bits_and_tf_input(vae, x, device)
        tf_cache[i] = (gb.to(torch.uint8).cpu(), xtf.to(torch.float32).cpu(), [g.to(torch.uint8).cpu() for g in gidx])

    offsets, total_tokens = build_scale_offsets(INFINITY_1M_SCALE_SCHEDULE)
    first_active = int(cfg["first_active_lora_scale"])
    gate_prefix = offsets[first_active][0] if cfg.get("gate_coarse_scales_off", True) else 0
    max_gated_hw = offsets[first_active - 1][2] * offsets[first_active - 1][3] if gate_prefix > 0 else 0

    if hasattr(infinity, "checkpointing"):
        infinity.checkpointing = "full-block"
    torch.manual_seed(int(cfg["seed"]))
    adapters = inject_lora(
        infinity,
        r=int(cfg["m1_rank"]),
        alpha=float(cfg["m1_alpha"]),
        target_keywords=cfg["target_keywords"],
        gate_prefix_tokens=gate_prefix,
        total_tokens=total_tokens,
        max_gated_hw=max_gated_hw,
        expected_count=160,
    )
    infinity.train()
    for m in infinity.modules():
        if hasattr(m, "drop_prob"):
            m.drop_prob = 0.0

    params = [p for m in adapters.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(params, lr=float(cfg["lr_max"]), weight_decay=0.0)
    opt.zero_grad(set_to_none=True)

    pairs = get_core_7_pairs(phase_mode)
    spec_a = make_keyed_spec(pairs, cfg["key_A_seed"])
    needed_scales = sorted({int(c["sc"]) for c in spec_a.values()} | {int(c["sf"]) for c in spec_a.values()})
    soft_scales_set = {int(s) for s in cfg["post_vae_soft_scales"]}

    rng_tr = np.random.default_rng(int(cfg["seed"]) + int(cfg.get("seed_offset", 0)))
    total_micro = int(cfg["max_steps"]) * int(cfg["grad_accum"])
    n_ep = math.ceil(total_micro / float(len(train_items)))
    b_idx: list[int] = []
    for _ in range(n_ep):
        b_idx.extend(int(i) for i in rng_tr.permutation(len(train_items)))
    b_idx = b_idx[:total_micro]

    resume_ckpt = out_dir / "m1_unified_AB_resume.pt"
    start_step = 1
    logs: list[dict[str, Any]] = []
    if (not resume_ckpt.is_file()) and phase_mode != "phase1_from_base" and init_ckpt_path is not None:
        init_meta = load_lora_ckpt(adapters, init_ckpt_path)
        print(f"[INIT] Loaded {init_ckpt_path} (step={init_meta.get('step', '?')})", flush=True)
    if resume_ckpt.is_file():
        res = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for n, m in adapters.items():
                m.lora_A.copy_(res["state"][n]["A"].to(m.lora_A.device))
                m.lora_B.copy_(res["state"][n]["B"].to(m.lora_B.device))
        opt.load_state_dict(res["opt"])
        logs = list(res.get("logs", []))
        start_step = int(res["step"]) + 1
        print(f"[RESUME] Resuming {phase_mode} at step {start_step}/{cfg['max_steps']}", flush=True)

    beta_b = float(cfg["beta_post_vae"]) if cfg.get("enable_branch_B_post_vae", True) else 0.0
    post_micro_set = {int(x) for x in cfg["post_vae_micro_idxs"]}
    n_post_step = max(len(post_micro_set), 1)
    aug_slots = list(cfg["post_vae_aug_slots"])
    use_demean = bool(cfg.get("train_spatial_demean_phi", True))
    lam_dc = float(cfg.get("lambda_dc_pre", 0.0))
    lam_rgb = float(cfg.get("lambda_rgb", 0.0)) if cfg.get("enable_rgb_guard", True) else 0.0
    t0 = time.time()

    for step in range(start_step, int(cfg["max_steps"]) + 1):
        lr_now = get_warmup_cosine_lr(step, cfg["max_steps"], cfg["lr_max"], cfg["lr_min"], cfg["warmup_steps"])
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        s_klsc = s_klr = s_kls6 = s_kls8 = s_pre = s_dc = s_post = s_rgb = s_chr = s_con = 0.0
        n_post_done = 0
        used_slots: list[str] = []

        for acc_i in range(int(cfg["grad_accum"])):
            item_idx = b_idx[(step - 1) * int(cfg["grad_accum"]) + acc_i]
            it = train_items[item_idx]
            gb_u8, xtf_cpu, gidx_u8 = tf_cache[item_idx]
            with torch.no_grad():
                gt_bits = gb_u8.to(device, dtype=torch.float32, non_blocking=True)
                x_tf = xtf_cpu.to(device, dtype=torch.float32, non_blocking=True)
                kv_c, lens, cu_k, ltxt = prompt_cache[it["prompt"]]
                cond = (kv_c.to(device, non_blocking=True), lens, cu_k.to(device, non_blocking=True), ltxt)
                set_lora_enabled(adapters, False)
                with torch.amp.autocast("cuda", dtype=dtype):
                    base_l = extract_bit_logits(infinity(cond, x_tf, scale_schedule=list(INFINITY_1M_SCALE_SCHEDULE))).float()
                set_lora_enabled(adapters, True)

            slot_idx = ((step + acc_i) % len(aug_slots)) if cfg.get("post_vae_slot_rotate", True) else (acc_i % len(aug_slots))
            aug_mode_now = aug_slots[slot_idx]
            used_slots.append(aug_mode_now)
            rng_seed_now = 100000 * int(step) + 100 * int(acc_i) + int(cfg["seed"])

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                wm_l_val = extract_bit_logits(infinity(cond, x_tf, scale_schedule=list(INFINITY_1M_SCALE_SCHEDULE))).float()
            seq_l = min(wm_l_val.shape[1], base_l.shape[1], gt_bits.shape[1])
            base_l_c = base_l[:, :seq_l, :].detach()

            if lam_rgb > 0.0:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                    fhat_b = bridge.build_soft_fhat_4d(base_l_c, gidx_u8, soft_scales_set, soft_temp=cfg["soft_temp"]).to(dtype)
                    x_base_rec = bridge.vae_decode_step(fhat_b, uint8_ste=cfg["post_vae_uint8_ste"]).detach()
                    del fhat_b
            else:
                x_base_rec = None

            wm_l_leaf = wm_l_val[:, :seq_l, :].detach().requires_grad_(True)
            loss_kl_sc, kl_raw, kl_per_s = compute_per_scale_active_kl(
                wm_l_leaf, base_l_c, cfg["active_scale_kl_weights"], first_active_scale=first_active, scale_offsets=offsets
            )
            pm1_pre = bit_logits_to_pm1_maps(wm_l_leaf, needed_scales, temp=cfg["soft_temp"], scale_offsets=offsets)
            with torch.no_grad():
                pm1_base = bit_logits_to_pm1_maps(base_l_c, needed_scales, temp=cfg["soft_temp"], scale_offsets=offsets)
            loss_wm_pre, _ = compute_hinge_from_pm1_maps(pm1_pre, spec_a, margin=cfg["margin_pre"], detach_parent=True, spatial_demean=use_demean)
            loss_dc_pre = compute_latent_dc_anchor(pm1_pre, pm1_base, needed_scales) if lam_dc > 0.0 else torch.zeros_like(loss_wm_pre)

            post_w = (float(cfg["lambda_wm"]) * beta_b) / float(n_post_step)
            rgb_w = lam_rgb / float(n_post_step)
            f_hat_4d = bridge.build_soft_fhat_4d(wm_l_leaf, gidx_u8, soft_scales_set, soft_temp=cfg["soft_temp"])
            l_post_val, rgb_parts, g_fhat = bridge.decoupled_post_vae_loss_and_grad(
                f_hat_4d, spec_a, set(needed_scales), cfg=cfg, x_base_rec=x_base_rec,
                post_weight=post_w, rgb_weight=rgb_w, aug_mode=aug_mode_now, rng_seed=rng_seed_now,
            )

            pre_and_kl = (
                float(cfg["lambda_kl"]) * loss_kl_sc
                + float(cfg["lambda_wm"]) * (1.0 - beta_b) * loss_wm_pre
                + lam_dc * loss_dc_pre
            ) / float(cfg["grad_accum"])
            (pre_and_kl + (f_hat_4d * g_fhat).sum()).backward()
            g_wml = wm_l_leaf.grad.detach()

            s_klsc += float(loss_kl_sc.detach().item()) / float(cfg["grad_accum"])
            s_klr += kl_raw / float(cfg["grad_accum"])
            s_kls6 += kl_per_s.get(6, 0.0) / float(cfg["grad_accum"])
            s_kls8 += kl_per_s.get(8, 0.0) / float(cfg["grad_accum"])
            s_pre += float(loss_wm_pre.detach().item()) / float(cfg["grad_accum"])
            s_dc += float(loss_dc_pre.detach().item()) / float(cfg["grad_accum"])
            s_post += l_post_val
            s_rgb += rgb_parts["rgb_tot"]
            s_chr += rgb_parts["chroma"]
            s_con += rgb_parts["contrast"]
            n_post_done += 1

            del wm_l_val, wm_l_leaf, pm1_pre, pm1_base, loss_wm_pre, loss_dc_pre, loss_kl_sc, f_hat_4d, g_fhat, pre_and_kl, x_base_rec
            torch.cuda.empty_cache()

            with torch.amp.autocast("cuda", dtype=dtype):
                wm_l_live = extract_bit_logits(infinity(cond, x_tf, scale_schedule=list(INFINITY_1M_SCALE_SCHEDULE))).float()[:, :seq_l, :]
            wm_l_live.backward(g_wml)
            del wm_l_live, g_wml

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        post_disp = s_post / max(n_post_done, 1)
        rgb_disp = s_rgb / max(n_post_done, 1)
        chr_disp = s_chr / max(n_post_done, 1)
        con_disp = s_con / max(n_post_done, 1)
        s_tot = float(cfg["lambda_kl"]) * s_klsc + float(cfg["lambda_wm"]) * ((1.0 - beta_b) * s_pre + beta_b * post_disp) + lam_dc * s_dc + lam_rgb * rgb_disp

        logs.append({
            "step": step, "lr": round(lr_now, 8), "total": round(s_tot, 5),
            "kl_scale": round(s_klsc, 5), "kl_raw_act": round(s_klr, 5),
            "kl_s6": round(s_kls6, 5), "kl_s8": round(s_kls8, 5),
            "wm_pre": round(s_pre, 5), "wm_post": round(post_disp, 5),
            "dc_pre": round(s_dc, 6), "rgb_guard": round(rgb_disp, 5),
            "rgb_chroma": round(chr_disp, 6), "rgb_contrast": round(con_disp, 6),
            "slots": used_slots,
        })
        if step == 1 or step % 4 == 0 or step in ckpt_set:
            elapsed_m = (time.time() - t0) / 60.0
            print(
                f"  [{phase_mode} {step:03d}/{cfg['max_steps']}] Tot={s_tot:.4f} | KL={s_klsc:.4f} (s6={s_kls6:.4f}, s8={s_kls8:.4f}) "
                f"| WM_pre={s_pre:.4f} | WM_post={post_disp:.4f} | RGB={rgb_disp:.4f} (Ch={chr_disp:.4f}, Ct={con_disp:.4f}) | {elapsed_m:.1f}m",
                flush=True,
            )
        if step in ckpt_set:
            step_ckpt = out_dir / f"m1_unified_AB_step{step:03d}.pt"
            save_lora_ckpt(adapters, step_ckpt, meta={"step": step, "cfg": cfg, "pairs": pairs})
            write_json(step_ckpt.with_suffix(".manifest.json"), {"step": step, "sha256": sha256(step_ckpt)})
        if (step % int(cfg.get("resume_every", 4)) == 0 or step in ckpt_set) and step < int(cfg["max_steps"]):
            st = {n: {"A": m.lora_A.detach().cpu().clone(), "B": m.lora_B.detach().cpu().clone()} for n, m in adapters.items()}
            tmp_r = resume_ckpt.with_suffix(".pt.partial")
            torch.save({"step": step, "state": st, "opt": opt.state_dict(), "logs": logs}, tmp_r)
            tmp_r.replace(resume_ckpt)

    write_json(out_dir / "train_log_unified_ab.json", logs)
    return final_ckpt


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Radio-VAR Teacher M1 Run 4 2-Phase Pipeline")
    parser.add_argument("stage", nargs="?", default="all", choices=("all", *STAGES))
    parser.add_argument("--config", type=Path, default=DEFAULT_CFG_PATH)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("RADIO_VAR_M1_ROOT", "runs/m1_run4")))
    parser.add_argument("--drive-root", type=Path, default=Path(os.environ.get("RADIO_VAR_DRIVE_ROOT", "/content/drive/MyDrive/Radio-VAR-F1")))
    parser.add_argument("--infinity-repo", type=Path, default=Path(os.environ.get("INFINITY_REPO", str(REPO_ROOT / "third_party/Infinity"))))
    parser.add_argument("--init-ckpt", type=Path, default=None)
    args = parser.parse_args(argv)

    base_cfg = read_json(args.config)
    if args.stage == "all":
        extra = ["--config", str(args.config), "--root", str(args.root), "--drive-root", str(args.drive_root), "--infinity-repo", str(args.infinity_repo)]
        if args.init_ckpt is not None:
            extra.extend(["--init-ckpt", str(args.init_ckpt)])
        run_stages_isolated(args.root, "radio_var.m1.pipeline", STAGES, extra_args=extra, lock_name=".m1.lock")
    elif args.stage == "prepare":
        stage_prepare(args.root, base_cfg, args.drive_root)
    elif args.stage == "phase1":
        run_phase_training(args.root, base_cfg, "phase1_from_base", args.drive_root, args.infinity_repo)
    elif args.stage == "phase2":
        run_phase_training(args.root, base_cfg, "phase2_refine", args.drive_root, args.infinity_repo, init_ckpt_path=args.init_ckpt)


if __name__ == "__main__":
    main()
