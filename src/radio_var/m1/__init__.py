"""Teacher M1 (Run 4 2-Phase Anti-Shortcut) modular implementation."""
from radio_var.m1.eot import apply_image_attack, apply_post_vae_aug_m11, get_warmup_cosine_lr
from radio_var.m1.gated_lora import (
    ScaleGatedLoRALinear,
    inject_lora,
    install_sdpa_flash_attn_shim,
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
    compute_rgb_chroma_contrast_guard,
    enable_vae_subblock_checkpointing,
    extract_bit_logits,
)

__all__ = [
    "BSQBridge",
    "ScaleGatedLoRALinear",
    "apply_image_attack",
    "apply_post_vae_aug_m11",
    "bit_logits_to_pm1_maps",
    "compute_hinge_from_pm1_maps",
    "compute_latent_dc_anchor",
    "compute_per_scale_active_kl",
    "compute_rgb_chroma_contrast_guard",
    "enable_vae_subblock_checkpointing",
    "extract_bit_logits",
    "get_warmup_cosine_lr",
    "inject_lora",
    "install_sdpa_flash_attn_shim",
    "load_lora_ckpt",
    "patch_infinity_self_attention_and_ffn",
    "reset_infinity_kv_cache",
    "save_lora_ckpt",
    "set_lora_enabled",
    "unwrap_lora",
]
