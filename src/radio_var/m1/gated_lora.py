"""Scale-Gated LoRA (160 visual modules, `s0..s4` OFF, BF16 `linear_with_bias` QKV fix) & SDPA shim."""
from __future__ import annotations

import importlib.machinery
import math
from pathlib import Path
import sys
import types
from typing import Any, Iterator, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def install_sdpa_flash_attn_shim() -> None:
    """Install PyTorch SDPA fallback shim when `flash_attn` binary wheel is absent."""
    if "flash_attn" in sys.modules and getattr(sys.modules["flash_attn"], "__spec__", None) is not None:
        return

    def _sdpa_flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale,
        )
        return out.transpose(1, 2).contiguous()

    def _sdpa_flash_attn_varlen_kvpacked_func(
        q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        dropout_p=0.0, softmax_scale=None, causal=False, **kwargs,
    ):
        outs = []
        for b in range(len(cu_seqlens_q) - 1):
            qs, qe = int(cu_seqlens_q[b]), int(cu_seqlens_q[b + 1])
            ks, ke = int(cu_seqlens_k[b]), int(cu_seqlens_k[b + 1])
            ob = F.scaled_dot_product_attention(
                q[qs:qe].transpose(0, 1).unsqueeze(0),
                kv[ks:ke, 0].transpose(0, 1).unsqueeze(0),
                kv[ks:ke, 1].transpose(0, 1).unsqueeze(0),
                dropout_p=dropout_p,
                is_causal=causal,
                scale=softmax_scale,
            )
            outs.append(ob.squeeze(0).transpose(0, 1))
        return torch.cat(outs, dim=0).contiguous()

    fa = types.ModuleType("flash_attn")
    fa.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None)
    fa.flash_attn_func = _sdpa_flash_attn_func
    fa.flash_attn_varlen_kvpacked_func = _sdpa_flash_attn_varlen_kvpacked_func
    sys.modules["flash_attn"] = fa


class ScaleGatedLoRALinear(nn.Module):
    """Scale-Gated LoRA wrapper with exact BF16 `linear_with_bias` kernel parity.

    - Zeroes LoRA delta on `gate_prefix_tokens` (`121` = `s0..s4`) during teacher-forcing (`seq_len >= total_tokens`).
    - Bypasses LoRA completely during autoregressive generation of coarse scales (`not training and seq_len <= max_gated_hw`)
      or when `force_bypass=True`.
    - Pure functional `torch.cat([head, tail], dim=1)` (safe with `torch.utils.checkpoint`).
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        gate_prefix_tokens: int = 121,
        total_tokens: int = 10521,
        max_gated_hw: int = 64,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self.gate_prefix_tokens = int(gate_prefix_tokens)
        self.total_tokens = int(total_tokens)
        self.max_gated_hw = int(max_gated_hw)
        self.force_bypass = False
        dev = base_layer.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, base_layer.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base_layer.out_features, self.r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        if self.scaling == 0.0 or self.force_bypass:
            return self.base_layer.weight
        return self.base_layer.weight + ((self.lora_B @ self.lora_A) * self.scaling).to(self.base_layer.weight.dtype)

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_layer.bias

    def _forward_impl(self, x: torch.Tensor, ext_bias: torch.Tensor | None = None) -> torch.Tensor:
        if ext_bias is None:
            base_out = self.base_layer(x)
        else:
            base_out = F.linear(x, self.base_layer.weight, ext_bias)
        if self.scaling == 0.0 or self.force_bypass:
            return base_out
        if self.gate_prefix_tokens > 0 and x.ndim == 3:
            seq_len = x.shape[1]
            if (not self.training) and seq_len <= self.max_gated_hw:
                return base_out
            if seq_len >= self.total_tokens:
                p = self.gate_prefix_tokens
                x_tail = x[:, p:, :]
                delta_tail = F.linear(F.linear(x_tail.float(), self.lora_A), self.lora_B) * self.scaling
                head = base_out[:, :p, :]
                tail = base_out[:, p:, :] + delta_tail.to(base_out.dtype)
                return torch.cat([head, tail], dim=1)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return base_out + delta.to(base_out.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(x, ext_bias=None)

    def linear_with_bias(self, x: torch.Tensor, ext_bias: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(x, ext_bias=ext_bias)


def patch_infinity_self_attention_and_ffn(infinity_model: nn.Module | None = None) -> None:
    """Patch `Infinity` `SelfAttention.forward` to route QKV through `linear_with_bias` (preserving BF16)
    and disable `fused_mlp_func` on `FFN` blocks so `fc1/fc2` never bypass `ScaleGatedLoRALinear.forward`.
    """
    from infinity.models.basic import SelfAttention as _InfSelfAttn
    from infinity.models.basic import apply_rotary_emb as _inf_rope
    from infinity.models.basic import slow_attn as _inf_slow_attn

    def _gated_sa_forward(
        self,
        x,
        attn_bias_or_two_vector,
        attn_fn=None,
        scale_schedule=None,
        rope2d_freqs_grid=None,
        scale_ind=0,
    ):
        b, l, c = x.shape
        qkv_bias = torch.cat((self.q_bias, self.zero_k_bias, self.v_bias))
        if hasattr(self.mat_qkv, "linear_with_bias"):
            qkv = self.mat_qkv.linear_with_bias(x, qkv_bias).view(b, l, 3, self.num_heads, self.head_dim)
        else:
            qkv = F.linear(input=x, weight=self.mat_qkv.weight, bias=qkv_bias).view(b, l, 3, self.num_heads, self.head_dim)
        if self.using_flash:
            q, k, v = qkv.unbind(dim=2)
            l_dim = 1
        else:
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
            l_dim = 2
        if self.cos_attn:
            scale_mul = self.scale_mul_1H11.clamp_max(self.max_scale_mul).exp()
            q = F.normalize(q, dim=-1, eps=1e-12).mul(scale_mul).contiguous()
            k = F.normalize(k, dim=-1, eps=1e-12).contiguous()
            v = v.contiguous()
        else:
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        if rope2d_freqs_grid is not None:
            q, k = _inf_rope(q, k, scale_schedule, rope2d_freqs_grid, self.pad_to_multiplier, self.rope2d_normalized_by_hw, scale_ind)
        if self.caching:
            if self.cached_k is None:
                self.cached_k = k
                self.cached_v = v
            else:
                k = self.cached_k = torch.cat((self.cached_k, k), dim=l_dim)
                v = self.cached_v = torch.cat((self.cached_v, v), dim=l_dim)
        if self.using_flash:
            kw = (
                dict(VAR_visible_kvlen=attn_bias_or_two_vector[0], VAR_invisible_qlen=attn_bias_or_two_vector[1])
                if attn_bias_or_two_vector is not None
                else dict()
            )
            oup = sys.modules["flash_attn"].flash_attn_func(
                q.to(v.dtype), k.to(v.dtype), v, dropout_p=0, softmax_scale=self.scale, **kw
            ).view(b, l, c)
        else:
            if self.use_flex_attn and attn_fn is not None:
                oup = attn_fn(q, k, v, scale=self.scale).transpose(1, 2).reshape(b, l, c)
            else:
                oup = _inf_slow_attn(query=q, key=k, value=v, scale=self.scale, attn_mask=attn_bias_or_two_vector, dropout_p=0).transpose(1, 2).reshape(b, l, c)
        return self.proj_drop(self.proj(oup))

    _InfSelfAttn.forward = _gated_sa_forward
    if infinity_model is not None:
        for mod in infinity_model.modules():
            if hasattr(mod, "fused_mlp_func") and mod.fused_mlp_func is not None:
                mod.fused_mlp_func = None


def reset_infinity_kv_cache(model: nn.Module) -> None:
    """Clear stale KV-cache flags and tensors after interrupted or completed generation."""
    for m in model.modules():
        if hasattr(m, "kv_caching"):
            try:
                m.kv_caching(False)
            except Exception:
                pass
        if hasattr(m, "caching"):
            m.caching = False
        if hasattr(m, "cached_k"):
            m.cached_k = None
        if hasattr(m, "cached_v"):
            m.cached_v = None


def iter_active_lora_modules(model: nn.Module) -> Iterator[ScaleGatedLoRALinear]:
    for m in model.modules():
        if isinstance(m, ScaleGatedLoRALinear):
            yield m


def unwrap_lora(model: nn.Module) -> None:
    for name, module in list(model.named_modules()):
        if hasattr(module, "base_layer") and isinstance(module.base_layer, nn.Linear):
            parent_name, _, child_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child_name, module.base_layer)


def inject_lora(
    model: nn.Module,
    r: int = 16,
    alpha: float = 32.0,
    target_keywords: Sequence[str] = ("mat_qkv", "proj", "fc1", "fc2"),
    gate_prefix_tokens: int = 121,
    total_tokens: int = 10521,
    max_gated_hw: int = 64,
    expected_count: int | None = 160,
) -> dict[str, ScaleGatedLoRALinear]:
    """Inject `ScaleGatedLoRALinear` into visual transformer blocks (excluding `head` and `text_proj_for_*`)."""
    unwrap_lora(model)
    adapters: dict[str, ScaleGatedLoRALinear] = {}
    for name, module in list(model.named_modules()):
        if (
            isinstance(module, nn.Linear)
            and any(kw in name for kw in target_keywords)
            and "head" not in name
            and "text_proj_for" not in name
        ):
            parent_name, _, child_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            wrapped = ScaleGatedLoRALinear(
                module,
                r=r,
                alpha=alpha,
                gate_prefix_tokens=gate_prefix_tokens,
                total_tokens=total_tokens,
                max_gated_hw=max_gated_hw,
            )
            setattr(parent, child_name, wrapped)
            adapters[name] = wrapped
    if expected_count is not None and len(adapters) != int(expected_count):
        raise RuntimeError(f"Expected {expected_count} visual LoRA modules, got {len(adapters)}")
    return adapters


def set_lora_enabled(adapters: Mapping[str, ScaleGatedLoRALinear], enabled: bool) -> None:
    for m in adapters.values():
        m.scaling = (m.alpha / float(m.r)) if enabled else 0.0
        if not enabled:
            m.force_bypass = False


def save_lora_ckpt(
    adapters: Mapping[str, ScaleGatedLoRALinear],
    path: str | Path,
    meta: Mapping[str, Any] | None = None,
) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".partial")
    state = {n: {"A": m.lora_A.detach().cpu().clone(), "B": m.lora_B.detach().cpu().clone()} for n, m in adapters.items()}
    torch.save({"state": state, "meta": dict(meta or {})}, tmp)
    tmp.replace(dst)


def load_lora_ckpt(adapters: Mapping[str, ScaleGatedLoRALinear], path: str | Path) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    state = payload["state"]
    if set(state.keys()) != set(adapters.keys()):
        raise RuntimeError("LoRA checkpoint module keys do not match injected adapter keys")
    with torch.no_grad():
        for n, m in adapters.items():
            m.lora_A.copy_(state[n]["A"].to(m.lora_A.device))
            m.lora_B.copy_(state[n]["B"].to(m.lora_B.device))
    return dict(payload.get("meta", {}))
