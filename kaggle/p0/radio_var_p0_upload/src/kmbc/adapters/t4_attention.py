"""Experimental FP16 SDPA shims for the T4-only alternative runtime.

The pinned Infinity source imports two flash-attn callables at module import
time. Its configured inference path already uses PyTorch SDPA for self-attention;
this module supplies the variable-length cross-attention call with equivalent
per-example SDPA calls. It is deliberately not used by the main experiment.
"""
from types import ModuleType
from importlib.machinery import ModuleSpec
import sys

import torch
import torch.nn.functional as F


def _sdpa(q, k, v, scale):
    # T4 is SM75. Keep this alternate path in FP16, including the upstream
    # cross-attention branch that hard-casts float32 inputs to BF16.
    q, k, v = (x.to(dtype=torch.float16) for x in (q, k, v))
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        dropout_p=0.0, scale=scale,
    )
    return out.transpose(1, 2)


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, **kwargs):
    scale = softmax_scale or q.shape[-1] ** -0.5
    return _sdpa(q, k, v, scale)


def slow_attn(
    q=None, k=None, v=None, attn_mask=None, dropout_p=0.0, scale=None,
    *, query=None, key=None, value=None, **kwargs,
):
    """T4-safe wrapper for Infinity's built-in SDPA self-attention."""
    # Upstream calls this wrapper with query/key/value, while other callers
    # may use the flash-attn q/k/v spelling. Accept both interfaces.
    q = query if q is None else q
    k = key if k is None else k
    v = value if v is None else v
    if q is None or k is None or v is None:
        raise TypeError("slow_attn requires q/k/v or query/key/value tensors")
    original_dtype = v.dtype
    q, k, v = (x.to(dtype=torch.float16) for x in (q, k, v))
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
        scale=scale,
    ).to(original_dtype if original_dtype in (torch.float16, torch.float32) else torch.float16)


def flash_attn_varlen_kvpacked_func(
    q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
    dropout_p=0.0, softmax_scale=None, **kwargs,
):
    """SDPA equivalent for packed Q and packed [K,V] sequences."""
    q_offsets = cu_seqlens_q.detach().to(device="cpu", dtype=torch.int64).tolist()
    kv_offsets = cu_seqlens_k.detach().to(device="cpu", dtype=torch.int64).tolist()
    if len(q_offsets) != len(kv_offsets):
        raise ValueError("Packed Q/KV batches have different sequence counts")
    scale = softmax_scale or q.shape[-1] ** -0.5
    outputs = []
    for start_q, end_q, start_kv, end_kv in zip(
        q_offsets[:-1], q_offsets[1:], kv_offsets[:-1], kv_offsets[1:], strict=True
    ):
        if end_q <= start_q or end_kv <= start_kv:
            raise ValueError("Packed attention sequence cannot be empty")
        q_i = q[start_q:end_q].unsqueeze(0)                 # [1,Lq,H,D]
        k_i = kv[start_kv:end_kv, 0].unsqueeze(0)          # [1,Lk,H,D]
        v_i = kv[start_kv:end_kv, 1].unsqueeze(0)
        outputs.append(_sdpa(q_i, k_i, v_i, scale).squeeze(0))
    return torch.cat(outputs, dim=0)


def install_flash_attn_import_shim():
    """Satisfy pinned Infinity's import without installing unsupported FA2."""
    previous = sys.modules.get("flash_attn")
    module = ModuleType("flash_attn")
    module.__spec__ = ModuleSpec("flash_attn", loader=None, is_package=True)
    module.__path__ = []
    module.flash_attn_func = flash_attn_func
    module.flash_attn_varlen_kvpacked_func = flash_attn_varlen_kvpacked_func
    sys.modules["flash_attn"] = module
    return previous


def restore_flash_attn_import(previous):
    """Remove the temporary import shim after Infinity has captured its callables."""
    if previous is None:
        sys.modules.pop("flash_attn", None)
    else:
        sys.modules["flash_attn"] = previous
