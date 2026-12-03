import torch

from kmbc.adapters.t4_attention import flash_attn_varlen_kvpacked_func, slow_attn


def test_slow_attn_accepts_pinned_upstream_keyword_names():
    q = torch.randn(1, 2, 3, 8)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    result = slow_attn(query=q, key=k, value=v, scale=8 ** -0.5)
    assert result.shape == q.shape
    assert torch.isfinite(result).all()


def test_varlen_sdpa_keeps_packed_examples_separate_and_finite():
    torch.manual_seed(7)
    q = torch.randn(3, 2, 8, dtype=torch.float32)
    kv = torch.randn(5, 2, 2, 8, dtype=torch.float32)
    # Two queries in example 0, one query in example 1; key lengths 3 and 2.
    result = flash_attn_varlen_kvpacked_func(
        q, kv,
        cu_seqlens_q=torch.tensor([0, 2, 3], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, 3, 5], dtype=torch.int32),
        max_seqlen_q=2,
        max_seqlen_k=3,
        softmax_scale=8 ** -0.5,
    )
    assert result.shape == (3, 2, 8)
    assert result.dtype == torch.float16
    assert torch.isfinite(result).all()


def test_varlen_sdpa_rejects_mismatched_batch_offsets():
    q = torch.randn(2, 1, 4)
    kv = torch.randn(2, 2, 1, 4)
    try:
        flash_attn_varlen_kvpacked_func(
            q, kv, torch.tensor([0, 2]), torch.tensor([0, 1, 2]), 2, 1
        )
    except ValueError as exc:
        assert "different sequence counts" in str(exc)
    else:
        raise AssertionError("expected invalid packed offsets to fail")
