from contextlib import nullcontext
from types import SimpleNamespace

import torch
from torch import nn

from kmbc.training.teacher_forcing import predict


def test_t4_sampled_prefix_preserves_guidance_cache_and_gradient(monkeypatch):
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: nullcontext())
    cache = []
    stages = []

    def block(*, x, scale_ind, **kwargs):
        assert cache[-1]
        stages.append(scale_ind)
        return x

    attn = SimpleNamespace(kv_caching=cache.append)
    module = SimpleNamespace(sa=attn)
    head = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.eye(2))
    model = SimpleNamespace(
        use_flex_attn=False, num_block_chunks=2, unregistered_blocks=[module],
        block_chunks=[SimpleNamespace(module=[block]), SimpleNamespace(module=[])],
        cfg_uncond=torch.zeros((1, 2)), text_norm=nn.Identity(), text_proj_for_sos=lambda info: info[0],
        text_proj_for_ca=nn.Identity(), shared_ada_lin=nn.Identity(), word_embed=nn.Identity(),
        norm0_ve=nn.Identity(), pos_start=torch.zeros((1, 1, 2)), rope2d_freqs_grid={},
        add_lvl_embeding_only_first_block=True, add_lvl_embeding=lambda value, *args: value,
        get_logits=lambda value, cond: head(value),
    )
    cfg = SimpleNamespace(cfg=3.0, temperature=2.0, prefix="sampled-prefix", experiment_tag="alt-t4-fp16")
    runtime = SimpleNamespace(model=model, cfg=cfg, autocast_dtype=torch.float16, schedule=[(1, 1, 1), (1, 1, 2)])
    text = torch.tensor([[1.0, 2.0]]), [1], torch.tensor([0, 1]), 1
    prefix = torch.tensor([[[4.0, 6.0], [8.0, 10.0]]])
    logits = predict(runtime, text, prefix, guided=True)
    torch.testing.assert_close(logits, torch.tensor([[[1.5, 3.0], [2.0, 3.0], [4.0, 5.0]]]))
    assert stages == [0, 1]
    assert cache == [True, False]
    logits.sum().backward()
    assert (head.weight.grad > 0).all()
