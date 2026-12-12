"""Differentiable fixed-prefix replay for the Infinity T4/FP16 profile."""

import math

import torch


def predict_cached_prefix(runtime, text, prefix):
    """Recompute pre-filter logits from fixed prefix features using sampler-sized stages."""
    model = runtime.model
    if model.use_flex_attn or model.num_block_chunks <= 1:
        raise ValueError("Expected the development profile's chunked SDPA model")
    compact, lengths, offsets, max_length = text
    batch = len(lengths)
    cfg = runtime.cfg
    guided = cfg.cfg != 1
    if guided:
        uncond = torch.cat([model.cfg_uncond[:n].to(compact) for n in lengths])
        compact = torch.cat((compact, uncond))
        offsets = torch.cat((offsets, offsets[1:] + offsets[-1]))
    attentions = [block.sa for block in model.unregistered_blocks]
    outputs = []
    sizes = [math.prod(scale) for scale in runtime.schedule]
    prefixes = prefix.split(sizes[1:], dim=1)
    try:
        for attention in attentions:
            attention.kv_caching(True)
        with torch.autocast("cuda", dtype=runtime.autocast_dtype):
            compact = model.text_norm(compact)
            cond = model.text_proj_for_sos((compact, offsets, max_length))
            cross = model.text_proj_for_ca(compact), offsets, max_length
            start = cond.unsqueeze(1) + model.pos_start
            with torch.autocast("cuda", enabled=False):
                adaptive = model.shared_ada_lin(cond.float()).float().contiguous()
            for scale in range(len(sizes)):
                if scale == 0:
                    stage = start
                else:
                    stage = model.word_embed(model.norm0_ve(prefixes[scale - 1]))
                    if guided:
                        stage = stage.repeat(2, 1, 1)
                for block_index, chunk in enumerate(model.block_chunks):
                    if not model.add_lvl_embeding_only_first_block or block_index == 0:
                        stage = model.add_lvl_embeding(stage, scale, runtime.schedule)
                    for block in chunk.module:
                        stage = block(
                            x=stage, cond_BD=adaptive, ca_kv=cross,
                            attn_bias_or_two_vector=None, attn_fn=None,
                            scale_schedule=runtime.schedule,
                            rope2d_freqs_grid=model.rope2d_freqs_grid,
                            scale_ind=scale,
                        )
                raw = model.get_logits(stage, cond).mul(1 / cfg.temperature)
                if guided:
                    raw = cfg.cfg * raw[:batch] + (1 - cfg.cfg) * raw[batch:]
                outputs.append(raw)
    finally:
        for attention in attentions:
            attention.kv_caching(False)
    return torch.cat(outputs, dim=1)
