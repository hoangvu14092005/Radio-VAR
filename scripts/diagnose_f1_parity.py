"""Compare sampled-prefix replay variants on one frozen F1 development row."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import torch

from kmbc.adapters.infinity import InfinityRuntime
from kmbc.adapters.infinity_codec import as_codec_bits
from kmbc.config import load_config
from kmbc.data.prompts import load_examples
from kmbc.training.prefix_replay import predict_cached_prefix
from kmbc.training.teacher_forcing import (
    codec_probabilities,
    predict_full_prefix,
    prefix_from_bits,
    unpack_logits,
)


def compare_full_replay(runtime, text, prefix, measured_attention_scales):
    model = runtime.model
    schedule_key = str(tuple(runtime.schedule))
    grid = model.rope2d_freqs_grid[schedule_key]
    sizes = [math.prod(scale) for scale in runtime.schedule]

    def precision_aligned_forward(module):
        original = module.forward

        def forward(*args, **kwargs):
            with torch.autocast("cuda", dtype=runtime.autocast_dtype):
                return original(*args, **kwargs)

        return forward

    with ExitStack() as stack:
        for projection in (model.text_proj_for_sos, model.text_proj_for_ca, model.word_embed):
            stack.enter_context(patch.object(projection, "forward", precision_aligned_forward(projection)))
        embed = model.add_lvl_embeding_for_x_BLC
        stack.enter_context(patch.object(
            model, "add_lvl_embeding_for_x_BLC",
            lambda value, *args: embed(value.to(runtime.autocast_dtype), *args),
        ))
        precision_only = predict_full_prefix(runtime, text, prefix, guided=True)
        if measured_attention_scales != [0] * len(sizes):
            return precision_only, None
        reset_grid = torch.cat([grid[..., :size, :] for size in sizes], dim=-2)
        padded_grid = torch.cat([reset_grid, grid[..., sum(sizes):, :]], dim=-2)
        with patch.dict(model.rope2d_freqs_grid, {schedule_key: padded_grid}):
            precision_and_rope = predict_full_prefix(runtime, text, prefix, guided=True)
    return precision_only, precision_and_rope


@torch.no_grad()
def diagnose(root, sample, manifest):
    cfg = load_config(root / "configs/f1_development.yaml")
    row = next(item for item in load_examples(manifest) if item.sample_id == sample)
    started = time.monotonic()
    print("DIAG loading pinned Infinity and T5", flush=True)
    runtime = InfinityRuntime(cfg, root)
    stages = []

    def observe_attention(_module, args, kwargs):
        stages.append(int(kwargs.get("scale_ind", args[5] if len(args) > 5 else 0)))

    block = runtime.model.unregistered_blocks[0]
    print("DIAG generating one fixed development image", flush=True)
    handle = block.sa.register_forward_pre_hook(observe_attention, with_kwargs=True)
    try:
        _, trace, timing = runtime.generate(row.prompt, row.seed, record=True)
    finally:
        handle.remove()
    bits = [as_codec_bits(value).to(runtime.device) for value in trace.codec_bits]
    prefix = prefix_from_bits(runtime, bits)
    text = runtime.text(row.prompt)
    reference = runtime.probabilities(trace, "guided_temperature_logits")
    scales = list(cfg.scales)
    result = {
        "sample": sample, "scales": scales, "fused_norm": block.fused_norm_func is not None,
        "sampler_attention_scales": stages, "sampler_seconds": timing["seconds"],
        "errors": {},
    }

    def record(name, logits):
        if logits is None:
            return
        pieces = unpack_logits(logits, runtime.schedule, logits.shape[-1] // 2)
        probabilities = codec_probabilities(pieces, runtime.schedule, cfg.patchify)
        errors = [(probabilities[i].cpu() - reference[i]).abs().max().item() for i in scales]
        result["errors"][name] = errors
        print(name, errors, flush=True)

    print("DIAG sampler self-attention scales", stages, flush=True)
    record("existing_full", predict_full_prefix(runtime, text, prefix, guided=True))
    for name, logits in zip(
        ("full_precision_aligned", "full_precision_and_rope_aligned"),
        compare_full_replay(runtime, text, prefix, stages), strict=True,
    ):
        record(name, logits)
    record("cached_fixed_prefix", predict_cached_prefix(runtime, text, prefix))
    result["total_seconds"] = time.monotonic() - started
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sample", default="parity_0006")
    args = parser.parse_args()
    report = diagnose(args.root.resolve(), args.sample, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
