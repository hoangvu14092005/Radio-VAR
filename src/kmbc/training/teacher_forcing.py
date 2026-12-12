"""RGB-derived labels and shared-prefix conditional/guided logits."""
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from kmbc.adapters.infinity_codec import as_codec_bits, codec_to_prediction, prediction_to_codec
from kmbc.training.prefix_replay import predict_cached_prefix
from kmbc.utils.device import Blocked


def unpack_logits(logits, schedule, width: int):
    batch, _, channels = logits.shape
    if channels != 2 * width:
        raise ValueError("Infinity head must provide two logits per prediction bit")
    return list(logits.reshape(batch, -1, width, 2).split([t * h * w for t, h, w in schedule], dim=1))


def codec_probabilities(logits, schedule, patchify):
    from kmbc.reader.soft_reader import bit_probability
    return [prediction_to_codec(bit_probability(x), h, w, patchify)
            for x, (_, h, w) in zip(logits, schedule, strict=True)]


@torch.no_grad()
def prefix_from_bits(runtime, scale_bits):
    context = []
    cumulative = 0
    grow = runtime.vae.quantizer.z_interplote_up
    for i, bits in enumerate(scale_bits[:-1]):
        codes = runtime.vae.quantizer.lfq.indices_to_codes(bits.unsqueeze(1), label_type="bit_label")
        cumulative = cumulative + F.interpolate(codes, size=runtime.codec_schedule[-1], mode=grow)
        prefix = F.interpolate(cumulative, size=runtime.codec_schedule[i + 1], mode=grow).squeeze(2)
        if runtime.cfg.patchify:
            prefix = F.pixel_unshuffle(prefix, 2)
        context.append(prefix.flatten(2).transpose(1, 2))
    width = runtime.vae.codebook_dim * (4 if runtime.cfg.patchify else 1)
    return torch.cat(context, dim=1) if context else scale_bits[0].new_empty((1, 0, width), dtype=torch.float32)


@torch.no_grad()
def prepare(runtime, image, *, mode="teacher-forced", generated=None):
    if mode == "bsc":
        cfg = runtime.cfg
        args = SimpleNamespace(noise_apply_layers=cfg.bsc_layers, noise_apply_requant=True,
                               noise_apply_strength=cfg.bsc_strength, apply_spatial_patchify=cfg.patchify,
                               debug_bsc=False)
        pixels = runtime.pixels(image)
        raw, _, _ = runtime.vae.encode_for_raw_features(pixels, runtime.codec_schedule)
        x, targets = runtime.bsc_cls(runtime.vae, args).flip_requant(runtime.codec_schedule, pixels, raw, runtime.device)
        # BSC's requantized conditioning varies by scale. Do not pair it with F5 prefix expectations.
        return x, torch.cat(targets, dim=1), None
    rgb_bits = runtime.encode(image)
    targets = torch.cat([codec_to_prediction(x, runtime.cfg.patchify) for x in rgb_bits], dim=1)
    if mode == "sampled-prefix":
        if generated is None:
            raise Blocked("sampled-prefix requires a full-AR code trace")
        bits = [as_codec_bits(x).to(runtime.device) for x in generated]
    elif mode == "corrupted":
        bits = [torch.where(torch.rand_like(x.float()) < runtime.cfg.bsc_strength, 1 - x, x) for x in rgb_bits]
    elif mode == "teacher-forced":
        bits = rgb_bits
    else:
        raise ValueError(f"Unknown prefix mode: {mode}")
    return prefix_from_bits(runtime, bits), targets, bits


def predict(runtime, text, prefix, *, guided: bool):
    cfg = runtime.cfg
    if (guided and getattr(cfg, "prefix", None) == "sampled-prefix"
            and getattr(cfg, "experiment_tag", None) == "alt-t4-fp16"):
        return predict_cached_prefix(runtime, text, prefix)
    return predict_full_prefix(runtime, text, prefix, guided=guided)


def predict_full_prefix(runtime, text, prefix, *, guided: bool):
    compact, lens, offsets, max_len = text
    if guided and runtime.cfg.cfg != 1:
        uncond = torch.cat([runtime.model.cfg_uncond[:n].to(compact) for n in lens])
        compact = torch.cat([compact, uncond])
        offsets = torch.cat([offsets, offsets[1:] + offsets[-1]])
        lens = [*lens, *lens]
        prefix = torch.cat([prefix, prefix])
    with torch.autocast("cuda", dtype=getattr(runtime, "autocast_dtype", torch.bfloat16)):
        output = runtime.model((compact, lens, offsets, max_len), prefix, runtime.schedule)
    if guided and runtime.cfg.cfg != 1:
        cond, uncond = output.chunk(2)
        output = runtime.cfg.cfg * cond + (1 - runtime.cfg.cfg) * uncond
    return output / runtime.cfg.temperature if guided else output
