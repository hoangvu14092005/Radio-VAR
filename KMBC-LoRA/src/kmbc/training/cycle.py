"""Experimental differentiable decode and RGB re-encode on the pinned BSQ codec."""
import torch
from torch.nn import functional as F

from kmbc.adapters.infinity_codec import as_codec_bits, decode_codes
from kmbc.utils.device import Blocked


def straight_through(probabilities, sampled_bits):
    if probabilities.shape != sampled_bits.shape:
        raise ValueError("Hard and soft cycle inputs must have the same shape")
    return sampled_bits.to(probabilities) + (probabilities - probabilities.detach())


def cycle_loss(generated, reencoded):
    if generated.shape != reencoded.shape:
        raise ValueError("Compare aligned feature dimensions through the codec")
    return F.huber_loss(generated.float(), reencoded.float())


def reencode(runtime, rgb, temperature):
    lf = runtime.vae.quantizer.lfq
    if not getattr(lf, "channel_first", False) or getattr(lf, "num_codebooks", 0) != 1:
        raise Blocked("Cycle currently requires pinned channel-first single-codebook BSQ")
    projected = []

    def capture(_module, _inputs, output):
        projected.append(output)

    hook = lf.project_in.register_forward_hook(capture)
    try:
        # Use the same 8-bit truncation as full AR RGB while retaining an input gradient.
        pixels = (rgb.clamp(-1, 1) + 1) * 127.5
        discrete = straight_through(pixels, pixels.to(torch.uint8)) / 127.5 - 1
        encoded = runtime.vae.encode(discrete, scale_schedule=runtime.codec_schedule)
    finally:
        hook.remove()
    hard = [as_codec_bits(x) for x in encoded[3]]
    if len(hard) != len(projected) or len(hard) != len(runtime.codec_schedule):
        raise Blocked("BSQ cycle trace and returned scale bits differ")
    soft = []
    for x, bits in zip(projected, hard):
        if x.numel() != bits.numel() or x.shape[-1] != bits.shape[-1]:
            raise Blocked("BSQ projection and hard bit grids have incompatible layouts")
        probabilities = (F.normalize(x.float(), dim=-1).reshape_as(bits) / temperature).sigmoid()
        soft.append(straight_through(probabilities, bits))
    return soft, hard


def codec_objectives(runtime, bank, reader, probabilities, prefix_bits):
    cfg = runtime.cfg
    if prefix_bits is None:
        raise Blocked("Cycle requires explicit scale prefixes. Choose teacher-forced, corrupted or sampled-prefix.")
    if any(i < 0 or i >= len(probabilities) for i in cfg.cycle_scales):
        raise ValueError("cycle_scales contains an invalid scale")
    active = set(cfg.cycle_scales or range(len(probabilities)))
    sampled, selected = [], []
    for i, (p, prefix) in enumerate(zip(probabilities, prefix_bits, strict=True)):
        if i in active:
            sampled.append(straight_through(p, torch.rand_like(p) < p))
            selected.append(p)
        else:
            sampled.append(prefix.to(p).detach())
    rgb = decode_codes(runtime.vae, sampled, runtime.codec_schedule)
    rec, hard_rec = reencode(runtime, rgb, cfg.cycle_temperature)
    original = bank.extract(sampled, soft=True, fixed_prefix=[x.detach() for x in sampled])
    reconstructed = bank.extract(rec, soft=True, fixed_prefix=hard_rec)
    target = [x.values.detach() for x in original if x.names]
    measured = [x.values for x in reconstructed if x.names]
    if not measured:
        raise Blocked("Cycle requires at least one valid feature dimension")
    pred = reader.score(reconstructed)
    # Reject a broken surrogate before any optimizer step.
    if not getattr(runtime, "_cycle_checked", False):
        if not torch.cat(measured, dim=1).requires_grad:
            raise Blocked("Codec derivative is disconnected from the selected input bits")
        probe = sum((x * torch.linspace(0.5, 1.5, x.shape[-1], device=x.device)).sum() for x in measured)
        grads = torch.autograd.grad(probe, selected, retain_graph=True, allow_unused=True)
        finite = all(g is None or torch.isfinite(g).all() for g in grads)
        if not finite or not any(g is not None and g.abs().max() > 0 for g in grads):
            raise Blocked("Codec input gradient probe returned nonfinite or zero gradients")
        runtime._cycle_checked = True
    return cycle_loss(torch.cat(target, 1), torch.cat(measured, 1)), pred
