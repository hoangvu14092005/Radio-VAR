"""Translate Infinity predictor and BSQ layouts without integer packing in training."""
import torch
from torch.nn import functional as F


def unpack_msb(indices: torch.Tensor, width: int) -> torch.Tensor:
    if not 1 <= width <= 62 or indices.is_floating_point() or (
        (indices < 0) | (indices >= (1 << width))
    ).any():
        raise ValueError("Expected nonnegative integer labels representable by at most 62 bits")
    shift = torch.arange(width - 1, -1, -1, device=indices.device)
    return ((indices.long()[..., None] >> shift) & 1).to(torch.uint8)


def pack_msb(bits: torch.Tensor) -> torch.Tensor:
    width = bits.shape[-1]
    if not 1 <= width <= 62 or not ((bits == 0) | (bits == 1)).all():
        raise ValueError("Expected 1–62 binary channels for int64 packing")
    shift = torch.arange(width - 1, -1, -1, device=bits.device)
    return (bits.long() << shift).sum(-1)


def prediction_to_codec(tensor, height: int, width: int, patchify: bool):
    batch, tokens, channels = tensor.shape
    if tokens != height * width or (patchify and channels % 4):
        raise ValueError("Predictor layout does not match its spatial schedule")
    grid = tensor.reshape(batch, height, width, channels)
    if patchify:
        grid = F.pixel_shuffle(grid.movedim(-1, 1), 2).movedim(1, -1)
    return grid


def codec_to_prediction(grid, patchify: bool):
    if grid.ndim != 4 or (patchify and (grid.shape[1] % 2 or grid.shape[2] % 2)):
        raise ValueError("Codec grid is incompatible with spatial patchification")
    if patchify:
        grid = F.pixel_unshuffle(grid.movedim(-1, 1), 2).movedim(1, -1)
    return grid.flatten(1, 2)


def vae_schedule(schedule, patchify: bool):
    return [(t, 2 * h, 2 * w) for t, h, w in schedule] if patchify else schedule


def as_codec_bits(bits):
    if bits.ndim != 5 or bits.shape[1] != 1:
        raise ValueError("Expected image VAE bits [batch, 1, height, width, bits]")
    return bits.squeeze(1)


def decode_codes(vae, scales, schedule):
    if len(scales) != len(schedule):
        raise ValueError("Decoding requires a complete scale schedule")
    _, rgb = vae.decode_from_indices([x.unsqueeze(1) for x in scales], schedule, "bit_label")
    return rgb
