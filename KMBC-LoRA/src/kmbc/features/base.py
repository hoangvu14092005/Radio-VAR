"""Named per-image feature dimensions and spatial tensor conventions."""
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class FeatureVector:
    values: Tensor
    names: tuple[str, ...]
    invalid: tuple[str, ...] = ()


def signed(bits: Tensor, *, soft: bool) -> Tensor:
    if bits.ndim != 4 or min(bits.shape) < 1:
        raise ValueError("Expected a nonempty [batch, height, width, bits] tensor")
    if soft:
        valid = torch.isfinite(bits) & (bits >= 0) & (bits <= 1)
    else:
        valid = (bits == 0) | (bits == 1)
    if not valid.all():
        raise ValueError("Expected bit probabilities in [0, 1]" if soft else "Expected binary bits")
    # FP32 accumulation for half precision and integer input.
    return 2 * (bits if bits.dtype == torch.float64 else bits.float()) - 1
