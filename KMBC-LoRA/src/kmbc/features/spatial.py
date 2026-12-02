import torch
from torch import Tensor

from .base import FeatureVector


def spatial(z: Tensor) -> FeatureVector:
    """Average equally across valid directions, without wrapping at boundaries."""
    names = tuple(f"spatial:{k}" for k in range(z.shape[-1]))
    directions = []
    if z.shape[2] > 1:
        directions.append((z[:, :, 1:] * z[:, :, :-1]).mean((1, 2)))
    if z.shape[1] > 1:
        directions.append((z[:, 1:] * z[:, :-1]).mean((1, 2)))
    if not directions:
        return FeatureVector(z.new_empty((len(z), 0)), (), names)
    return FeatureVector(torch.stack(directions).mean(0), names)
