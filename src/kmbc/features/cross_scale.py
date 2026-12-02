from torch import Tensor
from torch.nn import functional as F

from .base import FeatureVector


def cross_scale(prefix: Tensor, following: Tensor) -> FeatureVector:
    if prefix.shape[0] != following.shape[0] or prefix.shape[-1] != following.shape[-1]:
        raise ValueError("Cross-scale alignment requires matching batches and bit channels")
    aligned = F.interpolate(prefix.movedim(-1, 1), size=following.shape[1:3], mode="nearest").movedim(1, -1)
    values = (aligned * following).mean((1, 2))
    return FeatureVector(values, tuple(f"cross:{k}" for k in range(following.shape[-1])))
