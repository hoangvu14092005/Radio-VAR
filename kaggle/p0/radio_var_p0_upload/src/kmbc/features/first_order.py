from torch import Tensor

from .base import FeatureVector


def first_order(z: Tensor) -> FeatureVector:
    return FeatureVector(z.mean((1, 2)), tuple(f"mean:{k}" for k in range(z.shape[-1])))
