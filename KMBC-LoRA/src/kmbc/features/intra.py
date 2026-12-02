from torch import Tensor

from .base import FeatureVector


def intra(z: Tensor, *, cyclic: bool, order: tuple[int, ...] | None, centered: bool) -> FeatureVector:
    width = z.shape[-1]
    order = tuple(range(width)) if order is None else order
    if sorted(order) != list(range(width)):
        raise ValueError("Bit ordering must be a permutation")
    kind = "cov" if centered else "intra"
    if width < 2:
        return FeatureVector(z.new_empty((len(z), 0)), (), (f"{kind}:insufficient-bits",))
    right = order[1:] + (order[:1] if cyclic else ())
    left = order[:len(right)]
    a, b = z[..., list(left)], z[..., list(right)]
    value = (a * b).mean((1, 2))
    if centered:
        value = value - a.mean((1, 2)) * b.mean((1, 2))
    return FeatureVector(value, tuple(f"{kind}:{i},{j}" for i, j in zip(left, right)))
