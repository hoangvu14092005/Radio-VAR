import torch
from torch import Tensor


def fit_normalization(values: Tensor, min_std: float = 1e-6) -> tuple[Tensor, Tensor, Tensor]:
    if len(values) < 2 or not torch.isfinite(values).all() or min_std <= 0:
        raise ValueError("Expected at least two finite clean calibration examples")
    values = values.detach().cpu().double()
    mean = values.mean(0)
    std = values.std(0, unbiased=True)
    keep = std >= min_std
    return mean[keep], std[keep], keep
