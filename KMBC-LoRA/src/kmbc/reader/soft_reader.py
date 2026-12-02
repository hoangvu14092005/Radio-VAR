"""Conditional bit probabilities for two-class categorical logits."""
import math

import torch
from torch import Tensor


def bit_probability(logits: Tensor, temperature: float = 1.0) -> Tensor:
    if logits.shape[-1] != 2 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected two logits per bit and positive finite temperature")
    logits = logits if logits.dtype == torch.float64 else logits.float()
    # Softmax preserves the meaning of an individual -inf from a sampling filter.
    return torch.softmax(logits / temperature, dim=-1)[..., 1]
