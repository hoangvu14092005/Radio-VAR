"""Green n-gram fraction with repeats, matching BitMark's non-windowed score."""
import torch
from torch import Tensor


def green_fraction(bits: Tensor, green: tuple[str, ...] = ("01", "10"), *, soft: bool = False) -> Tensor:
    if not green or len(set(green)) != len(green) or any(set(g) - {"0", "1"} for g in green):
        raise ValueError("Provide distinct binary green patterns")
    width = len(green[0])
    if width < 2 or any(len(g) != width for g in green):
        raise ValueError("Green patterns must share a length of at least two")
    if bits.ndim != 4 or not len(bits):
        raise ValueError("Expected nonempty [batch, height, width, bits]")
    valid = torch.isfinite(bits) & (bits >= 0) & (bits <= 1) if soft else (bits == 0) | (bits == 1)
    if not valid.all():
        raise ValueError("Invalid hard bits or conditional probabilities")
    seq = bits.reshape(len(bits), -1).float()
    if seq.shape[1] < width:
        raise ValueError("Not enough bits for a green window")
    windows = seq.unfold(1, width, 1)
    patterns = seq.new_tensor([[int(bit) for bit in p] for p in green])
    # A factorized probability for each window conditional on the given prefix.
    values = torch.where(patterns.bool(), windows.unsqueeze(2), 1 - windows.unsqueeze(2))
    return values.prod(-1).sum(-1).mean(-1)
