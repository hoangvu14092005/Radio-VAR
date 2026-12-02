"""Low-rank residuals on explicitly selected linear modules."""
from contextlib import contextmanager
import re

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float | None = None):
        super().__init__()
        if not 1 <= rank <= min(base.in_features, base.out_features):
            raise ValueError("LoRA rank must fit the selected linear module")
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=5**0.5)
        self.scale = (rank if alpha is None else alpha) / rank
        self.enabled = True

    @property
    def weight(self):
        # Infinity's qkv/kv paths call F.linear directly to supply custom bias.
        if not self.enabled:
            return self.base.weight
        with torch.autocast(self.a.device.type, enabled=False):
            change = (self.b @ self.a) * self.scale
        return self.base.weight + change.to(self.base.weight.dtype)

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        ordinary = self.base(x)
        if not self.enabled:
            return ordinary
        delta = F.linear(F.linear(x.to(self.a.dtype), self.a), self.b)
        return ordinary + delta.to(ordinary.dtype) * self.scale


def install_lora(model: nn.Module, pattern: str, rank: int) -> dict[str, LoRALinear]:
    selected = [(name, m) for name, m in model.named_modules()
                if name and isinstance(m, nn.Linear) and re.fullmatch(pattern, name)]
    if not selected:
        raise ValueError(f"No named linear module matches {pattern!r}")
    for name, module in selected:
        if rank > min(module.in_features, module.out_features):
            raise ValueError(f"LoRA rank is too large for {name}")
    model.requires_grad_(False)
    installed = {}
    for name, module in selected:
        parent, _, leaf = name.rpartition(".")
        installed[name] = LoRALinear(module, rank)
        setattr(model.get_submodule(parent), leaf, installed[name])
    return installed


@contextmanager
def disabled(adapters):
    old = [a.enabled for a in adapters.values()]
    try:
        for adapter in adapters.values():
            adapter.enabled = False
        yield
    finally:
        for adapter, state in zip(adapters.values(), old):
            adapter.enabled = state


def state(adapters):
    return {name: {"a": m.a.detach().cpu(), "b": m.b.detach().cpu()} for name, m in adapters.items()}


def load_state(adapters, state_dict):
    if set(adapters) != set(state_dict):
        raise ValueError("Adapter module names do not match")
    with torch.no_grad():
        for name, module in adapters.items():
            for key in ("a", "b"):
                source, target = state_dict[name][key], getattr(module, key)
                if source.shape != target.shape:
                    raise ValueError(f"Incompatible LoRA shape: {name}.{key}")
                target.copy_(source)
