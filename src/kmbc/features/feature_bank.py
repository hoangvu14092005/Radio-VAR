"""Shared hard and conditional-soft feature bank."""
from dataclasses import dataclass

import torch
from torch import Tensor

from .base import FeatureVector, signed
from .bitmark_style import green_fraction
from .cross_scale import cross_scale
from .first_order import first_order
from .intra import intra
from .spatial import spatial


@dataclass(frozen=True)
class FeatureBank:
    groups: tuple[str, ...] = ("F0",)
    cyclic: bool = True
    centered: bool = False
    bit_order: tuple[int, ...] | None = None

    def extract(
        self, scales: list[Tensor], *, soft: bool = False, fixed_prefix: list[Tensor] | None = None
    ) -> list[FeatureVector]:
        groups = set(self.groups)
        if not groups or groups - {"F0", "F1", "F2", "F3", "F4", "F5"}:
            raise ValueError(f"Unsupported feature groups: {self.groups}")
        if not scales or any(len(x) != len(scales[0]) for x in scales):
            raise ValueError("All scales must share a nonempty batch")
        if soft and "F5" in groups and len(scales) > 1 and (
            fixed_prefix is None or len(fixed_prefix) != len(scales) or
            any(a.shape != b.shape for a, b in zip(fixed_prefix, scales))
        ):
            raise ValueError("Soft F5 requires the aligned hard prefixes that produced its probabilities")
        output = []
        for i, bits in enumerate(scales):
            z = signed(bits, soft=soft)
            features = []
            if "F0" in groups:
                features.append(first_order(z))
            if groups & {"F1", "F3"}:
                features.append(intra(z, cyclic=self.cyclic, order=self.bit_order, centered=self.centered))
            if groups & {"F2", "F3"}:
                features.append(spatial(z))
            if "F4" in groups:
                if bits[0].numel() > 1:
                    features.append(FeatureVector(green_fraction(bits, soft=soft)[:, None], ("green:01,10",)))
                else:
                    features.append(FeatureVector(z.new_empty((len(z), 0)), (), ("green:01,10",)))
            if "F5" in groups:
                if i:
                    prefix = fixed_prefix[i - 1] if soft else scales[i - 1]
                    features.append(cross_scale(signed(prefix, soft=False), z))
                else:
                    features.append(FeatureVector(z.new_empty((len(z), 0)), (), ("cross:no-prefix",)))
            output.append(FeatureVector(
                torch.cat([f.values for f in features], dim=-1),
                tuple(n for f in features for n in f.names),
                tuple(n for f in features for n in f.invalid),
            ))
        return output
