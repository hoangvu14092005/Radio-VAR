"""Frozen hard/soft readers share scoring semantics and use branch-specific calibration."""
from dataclasses import dataclass

import torch
from torch import Tensor

from kmbc.features.base import FeatureVector
from .normalization import fit_normalization
from .projection import projection


@dataclass(frozen=True)
class ScaleReadout:
    index: int
    names: tuple[str, ...]
    invalid: tuple[str, ...]
    mask: Tensor
    mean: Tensor
    std: Tensor
    direction: Tensor
    rows: Tensor | None
    weight: float

    @property
    def effective(self) -> Tensor:
        return self.direction if self.rows is None else self.rows.T @ self.direction


@dataclass(frozen=True)
class Reader:
    scales: tuple[ScaleReadout, ...]
    codec_id: str
    branch: str = "hard"
    bias: float = 0.0

    def contributions(self, features: list[FeatureVector]) -> Tensor:
        result = []
        for scale in self.scales:
            feature = features[scale.index]
            if feature.names != scale.names or feature.invalid != scale.invalid:
                raise ValueError(f"Feature schema mismatch at scale {scale.index}")
            x = feature.values.float()
            v = (x[:, scale.mask.to(x.device)] - scale.mean.to(x)) / scale.std.to(x)
            result.append(scale.weight * (v @ scale.effective.to(x)))
        return torch.stack(result, dim=-1)

    def score(self, features: list[FeatureVector]) -> Tensor:
        return self.bias + self.contributions(features).sum(dim=-1)


def fit_reader(
    features: list[FeatureVector], key: bytes, codec_id: str, *, branch: str = "hard",
    projected: int | None = None, indices: list[int] | None = None, reference: Reader | None = None,
) -> Reader:
    ids = list(range(len(features))) if indices is None else indices
    if reference is not None:
        out = []
        for scale in reference.scales:
            f = features[scale.index]
            if f.names != scale.names or f.invalid != scale.invalid:
                raise ValueError(f"Hard/soft feature mismatch at scale {scale.index}")
            mean, std, keep = fit_normalization(f.values[:, scale.mask.to(f.values.device)])
            if not keep.all():
                raise ValueError(f"Degenerate soft calibration on hard-reader dimensions, scale {scale.index}")
            out.append(ScaleReadout(scale.index, f.names, f.invalid, scale.mask, mean, std,
                                    scale.direction, scale.rows, scale.weight))
        return Reader(tuple(out), codec_id, branch, reference.bias)
    if len(set(ids)) != len(ids) or any(i < 0 or i >= len(features) for i in ids):
        raise ValueError("Reader scale IDs must be unique and present")
    valid = []
    for i in ids:
        f = features[i]
        mean, std, mask = fit_normalization(f.values)
        if mask.any():
            valid.append((i, f, mask, mean, std))
    if not valid:
        raise ValueError("No features with clean calibration variance")
    out = []
    for i, f, mask, mean, std in valid:
        rows, direction = projection(key, i, len(mean), projected)
        out.append(ScaleReadout(i, f.names, f.invalid, mask, mean, std,
                                torch.from_numpy(direction), None if rows is None else torch.from_numpy(rows),
                                1 / len(valid)))
    return Reader(tuple(out), codec_id, branch)
