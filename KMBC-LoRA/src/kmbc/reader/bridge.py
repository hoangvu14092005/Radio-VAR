"""Score-scale transformations fitted on paired examples."""
from dataclasses import dataclass

import numpy as np

from .threshold import scores


@dataclass(frozen=True)
class AffineBridge:
    slope: float
    intercept: float

    def predict(self, score):
        return self.slope * score + self.intercept


def fit_affine(soft, hard) -> AffineBridge:
    soft, hard = scores(soft), scores(hard)
    if soft.shape != hard.shape or len(soft) < 3 or np.std(soft) <= 1e-12:
        raise ValueError("Affine bridge requires at least three paired, nondegenerate observations")
    slope, intercept = np.linalg.lstsq(np.column_stack([soft, np.ones_like(soft)]), hard, rcond=None)[0]
    return AffineBridge(float(slope), float(intercept))


def fit_scale_linear(soft_per_scale, hard):
    x, y = np.asarray(soft_per_scale, dtype=float), scores(hard)
    if x.ndim != 2 or len(x) != len(y) or len(x) <= x.shape[1] + 1 or not np.isfinite(x).all():
        raise ValueError("Scale bridge requires enough paired finite rows for its coefficients")
    design = np.column_stack([x, np.ones(len(x))])
    weights, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("Scale bridge design has redundant columns")
    return weights
