"""Upper-tail clean quantile with strict greater-than detection."""
import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta


@dataclass(frozen=True)
class Threshold:
    value: float | None
    alpha: float
    n: int
    order: int

    def require(self) -> float:
        if self.value is None:
            raise ValueError(f"{self.n} independent scores cannot calibrate alpha={self.alpha} (order {self.order})")
        return self.value


def scores(values) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or not len(result) or not np.isfinite(result).all():
        raise ValueError("Expected a nonempty vector of finite scores")
    return result


def calibrate(values, alpha: float = 0.01) -> Threshold:
    values = scores(values)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    n = len(values)
    k = math.ceil((n + 1) * (1 - alpha))
    return Threshold(float(np.partition(values, k - 1)[k - 1]) if k <= n else None, alpha, n, k)


def binomial_interval(hits: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    if not 0 <= hits <= n or n < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid binomial interval parameters")
    tail = (1 - confidence) / 2
    return (
        float(beta.ppf(tail, hits, n - hits + 1)) if hits else 0.0,
        float(beta.ppf(1 - tail, hits + 1, n - hits)) if hits < n else 1.0,
    )
