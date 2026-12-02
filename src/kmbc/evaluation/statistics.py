import numpy as np
from scipy.stats import pearsonr, spearmanr


def correlations(a, b) -> dict:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
        raise ValueError("Correlations require paired observations")
    if np.ptp(a) <= 1e-12 or np.ptp(b) <= 1e-12:
        return {"pearson": None, "spearman": None}
    return {"pearson": float(pearsonr(a, b).statistic), "spearman": float(spearmanr(a, b).statistic)}


def cluster_bootstrap_mean(values, groups, *, seed: int, samples: int = 2000) -> list[float]:
    values, groups = np.asarray(values, dtype=float), np.asarray(groups)
    if values.ndim != 1 or groups.shape != values.shape or samples < 1 or not np.isfinite(values).all():
        raise ValueError("Bootstrap requires finite observations and matching cluster IDs")
    keys = np.unique(groups)
    if len(keys) < 2:
        raise ValueError("Need at least two independent clusters")
    sums = np.array([values[groups == key].sum() for key in keys])
    counts = np.array([(groups == key).sum() for key in keys])
    picks = np.random.default_rng(seed).integers(len(keys), size=(samples, len(keys)))
    means = sums[picks].sum(1) / counts[picks].sum(1)
    return np.quantile(means, [0.025, 0.975]).tolist()
