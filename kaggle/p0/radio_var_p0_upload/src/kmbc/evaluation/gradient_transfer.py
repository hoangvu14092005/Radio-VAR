import numpy as np

from kmbc.reader.threshold import scores
from .statistics import correlations, cluster_bootstrap_mean


def response(delta_soft, delta_hard, groups, *, seed: int) -> dict:
    soft, hard = scores(delta_soft), scores(delta_hard)
    if len(soft) < 2 or soft.shape != hard.shape:
        raise ValueError("Need paired changes from the same interventions")
    informative = (np.abs(soft) > 1e-10) & (np.abs(hard) > 1e-10)
    agree = (np.sign(soft) == np.sign(hard)) & informative
    groups = np.asarray(groups)
    clusters = len(np.unique(groups))
    interval = cluster_bootstrap_mean(hard, groups, seed=seed) if clusters > 1 else None
    return {"n": len(soft), "cluster_count": clusters,
            "directional_agreement": float(agree.mean()), "nonzero_pairs": int(informative.sum()),
            "mean_hard_change": float(hard.mean()), "hard_change_ci95": interval,
            **correlations(soft, hard)}
