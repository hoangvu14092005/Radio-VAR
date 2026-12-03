import numpy as np
from scipy.stats import rankdata

from kmbc.reader.threshold import binomial_interval, calibrate, scores


def detection(clean, marked, threshold: float) -> dict:
    clean, marked = scores(clean), scores(marked)
    n, m = len(clean), len(marked)
    ranks = rankdata(np.r_[clean, marked])
    auc = (ranks[n:].sum() - m * (m + 1) / 2) / (n * m)
    fp, tp = int((clean > threshold).sum()), int((marked > threshold).sum())
    pooled = np.sqrt((np.var(clean) + np.var(marked)) * 0.5)
    return {"clean_n": n, "marked_n": m, "threshold": threshold, "fp": fp, "tp": tp,
            "fpr": fp / n, "tpr": tp / m, "fpr_ci95": binomial_interval(fp, n),
            "tpr_ci95": binomial_interval(tp, m), "roc_auc": float(auc),
            "mean_shift": float(marked.mean() - clean.mean()),
            "standardized_shift": float((marked.mean() - clean.mean()) / pooled) if pooled else None}


def curves(clean, marked) -> dict:
    clean, marked = scores(clean), scores(marked)
    observations = np.r_[clean, marked]
    labels = np.r_[np.zeros(len(clean), dtype=bool), np.ones(len(marked), dtype=bool)]
    order = np.argsort(-observations, kind="stable")
    ordered = observations[order]
    cutoffs = np.flatnonzero(np.r_[ordered[:-1] != ordered[1:], True])
    positives = np.cumsum(labels[order])[cutoffs]
    fpr, tpr = (cutoffs + 1 - positives) / len(clean), positives / len(marked)
    return {"fpr": np.r_[0, fpr].tolist(), "tpr": np.r_[0, tpr].tolist(),
            "miss_rate": np.r_[1, 1 - tpr].tolist()}


def group_evaluation(calibration, clean, marked, *, sizes=(1, 4, 16, 64), alpha=0.01) -> dict:
    vectors = [scores(v) for v in (calibration, clean, marked)]
    results = {}
    for size in sizes:
        groups = [v[:len(v) // size * size].reshape(-1, size).mean(1) for v in vectors]
        threshold = calibrate(groups[0], alpha) if len(groups[0]) else None
        if threshold is None or threshold.value is None or any(not len(g) for g in groups):
            results[str(size)] = {"status": "INCONCLUSIVE", "group_counts": list(map(len, groups))}
        else:
            results[str(size)] = detection(*groups[1:], threshold.value)
    return results
