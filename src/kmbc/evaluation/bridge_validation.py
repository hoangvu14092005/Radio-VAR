import numpy as np

from kmbc.reader.threshold import scores
from .statistics import correlations


def bridge_metrics(predicted, hard, *, clean_std: float, tail_threshold: float) -> dict:
    predicted, hard = scores(predicted), scores(hard)
    if predicted.shape != hard.shape or len(hard) < 2 or clean_std <= 0:
        raise ValueError("Expected paired observations and positive calibration standard deviation")
    residual = predicted - hard
    tail = hard > tail_threshold
    rmse = np.sqrt(np.mean(residual**2))
    tss = np.sum((hard - hard.mean())**2)
    return {
        "n": len(hard), **correlations(predicted, hard),
        "r_squared": float(1 - np.sum(residual**2) / tss) if tss > 0 else None,
        "rmse": float(rmse),
        "nrmse": float(rmse / clean_std),
        "tail_n": int(tail.sum()),
        "tail_mae": float(np.abs(residual[tail]).mean()) if tail.any() else None,
    }
