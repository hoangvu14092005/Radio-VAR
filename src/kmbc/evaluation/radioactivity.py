"""Primary M1-threshold detection and seed-level student evidence."""
from collections.abc import Mapping

import numpy as np

from kmbc.reader.threshold import calibrate, scores
from .detection import detection
from .statistics import cluster_bootstrap_mean


def evaluate_student(clean, marked, primary_threshold, independent_student_cal=None, alpha=0.01):
    result = {"fixed_m1_threshold": detection(clean, marked, primary_threshold), "m2_calibrated": None}
    if independent_student_cal is not None:
        threshold = calibrate(independent_student_cal, alpha)
        if threshold.value is not None:
            result["m2_calibrated"] = detection(clean, marked, threshold.value)
    return result


def summarize_seeds(runs: Mapping[int, tuple], *, seed: int, min_seeds: int = 3):
    if not runs:
        raise ValueError("Provide at least one paired student seed")
    shifts = {}
    for training_seed, (clean, marked) in runs.items():
        clean, marked = scores(clean), scores(marked)
        if clean.shape != marked.shape:
            raise ValueError("Every training seed requires matched clean and marked students")
        shifts[training_seed] = float((marked - clean).mean())
    interval = cluster_bootstrap_mean(list(shifts.values()), list(shifts), seed=seed) if len(shifts) > 1 else None
    return {"training_seed_count": len(shifts), "mean_shift": float(np.mean(list(shifts.values()))),
            "seed_shifts": shifts, "ci95": interval,
            "positive_signal": bool(len(shifts) >= min_seeds and interval and interval[0] > 0)}
