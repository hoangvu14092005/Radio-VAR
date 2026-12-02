"""Stage-specific shifts with uncertainty and explicit score conventions."""
from collections.abc import Mapping

import numpy as np

from kmbc.reader.threshold import scores
from .statistics import cluster_bootstrap_mean


STAGES = ("A", "B", "C", "D", "E")


def transfer(stages: Mapping, *, seed: int):
    results = {}
    for key in STAGES:
        if key not in stages:
            continue
        row = stages[key]
        clean, marked = scores(row["clean"]), scores(row["marked"])
        if clean.shape != marked.shape or len(row["groups"]) != len(clean) or not row["convention"]:
            raise ValueError("Every stage needs paired arms, group labels and a score convention")
        diff = marked - clean
        interval = cluster_bootstrap_mean(diff, row["groups"], seed=seed) if len(set(row["groups"])) > 1 else None
        results[key] = {"n": len(diff), "shift": float(diff.mean()), "ci95": interval,
                        "convention": row["convention"]}
    for before, after in zip(STAGES, STAGES[1:]):
        if before not in results or after not in results:
            continue
        base, next_ = results[before], results[after]
        stable = base["ci95"] is not None and not base["ci95"][0] <= 0 <= base["ci95"][1]
        if stable and abs(base["shift"]) > 1e-9 and base["convention"] == next_["convention"]:
            next_["retention_from_previous"] = next_["shift"] / base["shift"]
    return results
