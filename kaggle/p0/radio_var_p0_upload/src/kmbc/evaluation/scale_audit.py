"""Clean-only scale ranking, feature covariance and ablation definitions."""
import csv
from pathlib import Path

import numpy as np

from .statistics import correlations


def characterize(retention, *, min_variance, min_pearson, budget, stability=None):
    result = []
    for scale in sorted({row["scale"] for row in retention}):
        valid = [row for row in retention if row["scale"] == scale and row["rgb_variance"] >= min_variance
                 and row["pearson"] is not None]
        retained = [row for row in valid if row["pearson"] >= min_pearson]
        result.append({"scale": scale, "valid_features": len(valid), "retained_features": len(retained),
                       "pearson": float(np.mean([row["pearson"] for row in valid])) if valid else None,
                       "robustness_pearson": None if stability is None else stability.get(scale)})
    valid_ids = [row["scale"] for row in result if row["valid_features"]]
    chunks = [x.tolist() for x in np.array_split(valid_ids, 3)]
    retained = [r for r in result if r["retained_features"] and r["pearson"] is not None]
    retained.sort(key=lambda row: (-min(row["pearson"], row["robustness_pearson"]
                                         if row["robustness_pearson"] is not None else row["pearson"]),
                                   -row["retained_features"], row["scale"]))
    shortlist = [r["scale"] for r in retained[:budget]]
    return result, {"early": chunks[0], "middle": chunks[1], "late": chunks[2],
                    "all_valid": valid_ids, "stage_a_shortlist": shortlist,
                    "stage_b_status": "NOT_RUN", "selected": None,
                    "leave_one_out": {str(s): [x for x in valid_ids if x != s] for s in valid_ids}}


def covariance_and_redundancy(features):
    covariance, summary = {}, {}
    for index, feature in enumerate(features):
        if not feature.names:
            continue
        x = feature.values.detach().cpu().numpy()
        covariance[str(index)] = {"names": feature.names, "matrix": np.atleast_2d(np.cov(x, rowvar=False)).tolist()}
        sd = x.std(0)
        live = sd > 1e-9
        if live.any():
            summary[index] = ((x[:, live] - x[:, live].mean(0)) / sd[live]).mean(1)
    indices = sorted(summary)
    matrix = [[correlations(summary[i], summary[j])["pearson"] for j in indices] for i in indices]
    return covariance, indices, matrix


def write_csv(path: Path, rows):
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figures(path, agreement, feature_rows, scale_ids, matrix):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    path.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot([r["scale"] for r in agreement], [r["agreement"] for r in agreement], "o-")
    plt.xlabel("Scale ID")
    plt.ylabel("Mean bit agreement")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(path / "bit_agreement_by_scale.png", dpi=140)
    plt.close()
    names = sorted({r["feature"] for r in feature_rows})
    scales = sorted({r["scale"] for r in feature_rows})
    select = {(r["scale"], r["feature"]): r["pearson"] for r in feature_rows}
    plots = [
        ("feature_retention_heatmap.png", [[select.get((i, n)) for n in names] for i in scales],
         [], scales, "Feature dimensions"),
        ("cross_scale_correlation.png", matrix, scale_ids, scale_ids, "Scale ID"),
    ]
    for filename, rows, xticks, yticks, label in plots:
        if not rows or not rows[0]:
            continue
        plt.figure(figsize=(9, 4))
        plt.imshow(np.asarray(rows, dtype=float), aspect="auto", vmin=-1, vmax=1, cmap="coolwarm")
        plt.yticks(range(len(yticks)), yticks)
        plt.xticks(range(len(xticks)), xticks)
        plt.xlabel(label)
        plt.ylabel("Scale ID")
        plt.colorbar(label="Pearson correlation")
        plt.tight_layout()
        plt.savefig(path / filename, dpi=140)
        plt.close()
